"""Regression tests for atom mapping, projection, pair scoring and oracle comparison."""

import json
from dataclasses import replace
from math import dist, inf, nan
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from pairzyme.aam import auto_mapper, mcs_mapper
from pairzyme.aam.atom_flow import classify_atom_flow
from pairzyme.aam.atom_order import verify_ligand_atom_order
from pairzyme.aam.bond_changes import extract_bond_changes
from pairzyme.aam.centre_subrxn import reaction_centre_subrxn
from pairzyme.aam.mapping import bridge_smiles_to_sdf
from pairzyme.cli import cli
from pairzyme.docking import aam_projection as proj
from pairzyme.pair_selection.select import select_top_k
from pairzyme.scoring.beam_search import beam_search_paths
from pairzyme.scoring.path_score import contact_continuity
from pairzyme.scoring.rank import rank_candidates
from pairzyme.scoring.state_score import score_state
from pairzyme.validation.qmmm_oracle import infer_reaction_center, parse_pdb
from pairzyme.validation.reaction_success import evaluate_level1


def atom(serial, name, residue, chain, number, element, xyz, *, ins=" ", charge=""):
    record = "ATOM  " if residue in {"ALA", "ASP", "GLU", "CYS"} else "HETATM"
    x, y, z = xyz
    return (f"{record}{serial:5d} {name:>4} {residue:>3} {chain}{number:>4}{ins}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}{charge:>2}")


def pdb(tmp_path, name, rows):
    path = tmp_path / f"{name}.pdb"
    path.write_text("\n".join([*rows, "END", ""]))
    return path


def sdf(tmp_path, name, smiles):
    path = tmp_path / f"{name}.sdf"
    Chem.MolToMolFile(Chem.MolFromSmiles(smiles), str(path))
    return path


def test_mapping_votes_use_correspondence(monkeypatch):
    rxn = "COC(C)=O.O>>CC(=O)O.CO"
    mcs = mcs_mapper.map_reaction_mcs(rxn)
    alternative, *_ = mcs.alternatives
    mols = [Chem.MolFromSmiles(smiles) for smiles in alternative.split(">>")]
    for mol in mols:
        for a in mol.GetAtoms():
            a.SetAtomMapNum(a.GetAtomMapNum() + 20)
    reordered = ">>".join(Chem.MolToSmiles(mol, doRandom=True) for mol in mols)
    orig = auto_mapper._run_one
    replies = {"rxnmapper": alternative, "slap": reordered}
    monkeypatch.setattr(auto_mapper, "_run_one",
                        lambda backend, rx: (replies[backend], 0.9) if backend in replies else orig(backend, rx))
    monkeypatch.setattr(auto_mapper, "_run_per_fragment", lambda *args: None)
    result = auto_mapper.map_reaction_auto(rxn)
    assert (result.ensemble_status, result.n_agree, result.mapped_rxn) == ("majority", 2, reordered)
    assert len(result.mappings) == 1 + len(mcs.alternatives)
    mcs_only = auto_mapper.map_reaction_auto(rxn, mappers=("mcs",))
    assert mcs_only.n_agree == 1
    assert {m.source_mode for m in mcs_only.mappings} == {"multi", "alternative"}
    # The two terminal carbons have the same graph and can be exchanged.
    symmetric = "[CH3:1][CH2:2][CH3:3]>>[CH3:3][CH2:2][CH3:1]"
    replies.update(rxnmapper=symmetric, slap="[CH3:8][CH2:9][CH3:7]>>[CH3:8][CH2:9][CH3:7]")
    result = auto_mapper.map_reaction_auto("CCC>>CCC", mappers=("rxnmapper", "slap"))
    assert (result.ensemble_status, result.n_agree, len(result.mappings)) == ("unanimous", 2, 1)
    # A changed ring adjacency gives a distinct correspondence.
    replies.update(rxnmapper="[CH2:1]1[CH2:2][CH2:3][CH2:4]1>>[CH2:1]1[CH2:2][CH2:3][CH2:4]1",
                   slap="[CH2:1]1[CH2:2][CH2:3][CH2:4]1>>[CH2:1]1[CH2:3][CH2:2][CH2:4]1")
    result = auto_mapper.map_reaction_auto("C1CCC1>>C1CCC1", mappers=("rxnmapper", "slap"))
    assert len(result.mappings) == 2


def test_migration_keeps_isotopes():
    flow = classify_atom_flow("[13CH4:1].[CH4:2]>>[CH4:3].[13CH4:4]")
    pairs = [(p["R_atom"]["map_num"], p["P_atom"]["map_num"]) for p in flow["cross_fragment_migration"]]
    assert pairs == [(1, 4), (2, 3)]
    assert flow["leaving"][0]["isotope"] == 13


def test_explicit_mapped_proton_transfer():
    rx = "[NH3+:1][H:4].[O-:2][CH3:3]>>[NH3:1].[O:2]([H:4])[CH3:3]"
    assert {(b.map_i, b.map_j, b.kind) for b in extract_bond_changes(rx, ignore_h=False)} == {
        (1, 4, "breaking"), (2, 4, "forming"),
    }
    moves, warnings = proj.derive_atom_moves(rx, ignore_h=False)
    assert not warnings
    assert [(m.moved_map, m.center_map, m.old_partner_maps) for m in moves] == [(4, 2, (1,))]
    assert not extract_bond_changes(rx)
    assert proj.derive_atom_moves(rx) == ([], [])


def test_compact_reaction_caps_cut_valence():
    rxn = "CO[C@H]1OC[C@H](O)[C@H](O)[C@H]1O.O>>CO.O[C@H]1OC[C@H](O)[C@H](O)[C@H]1O"
    compact = reaction_centre_subrxn(rxn)
    assert compact is not None
    for original, reduced in zip(rxn.split(">>"), compact.split(">>")):
        left, right = map(Chem.MolFromSmiles, (original, reduced))
        assert right.GetNumHeavyAtoms() < left.GetNumHeavyAtoms()
        assert not any(a.GetNumRadicalElectrons() or a.GetFormalCharge() for a in right.GetAtoms())


def test_pdb_atom_order_uses_recorded_bond_orders(tmp_path):
    path = pdb(tmp_path, "aldehyde", [
        atom(1, "C1", "LIG", "X", 1, "C", (0, 0, 0)),
        atom(2, "C2", "LIG", "X", 1, "C", (1.45, 0, 0)),
        atom(3, "O1", "LIG", "X", 1, "O", (2.06, 1.057, 0)),
        "CONECT    1    2", "CONECT    2    3    3",
    ])
    assert verify_ligand_atom_order(path, "LIG", "CC=O").matched
    assert not verify_ligand_atom_order(path, "LIG", "CCO").matched

    import gemmi

    struct = gemmi.read_structure(str(path))
    struct.setup_entities()
    doc = struct.make_mmcif_document()
    bonds = doc.sole_block().init_loop("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
    bonds.add_row(["LIG", "C1", "C2", "SING"])
    bonds.add_row(["LIG", "C2", "O1", "DOUB"])
    cif = tmp_path / "aldehyde.cif"
    doc.write_file(str(cif))
    assert verify_ligand_atom_order(cif, "X:1", "CC=O").matched
    assert not verify_ligand_atom_order(cif, "X:1", "CCO").matched


def test_sdf_bridge_checks_specified_stereochemistry(tmp_path):
    read = lambda p: Chem.SDMolSupplier(str(p), removeHs=False)[0]
    good = read(sdf(tmp_path, "same", "C[C@H](O)F"))
    bad = read(sdf(tmp_path, "opposite", "C[C@@H](O)F"))
    query = Chem.MolFromSmiles("C[C@H](O)F")
    assert len(bridge_smiles_to_sdf(query, good)) == 4
    with pytest.raises(ValueError, match="no SubstructMatch"):
        bridge_smiles_to_sdf(query, bad)
    for wrong in ("C[C@H]([O-])F", "C[C@H](O)[18F]"):
        with pytest.raises(ValueError, match="no SubstructMatch"):
            bridge_smiles_to_sdf(query, Chem.MolFromSmiles(wrong))


def test_build_rp_requires_a_matching_product_sdf(tmp_path, monkeypatch):
    substrate = [("CC", "C", (5, 0, 0)), ("OO", "O", (6.4, 0, 0))]
    cofactor = [("C1", "C", (0, 0, 0)), ("S1", "S", (-1.81, 0, 0)),
                ("C2", "C", (-2.6, 1.55, 0)), ("C3", "C", (-2.6, -1.55, 0))]
    r = pdb(tmp_path, "r", [
        *[atom(i, n, "UNL", "X", 1, el, xyz) for i, (n, el, xyz) in enumerate(substrate, 1)],
        *[atom(i, n, "COF", "Y", 2, el, xyz) for i, (n, el, xyz) in enumerate(cofactor, 3)],
    ])
    ref = pdb(tmp_path, "ref", [
        atom(i, n, "SUB", "X", 1, el, xyz) for i, (n, el, xyz) in enumerate(substrate, 1)
    ])
    opts = ["build-rp", "--r-complex", str(r), "--ref-pdb", str(ref),
            "--substrate-resname", "SUB", "--cofactor-resname", "COF"]
    for label, smiles in (("substrate", "C[O-]"), ("cofactor", "C[S+](C)C"),
                          ("product-substrate", "COC"), ("product-cofactor", "CSC")):
        opts += [f"--{label}-sdf", str(sdf(tmp_path, label, smiles))]
    monkeypatch.setattr(proj, "select_reaction_moves", lambda **kw: SimpleNamespace(
        mapped_rxn=kw["curated_mapped_rxn"], source="curated", diagnostics=[],
    ))
    valid = ("[CH3:1][S+:2]([CH3:3])[CH3:4].[CH3:5][O-:6]>>"
             "[CH3:3][S:2][CH3:4].[CH3:5][O:6][CH3:1]")
    bad = valid.replace("[CH3:5][O:6][CH3:1]", "[CH3:1][CH:5]=[O:6]")
    for title, mapped in (("valid", valid), ("bad", bad)):
        out = tmp_path / title
        result = CliRunner().invoke(cli, [*opts, "--curated-mapped-rxn", mapped, "--out", str(out)])
        if title == "valid":
            assert result.exit_code == 0, result.output
            assert (out / "P_complex.pdb").exists()
        else:
            assert result.exit_code != 0
            assert "--product-substrate-sdf" in result.output
            assert not (out / "P_complex.pdb").exists()


def test_project_moves_both_bond_endpoints(tmp_path):
    path = pdb(tmp_path, "r", [
        atom(1, "C1", "SUB", "X", 1, "C", (0, 0, 0)),
        atom(2, "BR", "SUB", "X", 1, "BR", (-1.9, 0, 0)),
        atom(3, "C2", "COF", "Y", 2, "C", (5, 0, 0)),
        atom(4, "CL", "COF", "Y", 2, "CL", (6.8, 0, 0)),
    ])
    rxn = "[CH3:1][Br:2].[CH3:3][Cl:4]>>[CH3:1][CH3:3].[Br-:2].[Cl-:4]"
    moves, warnings = proj.derive_atom_moves(rxn)
    assert not warnings and len(moves) == 2
    atoms = dict(enumerate(proj._parse_pdb(path)[0], 1))
    out = tmp_path / "product.pdb"
    proj.project_state(path, moves, atoms, out, strict=True)
    placed = parse_pdb(out).atoms
    assert dist(placed[0].coord, placed[2].coord) == pytest.approx(moves[0].bond_length, abs=0.002)
    mismatched = [moves[0], replace(moves[1], bond_length=2.0)]
    with pytest.raises(ValueError, match="forming bond"):
        proj.project_state(path, mismatched, atoms, tmp_path / "bad.pdb", strict=True)
    result = proj.project_state(path, mismatched, atoms, tmp_path / "partial.pdb")
    assert result["status"] == "partial_diagnostic" and result["warnings"]


def test_curated_projection_updates_pdb_connections(tmp_path):
    c1 = atom(1, "C1", "COF", "A", 7, "C", (0, 0, 0))
    c2 = atom(2, "C2", "LIG", "B", -7, "C", (1.5, 0, 0), ins="A")
    c3 = atom(3, "SG", "CYS", "A", 8, "S", (3, 0, 0))
    c4 = atom(4, "SG", "CYS", "A", 9, "S", (5, 0, 0))
    c5 = atom(5, "SG", "CYS", "B", 9, "S", (7, 0, 0))
    link = lambda a, b: "LINK        " + a[12:27] + " " * 15 + b[12:27]
    original = pdb(tmp_path, "original", [link(c1, c2), c1, c2])
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"drop_atoms": [["COF", "C1"]]}))
    dropped = tmp_path / "dropped.pdb"
    args = ["project-curated", "--spec", str(spec), "--r-pdb"]
    result = CliRunner().invoke(cli, [*args, str(original), "--out-pdb", str(dropped)])
    assert result.exit_code == 0, result.output
    assert not any(row.startswith("LINK") for row in dropped.read_text().splitlines())

    source = pdb(tmp_path, "r", [
        link(c1, c2), link(c2, c3), "SSBOND   1 CYS A    8    CYS A    9",
        "SSBOND   2 CYS A    8    CYS B    9",
        c1, c2, c3, c4, c5, "CONECT    2    1    3", "CONECT    1    2",
    ])
    out = tmp_path / "curated.pdb"
    spec.write_text(json.dumps({"drop_atoms": [["COF", "C1"], ["A:9", "SG"]],
                                "rename_atoms": [["LIG", "C2", "PRD", "C9"],
                                                 ["A:8", "SG", "CYS", "SX"]]}))
    result = CliRunner().invoke(cli, [*args, str(source), "--out-pdb", str(out)])
    assert result.exit_code == 0, result.output
    rows = out.read_text().splitlines()
    assert [row for row in rows if row.startswith("CONECT")] == ["CONECT    2    3"]
    assert not any(row.startswith("SSBOND") for row in rows)
    links = [row for row in rows if row.startswith("LINK")]
    assert [(row[12:16].strip(), row[42:46].strip()) for row in links] == [("C9", "SX"), ("SX", "SG")]


def test_metal_spec_uses_only_named_donors(tmp_path):
    source = pdb(tmp_path, "complex", [
        atom(1, "O1", "SUB", "X", 1, "O", (0, 0, 0)),
        atom(2, "OD1", "ASP", "A", 7, "O", (2, 0, 0), ins="A"),
        atom(3, "OE1", "GLU", "B", 8, "O", (-2, 0, 0)),
    ])
    out = tmp_path / "metal.pdb"
    for residue in ("ASP", "A:7A"):
        result = proj.place_metals(source, None, out,
                                   spec=[{"element": "ZN", "donor_atoms": [["SUB", "O1"], [residue, "OD1"]]}])
        assert result["metals"][0]["xyz"] == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="--metal-spec donor_atoms"):
        proj.place_metals(source, None, out, spec=[{"element": "ZN", "donor_atoms": [["A:7", "OD1"]]}])


def pair_search(tmp_path, r_dist, p_dist, *, kind="forming", clash_weight=0, close=False):
    docked = tmp_path / "docked"
    ca = [atom(i, "CA", "ALA", "A", i, "C",
               (0.1, 0, 0) if close and i == 1 else (30 + i, i % 5, i % 2))
          for i in range(1, 31)]
    for state, distance in (("R", r_dist), ("P", p_dist)):
        folder = docked / "af3" / "recv00" / state / "test"
        folder.mkdir(parents=True)
        pdb(folder, "receptor", ca)
        pdb(folder, "complex_top1", ca + [
            atom(40, "C1", "SUB", "X", 1, "C", (0, 0, 0)),
            atom(41, "O1", "SUB", "X", 1, "O", (distance, 0, 0)),
        ])
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"bond_changes_named": [
        {"kind": kind, "atoms": [{"resname": "SUB", "name": a} for a in ("C1", "O1")]},
    ]}))
    out = tmp_path / "pairs"
    result = CliRunner().invoke(cli, ["pair-search", "--docked-dir", str(docked), "--map-json", str(mapping),
                                      "--out", str(out), "--w-clash", str(clash_weight),
                                      "--w-rmsd", "0", "--w-react", str(int(not close))])
    assert result.exit_code == 0, result.output
    return json.loads((out / "summary.json").read_text())["pairs"][0]


def test_pair_search_uses_named_bond_direction(tmp_path):
    forming_dir, breaking_dir = tmp_path / "forming", tmp_path / "breaking"
    forming = pair_search(forming_dir, 1.52, 2.9)
    breaking = pair_search(breaking_dir, 1.52, 2.9, kind="breaking")
    assert forming["score_react_deviation"] == pytest.approx(2.76)
    assert breaking["score_react_deviation"] == pytest.approx(0.0)


def test_pair_search_counts_clashes_for_both_poses(tmp_path):
    meta = pair_search(tmp_path, 2.9, 2.9, clash_weight=2, close=True)
    assert meta["score_clash"] == 2
    assert meta["score_total"] == 4


def reaction_rows(distance, *, second="O1", chain="B", num=7, ins=" "):
    return [
        atom(1, "C1", "LIG", "A", 7, "C", (0, 0, 0)),
        atom(2, second, "LIG", chain, num, "O", (distance, 0, 0), ins=ins),
        atom(3, "C3", "LIG", "A", 7, "C", (0, 1.5, 0)),
    ]


def test_unassessed_edges_rank_last(tmp_path):
    r = pdb(tmp_path, "r", reaction_rows(3.1))
    p = pdb(tmp_path, "p", reaction_rows(1.4))
    perturbed = pdb(tmp_path, "perturbed", reaction_rows(2.0))
    missing = pdb(tmp_path, "missing", reaction_rows(1.4, second="O9"))
    ranked = rank_candidates([("missing", r, missing), ("measured", r, perturbed)], r, p)
    assert ranked[0].candidate_b == perturbed
    assert ranked[1].edge_score.reaction_geometry is None
    assert ranked[1].edge_score.missing_bonds > 0
    paths = beam_search_paths(r_poses=[r], im_poses=[missing, perturbed], p_poses=[p],
                              oracle_r=r, oracle_im=p, oracle_p=r, beam_size=1)
    assert paths[0].im_pdb == perturbed


def test_contact_penalty_distinguishes_chains_and_insertions(tmp_path):
    ligand = atom(1, "C1", "LIG", "X", 1, "C", (0, 0, 0))
    for chain, ins in (("B", " "), ("A", "A")):
        left = pdb(tmp_path, "a", [ligand, atom(2, "CA", "ALA", "A", 1, "C", (1, 0, 0))])
        right = pdb(tmp_path, "b", [ligand, atom(2, "CA", "ALA", chain, 1, "C", (1, 0, 0), ins=ins)])
        assert contact_continuity([parse_pdb(left), parse_pdb(right)]) == 1.0


def test_metal_score_counts_each_ligand_atom_once(tmp_path):
    path = pdb(tmp_path, "complex", [
        atom(1, "O1", "LIG", "X", 7, "O", (0, 0, 0)),
        atom(2, "O2", "LIG", "X", 7, "O", (9, 0, 0)),
        atom(3, "ZN", "ZN", "A", 8, "ZN", (2, 0, 0)),
        atom(4, "ZN", "ZN", "B", 8, "ZN", (-2, 0, 0)),
    ])
    state = dict.fromkeys(("docking", "clash", "af3_locator", "catalytic_geometry"), 0)
    state["metal_coordination"] = 1.0
    score = score_state(parse_pdb(path), ligand_resnames=["LIG"], metal_resnames=["ZN"], weights={"state": state})
    assert score.metal_coordination == 1.0


def test_oracle_includes_reacting_water_and_user_residues(tmp_path):
    ligand = [atom(1, "C1", "SUB", "X", 1, "C", (0, 0, 0)),
              atom(2, "C2", "SUB", "X", 1, "C", (0, -1.5, 0))]
    for residue, name in (("HOH", "OW"), ("ASP", "OD1")):
        r, p = (pdb(tmp_path, f"{residue}_{x}", ligand + [
            atom(3, name, residue, "A", -7, "O", (x, 0, 0), ins="A"),
        ]) for x in (3.1, 1.4))
        if residue == "HOH":
            assert evaluate_level1(r, p, r, p).success
        else:
            assert evaluate_level1(r, p, r, p, reactive_residues=("A:-7A",)).success
            result = CliRunner().invoke(cli, ["validate-oracle", "--candidate-a", str(r), "--candidate-b", str(p),
                                              "--oracle-a", str(r), "--oracle-b", str(p),
                                              "--reactive-residue", "A:-7A"])
            assert result.exit_code == 0, result.output


def test_oracle_rejects_extra_candidate_heavy_atoms(tmp_path):
    r = pdb(tmp_path, "r", reaction_rows(3.1))
    p = pdb(tmp_path, "p", reaction_rows(1.4))
    extra = pdb(tmp_path, "extra", reaction_rows(1.4) + [atom(4, "O2", "LIG", "B", 7, "O", (1, 1, 4))])
    res = evaluate_level1(r, extra, r, p)
    assert not res.success
    assert res.status == "matching_gap"
    assert res.extra_heavy_atoms_b == ["B:7/O2"]
    result = CliRunner().invoke(cli, ["validate-oracle", "--candidate-a", str(r), "--candidate-b", str(extra),
                                      "--oracle-a", str(r), "--oracle-b", str(p)])
    assert result.exit_code == 1
    assert json.loads(result.output)["extra_heavy_atoms_b"] == ["B:7/O2"]


def test_oracle_matches_same_named_residues_by_identity(tmp_path):
    for chain, number, ins in (("B", 7, " "), ("A", 7, "A"), ("A", "A000", "A")):
        for distance, state in ((3.1, "r"), (1.4, "p")):
            # Both residues have an atom with the same name and element.
            rows = [atom(1, "C", "LIG", "A", 7, "C", (0, 0, 0)),
                    atom(2, "O", "LIG", "A", 7, "O", (0, 1.5, 0)),
                    atom(3, "O", "LIG", chain, number, "O", (distance, 0, 0), ins=ins),
                    atom(4, "C", "LIG", chain, number, "C", (distance, -1.5, 0), ins=ins)]
            pdb(tmp_path, state, rows)
            pdb(tmp_path, "cand_" + state, rows[2:] + rows[:2])
        r, p = tmp_path / "r.pdb", tmp_path / "p.pdb"
        result = evaluate_level1(tmp_path / "cand_r.pdb", tmp_path / "cand_p.pdb", r, p)
        assert result.success
        assert max(result.reaction_center_distance_errors) < 1e-8
    # Preserve multi-character mmCIF chain names and decimal numbers beyond PDB width.
    import gemmi

    files = []
    for path in (tmp_path / "cand_r.pdb", tmp_path / "cand_p.pdb", r, p):
        structure = gemmi.read_structure(str(path))
        structure[0][0].name = "LONG"
        structure.setup_entities()
        dest = path.with_suffix(".cif")
        structure.make_mmcif_document().write_file(str(dest))
        files.append(dest)
    assert any(a.residue_id == "LONG:10000A" for a in parse_pdb(files[2]).atoms)
    assert evaluate_level1(*files).success
    # Distinct identifiers can be remapped explicitly on both candidate sides.
    for path in files[:2]:
        structure = gemmi.read_structure(str(path))
        structure[0][0].name = "CAND"
        structure.make_mmcif_document().write_file(str(path))
    assert evaluate_level1(*files, residue_map={"LONG:7": "CAND:7",
                                                "LONG:10000A": "CAND:10000A"}).success


def test_single_atom_water_and_ion_charge(tmp_path):
    source = pdb(tmp_path, "ions", [
        atom(1, "OW", "HOH", "A", 1, "O", (0, 0, 0)),
        atom(2, "ZN", "ZN", "A", 2, "ZN", (2, 0, 0), charge="3+"),
        atom(3, "ZN", "ZN", "A", 3, "ZN", (4, 0, 0)),
    ])
    water = proj.extract_ligand_from_pdb(source, "HOH")
    assert water == ("O", 1, "ok")
    assert proj.extract_ligand_from_pdb(source, "A:2") == ("[Zn+3]", 1, "metal")
    assert proj.extract_ligand_from_pdb(source, "A:3") == ("[Zn+2]", 1, "metal")


def test_hydrogen_isotopes_are_excluded_by_default(tmp_path):
    for isotope in ("H", "D", "T"):
        r, p = (pdb(tmp_path, name, [
            atom(1, "C1", "LIG", "X", 1, "C", (0, 0, 0)),
            atom(2, isotope, "LIG", "X", 1, isotope, (d, 0, 0)),
        ]) for name, d in (("r", 3.0), ("p", 1.1)))
        a, b = parse_pdb(r), parse_pdb(p)
        assert not infer_reaction_center(a, b)
        assert len(infer_reaction_center(a, b, include_hydrogen=True)) == 1


def test_map_to_pdb_pairs_isomers_by_graph(tmp_path):
    path = pdb(tmp_path, "complex", [
        atom(1, "C1", "ETH", "A", 1, "C", (0, 0, 0)),
        atom(2, "C2", "ETH", "A", 1, "C", (1.45, 0, 0)),
        atom(3, "O1", "ETH", "A", 1, "O", (2.78, 0.54, 0)),
        atom(4, "C1", "DME", "B", 1, "C", (10, 0, 0)),
        atom(5, "O1", "DME", "B", 1, "O", (11.43, 0, 0)),
        atom(6, "C2", "DME", "B", 1, "C", (12.1, 1.25, 0)),
    ])
    molecules = {"ETH": Chem.MolFromSmiles("CCO"), "DME": Chem.MolFromSmiles("COC")}
    mapped = proj.resolve_map_to_pdb(path, molecules, "[CH3:4][O:5][CH3:6].[CH3:1][CH2:2][OH:3]")
    assert {i: row.resname for i, row in mapped.items()} == {
        1: "ETH", 2: "ETH", 3: "ETH", 4: "DME", 5: "DME", 6: "DME",
    }


def test_oracle_superposes_two_points_and_one_point(tmp_path):
    source = lambda d: [atom(1, "C", "LIG", "X", 1, "C", (0, 0, 0)),
                        atom(2, "O", "LIG", "X", 1, "O", (d, 0, 0))]
    moved = lambda d: [atom(1, "C", "LIG", "X", 1, "C", (2, 4, 5)),
                       atom(2, "O", "LIG", "X", 1, "O", (2, 4 + d, 5))]
    r, p = pdb(tmp_path, "r", source(3.1)), pdb(tmp_path, "p", source(1.4))
    ca, cb = pdb(tmp_path, "ca", moved(3.1)), pdb(tmp_path, "cb", moved(1.4))
    result = evaluate_level1(ca, cb, r, p)
    assert result.success
    assert [result.heavy_atom_rmsd_a, result.heavy_atom_rmsd_b] == pytest.approx([0., 0.])
    reference, candidate = pdb(tmp_path, "one", source(3.1)[:1]), pdb(tmp_path, "shifted", moved(3.1)[:1])
    one = evaluate_level1(candidate, candidate, reference, reference)
    assert one.heavy_atom_rmsd_a == pytest.approx(0.)


def test_top_k_keeps_tie_order_and_drops_nonfinite():
    items = [("first", 1), ("nan", nan), ("second", 1), ("third", 1),
             ("pos_inf", inf), ("neg_inf", -inf)]
    assert [name for name, score in select_top_k(items, k=2, score_fn=lambda row: row[1])] == ["first", "second"]
    assert len(select_top_k(items, k=10, score_fn=lambda row: row[1])) == 3


def _conformer(smiles, seed=2, hydrogens=False):
    """Names, elements and coordinates (RDKit) of a molecule with map numbers; the name tells the map number."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    numbers = {a.GetIdx(): a.GetAtomMapNum() for a in mol.GetAtoms()}
    rows = [(f"{a.GetSymbol()}{numbers[a.GetIdx()] or 40 + a.GetIdx()}", a.GetSymbol(), tuple(p))
            for a, p in zip(mol.GetAtoms(), mol.GetConformer().GetPositions()) if hydrogens or a.GetAtomicNum() > 1]
    return mol, rows


@pytest.mark.parametrize("evidence", ["lengths", "hydrogens", "orders"])
@pytest.mark.parametrize("smiles", [
    "[CH3:1][C:2](=[O:3])[OH:4]", "[CH3:1][O:2][P:3](=[O:4])([OH:5])[S:6][CH3:7]", "[CH3:1][C:2](=[NH:3])[NH2:4]",
    "[O:1]=[CH:2][CH2:3][CH:4]([CH3:5])[CH2:6][CH2:7][OH:8]"])
def test_projection_does_not_depend_on_the_order_of_the_rows(tmp_path, smiles, evidence):
    """Atoms with the same connectivity keep their role: C=O and C-OH, =NH and NH2, CHO and CH2OH."""
    mol, rows = _conformer(smiles, hydrogens=evidence == "hydrogens")
    if evidence != "lengths":       # all bonds between heavy atoms of one pair of elements have the same length
        flat = Chem.Mol(mol)
        mean = {}
        for b in flat.GetBonds():
            mean.setdefault(frozenset(a.GetSymbol() for a in (b.GetBeginAtom(), b.GetEndAtom())), []).append(
                rdMolTransforms.GetBondLength(mol.GetConformer(), b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in flat.GetBonds():
            kind = frozenset(a.GetSymbol() for a in (b.GetBeginAtom(), b.GetEndAtom()))
            if "H" not in kind:
                rdMolTransforms.SetBondLength(flat.GetConformer(), b.GetBeginAtomIdx(), b.GetEndAtomIdx(),
                                              sum(mean[kind]) / len(mean[kind]))
        rows = [(name, el, tuple(p)) for (name, el, _), p in zip(rows, flat.GetConformer().GetPositions())]
    template = Chem.RemoveHs(mol)
    for a in template.GetAtoms():
        a.SetAtomMapNum(0)
    kekule = Chem.Mol(Chem.RemoveHs(mol))
    for order in range(6):
        shuffled = [rows[i] for i in np.random.default_rng(order).permutation(len(rows))]
        lines = [atom(i, name, "LIG", "X", 1, el, xyz) for i, (name, el, xyz) in enumerate(shuffled, start=1)]
        if evidence == "orders":
            serial = {name: i for i, (name, _, _) in enumerate(shuffled, start=1)}
            for b in kekule.GetBonds():
                i, j = (serial[f"{a.GetSymbol()}{a.GetAtomMapNum()}"] for a in (b.GetBeginAtom(), b.GetEndAtom()))
                lines.append(f"CONECT{i:5d}" + f"{j:5d}" * int(b.GetBondTypeAsDouble()))
        mapped = proj.resolve_map_to_pdb(pdb(tmp_path, "c", lines), {"LIG": template}, smiles)
        assert {n: a.name for n, a in mapped.items()} == {
            a.GetAtomMapNum(): f"{a.GetSymbol()}{a.GetAtomMapNum()}" for a in Chem.MolFromSmiles(smiles).GetAtoms()}


def test_projection_leaves_out_atoms_that_the_file_does_not_tell_apart(tmp_path, caplog):
    """Acetic acid with two C-O of 1.29 A: either O can be the one that reacts. In acetate they are the same."""
    rows = [("C1", "C", (-1.5, 0, 0)), ("C2", "C", (0, 0, 0)), ("O3", "O", (0.645, 1.117, 0)), ("O4", "O", (0.645, -1.117, 0))]
    path = pdb(tmp_path, "acid", [atom(i, n, "LIG", "X", 1, e, x) for i, (n, e, x) in enumerate(rows, start=1)])
    mapped = proj.resolve_map_to_pdb(path, {"LIG": Chem.MolFromSmiles("CC(=O)O")}, "[CH3:1][C:2](=[O:3])[OH:4]")
    assert {n: a.name for n, a in mapped.items()} == {1: "C1", 2: "C2"}
    assert "O3, O4" in caplog.text and "add-ligand-conect" in caplog.text
    move = [proj.AtomMove(4, 1, (), 1.4, "O", "C")]
    with pytest.raises(ValueError, match=r"unresolved projection map ids: \[4\]"):
        proj.project_state(path, move, mapped, tmp_path / "p.pdb", strict=True)
    with pytest.raises(ValueError, match="O3, O4"):
        proj.canonicalize_ligand_names(path, Chem.MolFromSmiles("CC(=O)O"), tmp_path / "n.pdb", target_resname="ACY",
                                       src_resname="LIG", ref_pdb=path, ref_resname="LIG")
    anion = proj.resolve_map_to_pdb(path, {"LIG": Chem.MolFromSmiles("CC(=O)[O-]")}, "[CH3:1][C:2](=[O:3])[O-:4]")
    assert sorted(anion) == [1, 2, 3, 4] and {anion[3].name, anion[4].name} == {"O3", "O4"}


@pytest.mark.parametrize("second", [("B", 1, " "), ("A", 2, " "), ("A", 1, "C")])
def test_reference_bond_belongs_to_one_copy_of_a_ligand(tmp_path, second):
    """The donor moves from 4.0 to 1.45 A from the first copy, and away from the second one."""
    def structure(name, x):
        return pdb(tmp_path, name, [
            atom(1, "O1", "DON", "D", 9, "O", (x, 0, 0)), atom(2, "C1", "LIG", "A", 1, "C", (0, 0, 0)),
            atom(3, "C1", "LIG", second[0], second[1], "C", (10, 0, 0), ins=second[2])])
    before, after = structure("a", 4.0), structure("b", 1.45)
    donor, first, other = proj._parse_pdb(before)[0]
    assert dist(donor.xyz, first.xyz) == 4.0 and dist(donor.xyz, other.xyz) == 6.0
    move = [proj.AtomMove(1, 2, (), 1.43, "O", "C")]
    right = proj.reconcile_moves_with_oracle(move, {1: donor, 2: first}, before, after)
    assert right.kept == move and right.uncovered_oracle_bonds == []
    wrong = proj.reconcile_moves_with_oracle(move, {1: donor, 2: other}, before, after)
    assert wrong.kept == [] and wrong.uncovered_oracle_bonds == [("DON/O1", "LIG A:1/C1")]
    # a docked complex has its own numbers: a unique residue is found by name, a repeated one is not guessed
    strange = replace(first, chain="X", resseq="7")
    assert proj.reconcile_moves_with_oracle(move, {1: replace(donor, chain="Y"), 2: first}, before, after).kept == move
    result = proj.reconcile_moves_with_oracle(move, {1: donor, 2: strange}, before, after)
    assert result.kept == [] and "LIG X:7" in result.dropped[0]["reason"]


def test_metal_is_placed_among_its_donors_in_a_crystal_site(tmp_path):
    """PDB 1HCK: Mg of the ATP site, taken out first, so that the ion in the output is the placed one."""
    from tests.unit.test_cofactor_state import PDB_1HCK_ATP_SITE

    rows = [ln for ln in PDB_1HCK_ATP_SITE.splitlines() if ln.startswith(("ATOM", "HETATM"))]
    xyz = {(f"A:{int(ln[22:26])}", ln[12:16].strip()): np.array([float(ln[k:k + 8]) for k in (30, 38, 46)]) for ln in rows}
    true = xyz.pop(("A:401", "MG"))
    source = pdb(tmp_path, "source", rows)
    empty = pdb(tmp_path, "empty", [ln for ln in rows if ln[17:20].strip() != "MG"])
    donors = {k: v for k, v in xyz.items() if k[1][0] in "ONS"}
    near = [k for k, v in donors.items() if k[0] == "A:400" and np.linalg.norm(v - true) <= 2.8]
    centre = np.mean([donors[k] for k in near], axis=0)
    protein = [k for k, v in donors.items() if k[0] != "A:400" and np.linalg.norm(v - centre) <= 3.5]
    assert near == [("A:400", "O2B"), ("A:400", "O1A")] and protein     # ATP
    chosen = {"spec": [{"element": "MG", "donor_atoms": [list(k) for k in (*near, *protein)]}]}
    expected = np.mean([donors[k] for k in (*near, *protein)], axis=0)
    for name, kwargs in (("named", chosen), ("found", {})):
        out = tmp_path / f"{name}.pdb"
        proj.place_metals(empty, None if kwargs else source, out, **kwargs)
        (ion,) = [a for a in parse_pdb(out).atoms if a.element == "MG"]
        assert np.linalg.norm(ion.coord - expected) < 0.01
        assert np.linalg.norm(ion.coord - true) < 2.0
