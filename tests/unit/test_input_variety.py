"""Inputs that differ from the usual single-chain, single-copy, hand-prepared PDB."""
from __future__ import annotations

import json

import gemmi
import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from enzyrxpair.aam.minimal_change import map_minimal_change
from enzyrxpair.docking import assembly as asm
from enzyrxpair.docking.assembly import AssemblySpec, parse_entry, run_assembly
from enzyrxpair.docking.cofactor_inject import extract_cofactor_to_sdf
from enzyrxpair.docking.reactive_distance import compute_reactive_distance
from enzyrxpair.handoff import prepare_handoff
from enzyrxpair.ligand_conect import add_ligand_conect
from enzyrxpair.mdflow_input import _restore_names, build_mdflow_input
from enzyrxpair.receptor.curator import curate_receptor
from enzyrxpair.validation.structure_check import validate_complex, validate_component


def atom(i, name, res, chain, n, xyz, el, record="HETATM", icode=" ", alt=" ", occ=1.0, q=""):
    field = f"{name:<4s}" if len(el) == 2 else f" {name:<3s}"
    return (f"{record:<6s}{i:5d} {field}{alt}{res:>3s} {chain}{n:4d}{icode}   "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}  0.00          {el:>2s}{q}\n")


PROTEIN = atom(1, "CA", "ALA", "A", 1, (25, 25, 25), "C", record="ATOM")


def methanol(chain="Q", number=7, icode=" ", first=2, at=(0, 0, 0)):
    return (atom(first, "C1", "MOH", chain, number, at, "C", icode=icode)
            + atom(first + 1, "O1", "MOH", chain, number, (at[0] + 1.4, *at[1:]), "O", icode=icode))


def water(chain="W", number=8, i=9, at=(6, 0, 0)):
    return atom(i, "O", "HOH", chain, number, at, "O")


def put(path, text):
    path.write_text(text)
    return path


def sdf(path, *smiles):
    with Chem.SDWriter(str(path)) as w:
        for smi in smiles:
            mol = Chem.AddHs(Chem.MolFromSmiles(smi))
            AllChem.EmbedMolecule(mol, randomSeed=42)
            w.write(mol)
    return path


SAME = {"R": "[CH3:1][OH:2].[OH2:3]", "P": "[CH3:1][OH:2].[OH2:3]"}


def spec(tmp_path, receptor, states, mapped=SAME, out="out", **kwargs):
    receptors = receptor if isinstance(receptor, dict) else {"R": receptor, "P": receptor}
    return AssemblySpec(states={s: [parse_entry(e) for e in v] for s, v in states.items()}, mapped_smiles=mapped,
                        receptors=receptors, out_dir=tmp_path / out, pocket_center=(0, 0, 0),
                        pocket_size=(20, 20, 20), n_seeds=1, n_conformers=3, **kwargs)


# ---------------------------------------------------------------- atom mapping


def test_mapping_is_one_to_one_when_rings_and_branches_have_the_same_edges():
    res = map_minimal_change("CC12CCC1C2>>C12C3C1C23.CC")
    r, p = (Chem.MolFromSmiles(x) for x in res.mapped_rxn.split(">>"))
    numbers = [sorted(a.GetAtomMapNum() for a in m.GetAtoms()) for m in (r, p)]
    assert numbers[0] == numbers[1] == [1, 2, 3, 4, 5, 6]
    assert res.n_bonds_changed == 4         # the optimum over all 720 pairings


def test_isotope_label_is_followed():
    res = map_minimal_change("CC[18OH].O>>CCO.[18OH2]")
    r, p = (Chem.MolFromSmiles(x) for x in res.mapped_rxn.split(">>"))
    (a,), (b,) = ([x.GetAtomMapNum() for x in m.GetAtoms() if x.GetIsotope() == 18] for m in (r, p))
    assert a == b and res.n_bonds_changed == 2


# ---------------------------------------------------------------- assembly


def test_conditions_hold_for_molecules_that_are_all_in_the_receptor(tmp_path):
    text = PROTEIN + atom(2, "C1", "CLM", "Q", 7, (0, 0, 0), "C") + atom(3, "CL1", "CLM", "Q", 7, (1.78, 0, 0), "CL")
    mapped = {"R": "[CH3:1][Cl:2].[OH-:3]", "P": "[CH3:1][OH:3].[Cl-:2]"}
    states = {"R": ["receptor:Q:7", "receptor:W:8"],
              "P": [{"sdf": sdf(tmp_path / "m.sdf", "CO"), "resname": "MOH"},
                    {"sdf": sdf(tmp_path / "c.sdf", "[Cl-]"), "resname": "CLI"}]}
    far = put(tmp_path / "far.pdb", text + water(at=(-9, 0, 0)) + "END\n")
    with pytest.raises(RuntimeError, match="9.00 A apart"):
        run_assembly(spec(tmp_path, far, states, mapped, "a"))
    near = put(tmp_path / "near.pdb", text + water(at=(-3, 0, 0)) + "END\n")
    assert run_assembly(spec(tmp_path, near, states, mapped, "b", angles=((3, 1, 2, 150.0),)))["status"] == "success"
    side = put(tmp_path / "side.pdb", text + water(at=(0, 3, 0)) + "END\n")
    with pytest.raises(RuntimeError, match="angle 3-1-2 is 90 degrees"):
        run_assembly(spec(tmp_path, side, states, mapped, "c", angles=((3, 1, 2, 150.0),)))


def test_receptors_of_two_states(tmp_path):
    seed = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    states = {"R": ["receptor:Q:7", "receptor:W:8"],
              "P": [{"residue": "X:1", "resname": "MOH", "sdf": sdf(tmp_path / "m.sdf", "CO")},
                    {"residue": "Y:1", "resname": "WTR", "sdf": sdf(tmp_path / "w.sdf", "O")}]}
    moved = put(tmp_path / "moved.pdb", PROTEIN.replace("  25.000  25.000", " 100.000  25.000") + "END\n")
    with pytest.raises(ValueError, match="not superposed"):
        run_assembly(spec(tmp_path, {"R": seed, "P": moved}, states, out="a"))
    # an ion that has the number of a seed molecule is not that molecule
    ion = put(tmp_path / "ion.pdb", PROTEIN + atom(5, "ZN", "ZN", "Q", 7, (12, 12, 12), "ZN") + "END\n")
    s = run_assembly(spec(tmp_path, {"R": seed, "P": ion}, states, out="b"))
    assert " ZN " in open(s["final_candidate"]["complex_pdb_by_state"]["P"]).read()


def test_other_state_recognises_residues_without_sdf(tmp_path):
    receptor = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    assert [c["residue"] for c in s["final_candidate"]["components_by_state"]["P"]] == ["Q:7", "W:8"]


def test_change_of_the_recorded_state_is_reported(tmp_path):
    text = PROTEIN + atom(2, "C1", "MOH", "Q", 7, (0, 0, 0), "C") + atom(3, "O1", "MOH", "Q", 7, (1.4, 0, 0), "O", q="1-")
    receptor = put(tmp_path / "r.pdb", text + water() + "END\n")
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    assert s["search"]["receptor_state_changes"] == [
        {"residue": "Q:7", "formal_charge": {"receptor": -1, "smiles": 0}}]


@pytest.mark.parametrize("selector, icode, number, chain", [
    ("receptor: :-7", " ", -7, " "), ("receptor::-7", " ", -7, " "), ("receptor:Q:7A", "A", 7, "Q")])
def test_blank_chain_negative_number_and_insertion_code(tmp_path, selector, icode, number, chain):
    text = PROTEIN + methanol(chain, number, icode) + water()
    if icode != " ":
        text += methanol(chain, number, " ", 20, (0, 9, 0))         # the same number without the code
    receptor = put(tmp_path / "r.pdb", text + "END\n")
    entries = [selector, "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    assert s["status"] == "success"
    lines = [ln for ln in open(s["final_candidate"]["complex_pdb_by_state"]["P"]) if ln[17:20] == "MOH"]
    own = [ln for ln in lines if ln[26] == icode and ln[76:78].strip() != "H"]
    assert {ln[21:27] for ln in own} == {f"{chain}{number:4d}{icode}"}
    assert min(float(ln[38:46]) for ln in own) < 1.0
    with pytest.raises(ValueError, match="CHAIN:RESSEQ"):
        parse_entry("receptor:Q")


def test_copies_follow_the_map_numbers_of_their_sdf(tmp_path):
    a, b = sdf(tmp_path / "a.sdf", "[CH3:10][OH:11]"), sdf(tmp_path / "b.sdf", "[CH3:1][OH:2]")
    states = [parse_entry({"sdf": a, "resname": "MOA"}), parse_entry({"sdf": b, "resname": "MOB"})]
    got = asm.load_components("R", states, "[CH3:1][OH:2].[CH3:10][OH:11]", PROTEIN, seed_state=True)
    assert [sorted(c.maps) for c in got] == [[10, 11], [1, 2]]


def test_sdf_with_two_records_is_refused(tmp_path):
    from enzyrxpair.docking.coupled import _read_sdf_explicit_h

    path = sdf(tmp_path / "two.sdf", "CO", "O")
    for read in (asm._read_sdf, _read_sdf_explicit_h):
        with pytest.raises(ValueError, match="several molecules"):
            read(path)


# ---------------------------------------------------------------- curation


def test_metal_and_disulfide_named_only_by_conect(tmp_path):
    text = (PROTEIN + methanol() + atom(4, "MG", "MG", "M", 1, (1.4, 2.1, 0), "MG")
            + atom(5, "SG", "CYS", "A", 2, (0, 9, 0), "S", record="ATOM")
            + atom(6, "SG", "CYS", "B", 3, (2.04, 9, 0), "S", record="ATOM")
            + "CONECT    2    3\nCONECT    4    3\nCONECT    5    6\nEND\n")
    res = curate_receptor(put(tmp_path / "a.pdb", text), tmp_path / "c", source_mode="product", ligand_resnames=["MOH"])
    lines = res.receptor_pdb.read_text().splitlines()
    (link,), (bridge,) = ([ln for ln in lines if ln.startswith(x)] for x in ("LINK", "SSBOND"))
    assert (link[12:16].strip(), link[17:20].strip(), link[42:46].strip(), link[47:50].strip()) == ("MG", "MG", "O1", "MOH")
    assert (bridge[15], bridge[17:21].strip(), bridge[29], bridge[31:35].strip()) == ("A", "2", "B", "3")
    parsed = gemmi.read_pdb_string("\n".join(lines) + "\n")
    assert sorted(c.type.name for c in parsed.connections) == ["Disulf", "MetalC"]


def test_occupancy_and_not_the_number_of_atoms_decides_the_alternate_location(tmp_path):
    text = (PROTEIN + atom(2, "C1", "MOH", "Q", 7, (0, 0, 0), "C", alt="A", occ=0.6)
            + atom(3, "C1", "MOH", "Q", 7, (2.8, 0, 0), "C", alt="B", occ=0.4)
            + atom(4, "O1", "MOH", "Q", 7, (1.4, 0, 0), "O", alt="B", occ=0.4) + "END\n")
    curate_receptor(put(tmp_path / "a.pdb", text), tmp_path / "c", source_mode="product", ligand_resnames=["MOH"])
    assert json.loads((tmp_path / "c/pocket.json").read_text())["altloc_residues_resolved"] == ["MOH Q   7 (A)"]


@pytest.mark.parametrize("chain", [None, "A"])
def test_several_models_are_refused(tmp_path, chain):
    path = put(tmp_path / "nmr.pdb", f"MODEL        1\n{PROTEIN}ENDMDL\nMODEL        2\n{PROTEIN}ENDMDL\nEND\n")
    with pytest.raises(ValueError, match="holds 2 models"):
        curate_receptor(path, tmp_path / "c", source_mode="apo", chain=chain)


def test_mmcif_chains_with_long_names_stay_apart_and_can_be_selected(tmp_path):
    st = gemmi.read_pdb_string(PROTEIN + "TER\n" + PROTEIN.replace("ALA A", "ALA B").replace("25.000", "35.000") + "END\n")
    st[0][0].name, st[0][1].name = "AA", "BA"
    st.setup_entities()
    path = tmp_path / "long.cif"
    st.make_mmcif_document().write_file(str(path))
    text = curate_receptor(path, tmp_path / "c", source_mode="apo").receptor_pdb.read_text()
    chains = [ln[20:22] for ln in text.splitlines() if ln.startswith("ATOM")]
    assert len(set(chains)) == 2 and all(c[0] == " " for c in chains)
    one = curate_receptor(path, tmp_path / "d", source_mode="apo", chain=chains[0].strip()).receptor_pdb.read_text()
    assert sum(ln.startswith("ATOM") for ln in one.splitlines()) == 1


# ---------------------------------------------------------------- superposition and cofactors


@pytest.fixture
def dimer(tmp_path):
    rng = np.random.default_rng(3)
    xyz = np.cumsum(rng.normal(0, 2.2, (40, 3)), axis=0)
    names = ["ALA", "GLY", "SER", "LEU", "ASP", "LYS", "PHE", "TRP"]
    text = "".join(atom(1 + i + 40 * k, "CA", names[(i * 5) % 8], c, i + 1, p + [50.0 * k, 0, 0], "C", record="ATOM")
                   for k, c in enumerate("AB") for i, p in enumerate(xyz))
    site = xyz[20] + [54.0, 0, 0]
    ligand = (atom(101, "C1", "COF", "B", 90, site, "C") + atom(102, "O1", "COF", "B", 90, site + [1.22, 0, 0], "O"))
    return put(tmp_path / "dimer.pdb", text + "END\n"), put(
        tmp_path / "holo.pdb", text + ligand + "CONECT  101  102  102\nEND\n"), site


@pytest.mark.parametrize("cif", [False, True])
def test_cofactor_stays_with_its_subunit_and_keeps_bond_orders(tmp_path, dimer, cif):
    receptor, holo, site = dimer
    if cif:
        gemmi.read_structure(str(holo)).make_mmcif_document().write_file(str(tmp_path / "holo.cif"))
        holo = tmp_path / "holo.cif"
    extract_cofactor_to_sdf(holo, "COF", receptor, tmp_path / "a.sdf", smiles="C=O" if cif else None)
    mol = Chem.SDMolSupplier(str(tmp_path / "a.sdf"))[0]
    assert np.linalg.norm(mol.GetConformer().GetPositions()[0] - site) < 0.01
    assert [b.GetBondTypeAsDouble() for b in mol.GetBonds()] == [2.0]


# ---------------------------------------------------------------- bonds, checks, handoff


def test_bond_between_two_named_residues_survives(tmp_path):
    text = PROTEIN + atom(2, "C1", "ONE", " ", -1, (0, 0, 0), "C") + atom(3, "C1", "TWO", "X", 2, (1.5, 0, 0), "C")
    src = put(tmp_path / "a.pdb", text + "CONECT    2    3\nEND\n")
    add_ligand_conect(src, tmp_path / "b.pdb", ["ONE:C", "TWO:C"])
    assert "CONECT    2    3" in (tmp_path / "b.pdb").read_text()
    src = put(tmp_path / "c.pdb", text + "END\n")
    add_ligand_conect(src, tmp_path / "d.pdb", [], [":-1:C1-X:2:C1"])
    assert "CONECT    2    3" in (tmp_path / "d.pdb").read_text()


def test_hydrogen_without_a_bond_fails_validation(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    names = ["C1", "O1", "H1", "H2", "H3", "H4"]
    lines = "".join(atom(2 + i, names[i], "MOH", "X", 1, p, a.GetSymbol())
                    for i, (a, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions())))
    bonds = "".join(f"CONECT{2 + b.GetBeginAtomIdx():5d}{2 + b.GetEndAtomIdx():5d}\n" for b in mol.GetBonds())
    assert validate_complex(put(tmp_path / "a.pdb", PROTEIN + lines + bonds + "END\n"), "CO").overall_ok
    stray = lines + atom(20, "H9", "MOH", "X", 1, (9, 9, 9), "H")
    assert not validate_complex(put(tmp_path / "b.pdb", PROTEIN + stray + bonds + "END\n"), "CO").overall_ok


def test_chain_residue_needs_recorded_bonds(tmp_path):
    gly = "".join(atom(10 + i, n, "GLY", "A", 6, p, el, record="ATOM") for i, (n, p, el) in enumerate((
        ("N", (-1.4, 0, 0), "N"), ("CA", (0, 0, 0), "C"), ("C", (1.5, 0, 0), "C"), ("O", (1.7, 1.2, 0), "O"))))
    bonds = "CONECT   10   11\nCONECT   11   12\nCONECT   12   13   13\n"
    for protein in (PROTEIN, PROTEIN.replace("A   1", "A   5")):        # with and without atoms to compare
        bare = put(tmp_path / "a.pdb", protein + gly + "END\n")
        assert "valence" in validate_component(bare, "NCC=O", "A:6", linked=True)["failed"]
        full = put(tmp_path / "b.pdb", protein + gly + bonds + "END\n")
        assert validate_component(full, "NCC=O", "A:6", linked=True)["ok"]


@pytest.mark.parametrize("first, second", [("O1", "O2"), ("O2", "O1")])
def test_reactive_distance_uses_recorded_charges(tmp_path, first, second):
    text = (atom(1, "C1", "ACT", "X", 1, (-1.5, 0, 0), "C") + atom(2, "C2", "ACT", "X", 1, (0, 0, 0), "C")
            + "".join(sorted((atom(3, first, "ACT", "X", 1, (0.61, 1.0566, 0), "O"),
                              atom(4, second, "ACT", "X", 1, (0.67, -1.1605, 0), "O", q="1-")), key=lambda ln: ln[12:16])))
    pdb = put(tmp_path / "a.pdb", text + "CONECT    1    2\nCONECT    2    3    3    4\nEND\n")
    put(tmp_path / "m.json", json.dumps({"mapped_smiles": {"R": "[CH3:1][C:2](=[O:3])[O-:4]", "P": "[CH3:1][CH:2]=[O:3].[OH-:4]"},
                                         "bond_changes": [{"map_i": 2, "map_j": 4, "kind": "breaking"}]}))
    assert compute_reactive_distance(pdb, tmp_path / "m.json", "R")["mean"] == pytest.approx(1.34, abs=2e-3)


def test_handoff_checks_the_atom_table(tmp_path):
    receptor = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    table = s["final_candidate"]["components_by_state"]["R"]
    pdb = tmp_path / "out/final_candidate_R_complex.pdb"
    assert prepare_handoff(pdb, None, tmp_path / "ok", components=table)["status"] == "candidate_for_review"
    table[0]["atoms"][0]["name"] = "ABSENT"
    assert prepare_handoff(pdb, None, tmp_path / "bad", components=table)["status"] == "rejected"


# ---------------------------------------------------------------- md-flow input


def _md(tmp_path, text, components, chains=("A",), out="md"):
    put(tmp_path / "c.pdb", text)
    path = put(tmp_path / "s.yaml", yaml.safe_dump({"complex": "c.pdb", "protein": {"chains": list(chains)},
                                                    "components": components}))
    return build_mdflow_input(path, tmp_path / out)


def test_part_of_a_residue_cannot_be_a_component(tmp_path):
    with pytest.raises(ValueError, match="takes 1 of the 2 atoms"):
        _md(tmp_path, PROTEIN + methanol() + "END\n", [{"from": {"chain": "Q", "resseq": 7, "name": "O1"}, "smiles": "O"}])


def test_disulfide_named_only_by_conect_reaches_mdflow(tmp_path):
    text = (atom(2, "SG", "CYS", "A", 2, (0, 0, 0), "S", record="ATOM") + atom(3, "SG", "CYS", "B", 3, (2.04, 0, 0), "S", record="ATOM"))
    m = _md(tmp_path, text + "CONECT    2    3\nEND\n", [], chains=("A", "B"))
    assert m["disulfides"] == [["CYS A:2", "CYS B:3"]]


def test_parameters_take_the_atom_names_of_the_structure(tmp_path):
    """antechamber writes CL1 as Cl1, and tleap tells the case."""
    pdb = put(tmp_path / "D.pdb", atom(1, "CL1", "DCE", "X", 1, (0, 0, 0), "CL") + atom(2, "C1", "DCE", "X", 1, (1.8, 0, 0), "C"))
    row = "   {0}  {1:<4s}  {2}    M    3   2   1     1.540   111.208  -180.000 -0.258000\n"
    prep = put(tmp_path / "D.prep", row.format(4, "Cl1", "cl") + row.format(5, "C1", "c3") + "\nIMPROPER\n Cl1  C1  C1  C1\n")
    _restore_names(prep, pdb)
    assert "CL1   cl" in prep.read_text() and " CL1  C1" in prep.read_text() and "Cl1" not in prep.read_text()
    put(prep, row.format(4, "Br1", "br"))
    with pytest.raises(ValueError, match="not atoms of"):
        _restore_names(prep, pdb)
