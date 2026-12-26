"""Chemical identity and fresh-result controls for the docking review fixes."""

import json
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.docking import bridge_smiles, coupled, meeko_prep, receptor_prep
from pairzyme.docking.multipass_seed import MultipassSpec, run_multipass_seed_dock


@pytest.fixture
def meeko_available():
    pytest.importorskip("meeko", reason="install the docking extra for PDBQT correspondence controls")


def molecule(smiles, *, interspersed=False):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=19) == 0
    if interspersed:
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
        hs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
        order = [heavy[0], hs[0], *heavy[1:], *hs[1:]]
        mol = Chem.RenumberAtoms(mol, order)
    return mol


def sdf(mol, path):
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    return path


def pose(pdbqt, *, reverse=False, translate=0.0):
    lines = pdbqt.splitlines()
    atoms = [line for line in lines if line.startswith(("ATOM", "HETATM"))]
    if reverse:
        atoms.reverse()
    atoms = iter(atoms)
    out = []
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            line = next(atoms)
            x = float(line[30:38]) + translate
            line = line[:30] + f"{x:8.3f}" + line[38:]
        out.append(line)
    return "MODEL        1\nREMARK VINA RESULT: -7.0 0.0 0.0\n" + "\n".join(out) + "\nENDMDL\n"


def receptor(path):
    path.write_text("ATOM     40  CA  ALA A   1      50.000  50.000  50.000  1.00  0.00           C\nEND\n")
    return path


def run_spec(tmp_path, *, interspersed=True, permuted_heavy=False):
    mol = molecule("CCO", interspersed=interspersed)
    if permuted_heavy:
        mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    return coupled.CoupledRunSpec(
        case="identity", states=["R", "P"], seed_state="R",
        state_sdf={st: sdf(mol, tmp_path / f"{st}.sdf") for st in ("R", "P")},
        state_aam_smiles_mol={st: Chem.MolFromSmiles("[CH3:1][CH2:2][OH:3]") for st in ("R", "P")},
        receptor_pdb=receptor(tmp_path / "receptor.pdb"),
        pocket_center=(0., 0., 0.), pocket_size=(20., 20., 20.),
        out_dir=tmp_path / "run", top_seed=1,
    )


def mock_receptor(monkeypatch):
    pytest.importorskip("meeko", reason="install the docking extra for PDBQT correspondence controls")
    def prepare(_input, output, **kwargs):
        Path(output).write_text("REMARK receptor\n")
        return output
    monkeypatch.setattr(receptor_prep, "receptor_pdb_to_pdbqt", prepare)


def test_core_uses_original_sdf_rows_with_interspersed_hydrogen():
    mol = molecule("CCO", interspersed=True)
    rows = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    xyz = [(float(i), 2., 3.) for i in rows]
    core, pairs, selected_xyz = coupled.build_core_from_state_side(mol, [(i, i) for i in rows], xyz)
    assert [a.GetSymbol() for a in core.GetAtoms()] == ["C", "C", "O"]
    assert pairs == [(i, i) for i in rows]
    assert list(map(tuple, core.GetConformer().GetPositions())) == selected_xyz == xyz


@pytest.mark.parametrize("interspersed,permuted_heavy", [(False, False), (True, False), (True, True)])
def test_coupled_preserves_seed_identity_after_pdbqt_permutation(tmp_path, monkeypatch, interspersed, permuted_heavy):
    mock_receptor(monkeypatch)
    spec = run_spec(tmp_path, interspersed=interspersed, permuted_heavy=permuted_heavy)
    def dock(_receptor, ligand, output, **kwargs):
        Path(output).write_text(pose(Path(ligand).read_text(), reverse=True))
    result = coupled.run_coupled(spec, run_gnina_fn=dock)
    assert result.final_candidate is not None
    assert result.final_candidate.mcs_rmsd_pocket["P"] < 0.002
    native = Chem.RemoveHs(Chem.SDMolSupplier(str(spec.state_sdf["R"]), removeHs=False)[0])
    seed = Chem.MolFromPDBFile(str(spec.out_dir / "seed_R_top1.pdb"), removeHs=True, proximityBonding=False)
    assert seed is not None
    assert Chem.MolToSmiles(seed) == Chem.MolToSmiles(native)
    for actual, expected in zip(seed.GetConformer().GetPositions(), native.GetConformer().GetPositions(), strict=True):
        assert list(actual) == pytest.approx(list(expected), abs=0.001)


def test_coupled_no_result_is_diagnostic_and_cannot_reuse_shortcuts(tmp_path, monkeypatch):
    mock_receptor(monkeypatch)
    spec = run_spec(tmp_path, interspersed=False)
    def convert(_block, output, _resname, **kwargs):
        mol = Chem.SDMolSupplier(str(spec.state_sdf["R"]), removeHs=False)[0]
        coupled._rdkit_mol_to_pdb(mol, output, resname="UNL")
    monkeypatch.setattr(coupled, "_gnina_pose_block_to_pdb", convert)
    def dock(_receptor, ligand, output, **kwargs):
        Path(output).write_text(pose(Path(ligand).read_text()))
    first = coupled.run_coupled(spec, run_gnina_fn=dock)
    assert first.final_candidate is not None
    old = (spec.out_dir / "final_candidate_R_complex.pdb").read_bytes()
    def fail(*args, **kwargs):
        raise RuntimeError("controlled candidate failure")
    monkeypatch.setattr(coupled, "constrained_embed", fail)
    second = coupled.run_coupled(spec, run_gnina_fn=dock)
    assert second.final_candidate is None
    data = json.loads(second.summary_json.read_text())
    assert data["final_candidate"] is None
    assert not list(spec.out_dir.glob("final_candidate_*_complex.pdb"))
    assert data["status"] == "no_candidates"
    archived = list((spec.out_dir / "previous_results").glob("*/final_candidate_R_complex.pdb"))
    assert len(archived) == 1 and archived[0].read_bytes() == old


def test_static_merge_keeps_serials_receptor_records_and_native_bonds(tmp_path):
    rec = receptor(tmp_path / "rec.pdb")
    original = rec.read_text().replace("END\n", "")
    original = original.replace("ATOM     40", "ATOM      1")
    original += "HETATM   70  S1  COF A   2      52.000  50.000  50.000  1.00  0.00           S\n"
    original += "LINK         CA  ALA A   1                 S1  COF A   2\n"
    original += "SSBOND   1 CYS A    3    CYS A    4\nCONECT    1   70\nEND\n"
    rec.write_text(original)
    byproduct = sdf(molecule("O=C=O"), tmp_path / "co2.sdf")
    output = coupled.merge_static_byproducts(rec, [byproduct], tmp_path / "merged.pdb")
    lines = output.read_text().splitlines()
    serials = [int(line[6:11]) for line in lines if line.startswith(("ATOM", "HETATM"))]
    assert len(serials) == len(set(serials))
    assert serials[:2] == [1, 70]
    assert min(serials[2:]) > 70
    for record in ("LINK", "SSBOND", "CONECT    1   70"):
        assert any(line.startswith(record) for line in lines)
    bpr = "\n".join(line for line in lines if not line.startswith(("ATOM", "LINK", "SSBOND"))
                    and not (line.startswith("HETATM") and int(line[6:11]) == 70)
                    and not line.startswith("CONECT    1"))
    mol = Chem.MolFromPDBBlock(bpr, proximityBonding=False, removeHs=True)
    assert Chem.MolToSmiles(mol) == "O=C=O"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.usefixtures("meeko_available")
def test_multipass_resolves_acceptor_from_meeko_serial_map(tmp_path, reverse, reject):
    mol = molecule("CCO", interspersed=True)
    lig = tmp_path / "lig.pdbqt"
    meeko_prep.write_mol_pdbqt(mol, lig)
    r = tmp_path / "rec.pdb"
    acceptor = mol.GetConformer().GetAtomPosition(3)  # oxygen after interspersed H
    x, y, z = acceptor.x + 3.0, acceptor.y, acceptor.z
    r.write_text(f"HETATM    1  CE  SAM A   2    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\nEND\n")
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"mapped_smiles": {
        "R": "[CH3:1][CH2:2][OH:3]", "P": "[CH3:1][CH2:2][O:3][CH3:4]"}}))
    def dock(_receptor, ligand, output, **kwargs):
        Path(output).write_text(pose(Path(ligand).read_text(), reverse=reverse))
    kwargs = dict(spec=MultipassSpec("SAM", "CE", n_seeds=1, nac_threshold_aa=2.0 if reject else 5.0),
                  pocket_center=(0., 0., 0.), pocket_size=(20., 20., 20.),
                  map_json_path=mapping, num_modes=1, exhaustiveness=1, cpu=1,
                  run_gnina_fn=dock)
    if reject:
        with pytest.raises(RuntimeError, match="0 of .* poses passed NAC threshold"):
            run_multipass_seed_dock(r, r, lig, tmp_path / "out.pdbqt", **kwargs)
        return
    result = run_multipass_seed_dock(r, r, lig, tmp_path / "out.pdbqt", **kwargs)
    assert result["top_k"][0]["nac_distance_aa"] == pytest.approx(3.0, abs=0.002)


@pytest.mark.parametrize("smiles", ["C=CC[C@H](F)C(=O)[O-]", "C=CC/C=C/[C@H](F)c1ccccc1", "C=C[C@](Cl)(Br)C"])
def test_split_keeps_native_double_bond_charge_and_stereochemistry(tmp_path, smiles):
    sub = molecule(smiles)
    cof = molecule("C[N+](C)(C)C")
    bridged, n_sub, n_cof = bridge_smiles.build_bridged_mol(sub, cof, 1, 0)
    # the bond takes a double bond of the substrate and a hydrogen of the cofactor
    assert n_sub + n_cof == bridged.GetNumAtoms() and n_sub in (sub.GetNumAtoms(), sub.GetNumAtoms() - 1)
    bridged = bridge_smiles.embed_bridged_mol(bridged, seed=19)
    positions = {a.GetIdx(): tuple(bridged.GetConformer().GetAtomPosition(a.GetIdx()))
                 for a in bridged.GetAtoms() if a.GetAtomicNum() != 1}
    both = bridge_smiles.release_bridge(sub, cof, bridged, positions)
    sp = bridge_smiles.write_molecule(both, 0, sub, tmp_path / "sub.pdb", resname="SUB", chain="X")
    cp = bridge_smiles.write_molecule(both, 1, cof, tmp_path / "cof.pdb", resname="COF", chain="X")
    for native, path in ((sub, sp), (cof, cp)):
        text = path.read_text()
        assert "CONECT" in text
        restored = Chem.MolFromPDBFile(str(path), removeHs=True, proximityBonding=False)
        assert restored is not None
        Chem.AssignStereochemistryFrom3D(restored)
        assert Chem.MolToSmiles(restored) == Chem.MolToSmiles(Chem.RemoveHs(native))
        from pairzyme.docking.merge import merge_receptor_and_top_pose
        from pairzyme.handoff import prepare_handoff
        complex_pdb = path.with_suffix(".complex.pdb")
        merge_receptor_and_top_pose(receptor(tmp_path / "receptor.pdb"), path, complex_pdb, "LIG")
        handoff = prepare_handoff(complex_pdb, Chem.MolToSmiles(Chem.RemoveHs(native)),
                                  tmp_path / (path.stem + "_handoff"))
        assert handoff["status"] == "candidate_for_review"


@pytest.mark.parametrize("damage", ["element", "missing", "duplicate", "graph", "branch"])
@pytest.mark.usefixtures("meeko_available")
def test_verified_pose_rejects_incompatible_identity(damage):
    native = molecule("CCOC", interspersed=True)
    input_block = meeko_prep.mol_to_pdbqt_string(native)
    output = pose(input_block, reverse=True)
    lines = output.splitlines()
    atom_idx = next(i for i, ln in enumerate(lines) if ln.startswith("ATOM"))
    if damage == "element":
        ln = lines[atom_idx]
        lines[atom_idx] = ln[:77] + ("N" if ln[77:].strip() != "N" else "C")
    elif damage == "missing":
        lines.pop(atom_idx)
    elif damage == "duplicate":
        lines.insert(atom_idx, lines[atom_idx])
    elif damage == "graph":
        lines = ["REMARK SMILES CCNC" if ln.startswith("REMARK SMILES ")
                 and not ln.startswith("REMARK SMILES IDX") else ln for ln in lines]
    else:
        lines.insert(-1, "BRANCH 1 999")
    with pytest.raises(ValueError):
        coupled._pdbqt_coordinates_by_source(native, input_block, "\n".join(lines))


@pytest.mark.usefixtures("meeko_available")
def test_verified_pose_uses_input_metadata_when_gnina_omits_remarks():
    native = molecule("CCO", interspersed=True)
    block = meeko_prep.mol_to_pdbqt_string(native)
    output = "\n".join(ln for ln in pose(block, reverse=True).splitlines()
                        if not ln.startswith("REMARK SMILES"))
    xyz = coupled._pdbqt_coordinates_by_source(native, block, output)
    for atom in native.GetAtoms():
        if atom.GetAtomicNum() != 1:
            assert xyz[atom.GetIdx()] == pytest.approx(tuple(native.GetConformer().GetAtomPosition(atom.GetIdx())), abs=0.001)


@pytest.mark.usefixtures("meeko_available")
def test_verified_pose_rejects_coordinates_with_inverted_defined_stereo():
    native = molecule("C[C@H](O)F")
    block = meeko_prep.mol_to_pdbqt_string(native)
    lines = pose(block).splitlines()
    lines = [ln[:30] + f"{-float(ln[30:38]):8.3f}" + ln[38:]
             if ln.startswith(("ATOM", "HETATM")) else ln for ln in lines]
    with pytest.raises(ValueError, match="stereochemistry"):
        coupled._pdbqt_coordinates_by_source(native, block, "\n".join(lines))


@pytest.mark.usefixtures("meeko_available")
def test_verified_pose_keeps_macrocycle_atoms_separate_from_meeko_glue():
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    native = molecule("C1CCCCCCCCCCC1")
    opened = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(native)[0])[0]
    ours = meeko_prep.mol_to_pdbqt_string(native)
    glue = [any(ln.startswith(("ATOM", "HETATM")) and ln[77:].strip().startswith("G") for ln in block.splitlines())
            for block in (opened, ours)]
    assert glue == [True, False]
    for block in (opened, ours):
        xyz = coupled._pdbqt_coordinates_by_source(native, block, pose(block, reverse=True))
        assert set(xyz) == {a.GetIdx() for a in native.GetAtoms() if a.GetAtomicNum() != 1}


def test_sdf_row_coordinates_accept_standard_pdb_halogen_capitalization(tmp_path):
    native = molecule("ClCBr", interspersed=True)
    output = tmp_path / "pose.pdb"
    coupled._rdkit_mol_to_pdb(native, output, resname="LIG")
    xyz = coupled._sdf_row_coordinates(native, output, output)
    assert set(xyz) == {a.GetIdx() for a in native.GetAtoms() if a.GetAtomicNum() != 1}


@pytest.mark.parametrize("failed_stage", ["seed", "score"])
def test_stale_raw_gnina_output_is_not_a_current_candidate(tmp_path, monkeypatch, failed_stage):
    mock_receptor(monkeypatch)
    spec = run_spec(tmp_path, interspersed=False)
    def dock(_receptor, ligand, output, **kwargs):
        Path(output).write_text(pose(Path(ligand).read_text()))
    assert coupled.run_coupled(spec, run_gnina_fn=dock).final_candidate is not None
    def incomplete(_receptor, ligand, output, **kwargs):
        if failed_stage == "score" and not kwargs.get("score_only"):
            Path(output).write_text(pose(Path(ligand).read_text()))
    if failed_stage == "seed":
        with pytest.raises(RuntimeError, match="no current seed output"):
            coupled.run_coupled(spec, run_gnina_fn=incomplete)
    else:
        assert coupled.run_coupled(spec, run_gnina_fn=incomplete).final_candidate is None
    assert not list(spec.out_dir.glob("final_candidate_*_complex.pdb"))


def test_static_merge_rejects_pdb_serial_overflow(tmp_path):
    rec = receptor(tmp_path / "rec.pdb")
    rec.write_text(rec.read_text().replace("ATOM     40", "ATOM  99998"))
    bpr = sdf(molecule("O=C=O"), tmp_path / "co2.sdf")
    with pytest.raises(ValueError, match="overflow"):
        coupled.merge_static_byproducts(rec, [bpr], tmp_path / "out.pdb")


def test_split_rejects_other_atoms():
    sub, cof = molecule("CCO"), molecule("C")
    bridged, n_sub, n_cof = bridge_smiles.build_bridged_mol(molecule("CCN"), cof, 0, 0)
    assert (n_sub, n_cof) == (9, 4)            # each molecule gives up one hydrogen
    positions = {a.GetIdx(): (0.0, 0.0, 0.0) for a in bridged.GetAtoms()}
    with pytest.raises(ValueError, match="does not have the atoms"):
        bridge_smiles.release_bridge(sub, cof, bridged, positions)


def test_tether_docks_joined_and_returns_two_native_molecules(tmp_path, monkeypatch):
    mock_receptor(monkeypatch)
    sub, cof = molecule("C=CC"), molecule("CCO")
    sub_path, cof_path = sdf(sub, tmp_path / "sub.sdf"), sdf(cof, tmp_path / "cof.sdf")
    def dock(_receptor, ligand, output, **kwargs):
        Path(output).write_text(pose(Path(ligand).read_text(), reverse=True))
    result = bridge_smiles.run_bridge_dock(bridge_smiles.BridgeSpec(
        substrate_sdf=sub_path, cofactor_sdf=cof_path,
        sub_bridge_idx=1, cof_bridge_idx=0,
        receptor_pdb=receptor(tmp_path / "receptor.pdb"),
        out_dir=tmp_path / "bridge", pocket_center=(0., 0., 0.), pocket_size=(20., 20., 20.),
    ), run_gnina_fn=dock)
    for native, output in ((sub, result.best.sub_pdb), (cof, result.best.cof_pdb)):
        actual = Chem.MolFromPDBFile(str(output), removeHs=True, proximityBonding=False)
        assert Chem.MolToSmiles(actual) == Chem.MolToSmiles(Chem.RemoveHs(native))
    # released from a bond length to a contact distance, and reported as measured in the files
    atoms = [next(ln for ln in Path(p).read_text().splitlines() if ln[12:16].strip() == n)
             for p, n in ((result.best.sub_pdb, "C2"), (result.best.cof_pdb, "C1"))]
    a, b = ([float(ln[i:i + 8]) for i in (30, 38, 46)] for ln in atoms)
    assert result.best.nac_distance == pytest.approx(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5, abs=0.003)
    assert 2.8 < result.best.nac_distance < 4.5


def test_tether_without_a_pose_is_an_error(tmp_path, monkeypatch):
    mock_receptor(monkeypatch)
    spec = bridge_smiles.BridgeSpec(
        substrate_sdf=sdf(molecule("C=CC"), tmp_path / "sub.sdf"), cofactor_sdf=sdf(molecule("CCO"), tmp_path / "cof.sdf"),
        sub_bridge_idx=1, cof_bridge_idx=0, receptor_pdb=receptor(tmp_path / "receptor.pdb"),
        out_dir=tmp_path / "bridge", pocket_center=(0., 0., 0.), pocket_size=(20., 20., 20.))
    with pytest.raises(RuntimeError, match="no isomer could be docked .*gnina returned no pose"):
        bridge_smiles.run_bridge_dock(spec, run_gnina_fn=lambda rec, lig, out, **kw: Path(out).write_text(""))



@pytest.mark.parametrize("multipass", [True, False])
def test_coupled_final_candidate_keeps_multipass_order(tmp_path, monkeypatch, multipass):
    """Multipass MODEL order (combined score) survives the final ranking.

    MODEL 1 is the NAC-aware first choice (affinity -5.0); MODEL 2 scores
    better by affinity alone (-9.0). With multipass the final candidate is
    MODEL 1; without multipass the default (clash, MCS, affinity) key picks
    MODEL 2, as before.
    """
    from pairzyme.docking import multipass_seed

    mock_receptor(monkeypatch)
    from dataclasses import replace

    spec = replace(run_spec(tmp_path, interspersed=False), top_seed=2)
    if multipass:
        (tmp_path / "map.json").write_text("{}")
        spec = replace(spec, map_json_path=tmp_path / "map.json",
                       multipass=MultipassSpec("SAM", "CE"))

    def two_models(ligand):
        text = Path(ligand).read_text()
        first = pose(text).replace("-7.0 0.0 0.0", "-5.0 0.0 0.0")
        second = pose(text, translate=0.5).replace("MODEL        1", "MODEL        2")
        return first + second.replace("-7.0 0.0 0.0", "-9.0 0.0 0.0")

    def fake_multipass(_rec_pdbqt, _rec_pdb, ligand, out, **kwargs):
        Path(out).write_text(two_models(ligand))
        return {}

    monkeypatch.setattr(multipass_seed, "run_multipass_seed_dock", fake_multipass)

    def dock(_receptor, ligand, output, **kwargs):
        if kwargs.get("score_only"):
            Path(output).write_text(pose(Path(ligand).read_text()))
        else:
            Path(output).write_text(two_models(ligand))

    result = coupled.run_coupled(spec, run_gnina_fn=dock)
    assert len(result.candidates) == 2
    expected = -5.0 if multipass else -9.0
    assert result.final_candidate.affinity_by_state["R"] == pytest.approx(expected)
    data = json.loads(result.summary_json.read_text())
    assert data["candidate_order"] == ("multipass_combined_score" if multipass else "default")


def test_multipass_order_key_moves_only_clashing_candidates_down():
    """Affinity and MCS RMSD do not reorder multipass candidates; clashes do."""
    def cand(aff, mcs, clash):
        return coupled.CoupledCandidate(
            seed_state="R", affinity_by_state={"R": aff, "P": aff},
            mcs_rmsd_pocket={"R": 0.0, "P": mcs}, mcs_rmsd_intrinsic={},
            clash_count={"R": 0, "P": clash}, status="consensus")
    cands = [cand(-5.0, 1.5, 0),   # multipass rank 1 (best combined score)
             cand(-9.0, 0.1, 0),   # better affinity and MCS, rank 2
             cand(-12.0, 0.0, 2)]  # clashes -> last
    order = [i for i, _ in sorted(enumerate(cands), key=coupled._multipass_order_key)]
    assert order == [0, 1, 2]
    cands.insert(0, cand(-15.0, 0.0, 1))
    order = [i for i, _ in sorted(enumerate(cands), key=coupled._multipass_order_key)]
    assert order == [1, 2, 0, 3]
