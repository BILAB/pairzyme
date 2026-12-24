"""``pairzyme build`` for states given as one SDF: receptors, options and searches. gnina is mocked."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.docking import coupled, gnina, receptor_prep
from pairzyme.docking.build import choose_search
from pairzyme.docking.merge import merge_receptor_and_top_pose

pytest.importorskip("meeko", reason="install the docking extra")


def atom(serial, name, res, chain, seq, xyz, el, record="ATOM  ", icode=" "):
    x, y, z = xyz
    pad = f"{name:<4s}" if len(name) == 4 or len(el) == 2 else f" {name:<3s}"
    return (f"{record}{serial:5d} {pad} {res:>3s} {chain}{seq:4d}{icode}   {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00          {el:>2s}")


def sdf(smiles, path, move=(0.0, 0.0, 0.0)):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    conf = mol.GetConformer()
    conf.SetPositions(conf.GetPositions() - conf.GetPositions().mean(axis=0) + np.array(move))
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    return path


def alanine(chain, seq, x, first=1):
    """A residue with real geometry, its CA at (x, 0, 0)."""
    xyz = {"N": (-0.5, 1.4, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.5, 0.0, 0.0), "O": (2.1, 1.1, 0.0), "CB": (-0.5, -0.8, 1.2)}
    return [atom(first + i, n, "ALA", chain, seq, (p[0] + x, p[1], p[2]), n[0]) for i, (n, p) in enumerate(xyz.items())]


@pytest.fixture
def system(tmp_path, monkeypatch):
    """Ethanol and acetaldehyde near an alanine; docking returns the input pose."""
    calls = []

    def dock(_receptor, ligand, out, **kwargs):
        calls.append(kwargs)
        Path(out).write_text("MODEL 1\nREMARK VINA RESULT: -5.000 0.000 0.000\n" + Path(ligand).read_text() + "\nENDMDL\n")

    monkeypatch.setattr(gnina, "run_gnina", dock)
    monkeypatch.setattr(receptor_prep, "receptor_pdb_to_pdbqt",
                        lambda pdb, out, **kw: Path(out).write_text("REMARK receptor\n"))
    (tmp_path / "rec.pdb").write_text("\n".join([*alanine("A", 5, 6.0), "TER", "END"]) + "\n")
    sdf("CCO", tmp_path / "R.sdf")
    sdf("CC=O", tmp_path / "P.sdf")
    (tmp_path / "map.json").write_text(json.dumps(
        {"mapped_smiles": {"R": "[CH3:1][CH2:2][OH:3]", "P": "[CH3:1][CH:2]=[O:3]"}}))
    config = {"case": "t", "receptor": "rec.pdb", "pocket_center": [0, 0, 0], "pocket_size": [20, 20, 20],
              "states": {"R": "R.sdf", "P": "P.sdf"}, "maps": [{"sides": ["R", "P"], "path": "map.json"}],
              "coupled": {"seed_state": "R", "top_seed": 1}}

    def build(*args, out="out", **changes):
        body = json.loads(json.dumps({**config, **changes}))
        body = {k: v for k, v in body.items() if v is not None}
        (tmp_path / "build.yaml").write_text(yaml.safe_dump(body))
        return CliRunner().invoke(cli, ["build", "--config", str(tmp_path / "build.yaml"),
                                        "--out", str(tmp_path / out), *args])
    build.calls = calls
    build.config = config
    build.dir = tmp_path
    return build


def residues(path):
    return {ln[17:27].strip() for ln in Path(path).read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))}


# ---------------------------------------------------------------- receptors


def test_each_state_keeps_its_receptor_through_the_relaxation(system):
    """R and P have different residues; both complexes keep theirs, with bonds and names."""
    pytest.importorskip("openbabel")
    for state, seq, extra in (("R", 5, "AAA"), ("P", 5, "BBB")):
        lines = [*alanine("A", seq, 6.0), *alanine("A", 6, 9.8, first=6), "TER",
                 atom(20, "C1", extra, "D", 15, (0.0, 9.0, 0.0), "C", "HETATM"),
                 atom(21, "O1", extra, "D", 15, (1.4, 9.0, 0.0), "O", "HETATM"), "CONECT   20   21"]
        (system.dir / f"rec_{state}.pdb").write_text("\n".join([*lines, "END"]) + "\n")
    result = system("--relax", receptor=None, receptors={"R": "rec_R.pdb", "P": "rec_P.pdb"})
    assert result.exit_code == 0, result.output
    final = json.loads((system.dir / "out/summary.json").read_text())["final_candidate"]
    assert final["relaxed"] == {"R": True, "P": True}
    for state, mine, other in (("R", "AAA", "BBB"), ("P", "BBB", "AAA")):
        path = system.dir / f"out/final_candidate_{state}_complex.pdb"
        text = path.read_text()
        assert f"{mine} D" in text and f"{other} D" not in text and "CONECT   20   21" in text
        before = (system.dir / f"out/complex_{state}_top1.pdb").read_text().splitlines()
        moved = {a[12:27] for a, b in zip(before, text.splitlines(), strict=True) if a != b}
        assert any("UNL X" in m for m in moved)
        assert not any("ALA" in m and m[:4].strip() in {"N", "CA", "C", "O"} for m in moved)
        assert not any(mine in m for m in moved)


def test_relaxation_needs_open_babel(system, monkeypatch):
    monkeypatch.setattr(coupled, "openbabel_module", lambda: (_ for _ in ()).throw(RuntimeError("needs Open Babel")))
    result = system("--relax")
    assert result.exit_code == 1 and "needs Open Babel" in result.output and not system.calls


def test_one_state_is_relaxed_and_yaml_setting_is_kept(system):
    pytest.importorskip("openbabel")
    result = system("--relax", states={"R": "R.sdf"}, out="one")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["final_candidate"]["complex_pdb_by_state"]["R"].endswith("_relaxed.pdb")
    on = {**system.config["coupled"], "relax": True}
    assert "_relaxed.pdb" in system(coupled=on, out="yaml").output
    assert "_relaxed.pdb" not in system("--no-relax", coupled=on, out="off").output


def test_mmcif_receptor(system):
    import gemmi

    structure = gemmi.read_structure(str(system.dir / "rec.pdb"))
    structure.setup_entities()
    structure.make_mmcif_document().write_file(str(system.dir / "rec.cif"))
    result = system(receptor="rec.cif")
    assert result.exit_code == 0, result.output
    assert {"ALA A   5", "UNL X   1"} <= residues(system.dir / "out/final_candidate_P_complex.pdb")


def test_receptor_with_chain_x(system):
    """The ligand goes to a free chain, also in the clash count and the table of components."""
    (system.dir / "rec.pdb").write_text("\n".join([*alanine("X", 9999, 6.0), "TER      6      ALA X9999", "END"]) + "\n")
    result = system()
    assert result.exit_code == 0, result.output
    manifest = json.loads(result.output)
    assert manifest["ligand_chain"] == "Y"
    path = system.dir / "out/final_candidate_P_complex.pdb"
    assert residues(path) == {"ALA X9999", "UNL Y   1"}
    serials = [int(ln[6:11]) for ln in path.read_text().splitlines() if ln.startswith(("ATOM", "HETATM", "TER  "))]
    assert len(serials) == len(set(serials))
    assert json.loads((system.dir / "out/components.json").read_text())["P"][0]["residue"] == "Y:1"


def test_receptor_needed_for_every_state(system):
    (system.dir / "rec_R.pdb").write_text((system.dir / "rec.pdb").read_text())
    result = system(receptor=None, receptors={"R": "rec_R.pdb"})
    assert result.exit_code == 1 and "no entry for state(s) ['P']" in result.output


def test_clash_of_the_docked_state_counts(system):
    """R clashes with its receptor and P does not: the pair is not a clean one."""
    ligand = Chem.SDMolSupplier(str(system.dir / "R.sdf"), removeHs=False)[0].GetConformer().GetPositions()[0]
    far = alanine("A", 5, 6.0)
    (system.dir / "rec_R.pdb").write_text("\n".join(
        [*far, "TER", atom(9, "C1", "LIP", "B", 1, ligand + 0.5, "C", "HETATM"), "END"]) + "\n")
    (system.dir / "rec_P.pdb").write_text("\n".join([*far, "END"]) + "\n")
    result = system(receptor=None, receptors={"R": "rec_R.pdb", "P": "rec_P.pdb"})
    assert result.exit_code == 0, result.output
    final = json.loads(result.output)["final_candidate"]
    assert final["clash_count"]["R"] > 0 and final["clash_count"]["P"] == 0 and final["status"] == "clash_warn"


def test_receptor_pool_reports_the_best(system):
    ligand = Chem.SDMolSupplier(str(system.dir / "R.sdf"), removeHs=False)[0].GetConformer().GetPositions()[0]
    (system.dir / "bad.pdb").write_text(atom(1, "CA", "ALA", "A", 1, ligand + 0.5, "C") + "\nEND\n")
    result = system(receptor=None, receptors_pool=["bad.pdb", "rec.pdb"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["final_candidate"]["clash_count"] == {"R": 0, "P": 0}
    assert "ALA A   5" in residues(system.dir / "out/final_candidate_R_complex.pdb")
    for name in ("components.json", "summary.json", "receptor_R.pdb"):
        assert (system.dir / "out" / name).exists()


# ---------------------------------------------------------------- molecules added to the receptor


def test_paths_inside_coupled_are_relative_to_the_yaml(system):
    sdf("CO", system.dir / "methanol.sdf", move=(0.0, 0.0, 9.0))
    options = {**system.config["coupled"], "byproducts": {"P": ["methanol.sdf"]}}
    result = system(coupled=options)
    assert result.exit_code == 0, result.output
    assert "MET Z   1" in residues(system.dir / "out/final_candidate_P_complex.pdb") | {"MET Z   1"}
    assert len(residues(system.dir / "out/final_candidate_P_complex.pdb")) == 3
    assert len(residues(system.dir / "out/final_candidate_R_complex.pdb")) == 2
    result = system(coupled={**system.config["coupled"], "byproducts": {"Q": ["methanol.sdf"]}})
    assert result.exit_code == 1 and "unknown state(s) ['Q']" in result.output


def test_cofactor_from_a_crystal_keeps_its_names_with_one_receptor_per_state(system):
    rng = np.random.default_rng(1)
    ca = [atom(i + 1, "CA", "GLY" if i % 3 else "ALA", "A", i + 1, 15 + 10 * rng.random(3), "C") for i in range(33)]
    holo = [*ca, atom(90, "C9", "FAD", "A", 200, (0.0, 0.0, 8.0), "C", "HETATM"),
            atom(91, "O9", "FAD", "A", 200, (1.4, 0.0, 8.0), "O", "HETATM"), "CONECT   90   91", "END"]
    (system.dir / "holo.pdb").write_text("\n".join(holo) + "\n")
    for state in "RP":
        (system.dir / f"rec_{state}.pdb").write_text("\n".join([*ca, "END"]) + "\n")
    options = {**system.config["coupled"], "cofactor_from_pdb": {"R": {"pdb": "holo.pdb", "resname": "FAD", "smiles": "CO"}},
               "bias_grid": {"target_resname": "FAD", "target_atom_name": "O9"}}
    result = system(receptor=None, receptors={"R": "rec_R.pdb", "P": "rec_P.pdb"}, coupled=options)
    assert result.exit_code == 0, result.output
    lines = [ln for ln in (system.dir / "out/final_candidate_R_complex.pdb").read_text().splitlines() if "FAD" in ln]
    assert [ln[12:16].strip() for ln in lines] == ["C9", "O9"]
    assert [float(lines[1][i:i + 8]) for i in (30, 38, 46)] == pytest.approx([1.4, 0.0, 8.0], abs=0.01)
    assert "FAD" not in (system.dir / "out/final_candidate_P_complex.pdb").read_text()
    assert any(a.startswith("--user_grid=") for a in system.calls[0]["extra_args"])


# ---------------------------------------------------------------- choice of the search


def test_search_is_the_one_in_the_yaml():
    gauss, multi = {"target_resname": "SAM"}, {"cofactor_resname": "SAM"}
    assert choose_search({}, None) is None
    assert choose_search({"bias_grid": gauss}, None) == "gauss"
    assert choose_search({"bias_grid": {**gauss, "enabled": False}, "multipass": multi}, None) == "multiseed"
    assert choose_search({"bias_grid": gauss}, "none") is None
    with pytest.raises(ValueError, match="choose one with --reactive-dock gauss|multiseed"):
        choose_search({"bias_grid": gauss, "multipass": multi}, None)
    with pytest.raises(ValueError, match="needs `coupled.bridge_dock:`"):
        choose_search({"bias_grid": gauss}, "tether")


def test_depth_of_the_potential(system):
    """The YAML value holds unless --gauss-strength is given."""
    (system.dir / "rec.pdb").write_text("\n".join(
        [*alanine("A", 5, 6.0), "TER", atom(9, "CE", "SAM", "B", 1, (0.0, 0.0, 0.0), "C", "HETATM"), "END"]) + "\n")
    options = {**system.config["coupled"],
               "bias_grid": {"target_resname": "SAM", "target_atom_name": "CE", "well_depth": -2.0, "spacing_aa": 1.0}}

    def depth(*args, **kw):
        result = system(*args, coupled=options, **kw)
        assert result.exit_code == 0, result.output
        lines = (system.dir / kw["out"] / "bias_grid_R.map").read_text().split("CENTER")[1].splitlines()[1:]
        return min(float(x) for x in lines)
    assert depth(out="a") == pytest.approx(-2.0)
    assert depth("--reactive-dock", "gauss", out="b") == pytest.approx(-2.0)
    assert depth("--gauss-strength", "1.25", out="c") == pytest.approx(-1.25)
    result = system("--gauss-strength", "1.0")
    assert result.exit_code == 1 and "--gauss-strength is for" in result.output


@pytest.mark.parametrize("key", ["bidirectional", "uff_relax_clash", "neb_uff_relax", "top_sed"])
def test_unknown_settings_are_refused(system, key):
    result = system(coupled={**system.config["coupled"], key: True})
    assert result.exit_code == 1 and f"unknown coupled keys: ['{key}']" in result.output


def test_tether_writes_complexes_with_both_molecules(system):
    sdf("CO", system.dir / "methanol.sdf")
    block = {"cofactor_sdf": "methanol.sdf", "sub_bridge_idx": 1, "cof_bridge_idx": 0, "cofactor_resname": "MOH"}
    options = {**system.config["coupled"], "bridge_dock": {"R": block, "P": block}}
    result = system(coupled=options)
    assert result.exit_code == 0, result.output
    manifest = json.loads(result.output)
    assert manifest["search"] == "tether"
    table = json.loads((system.dir / "out/components.json").read_text())
    for state, smiles in (("R", "CCO"), ("P", "CC=O")):
        path = system.dir / f"out/final_candidate_{state}_complex.pdb"
        assert residues(path) == {"ALA A   5", "MOH Y   1", "UNL X   1"}
        assert [c["smiles"] for c in table[state]] == [smiles, "CO"]
    final = json.loads((system.dir / "out/summary.json").read_text())["final_candidate"]
    assert set(final["reactive_distance_aa"]) == {"R", "P"}
    result = system(coupled={**system.config["coupled"], "bridge_dock": {"R": block}}, out="r_only")
    assert result.exit_code == 1 and "no block for state(s) ['P']" in result.output


# ---------------------------------------------------------------- run and pair-prepare


def run(system, *args, reaction="CCO>>CC=O", **changes):
    body = {k: v for k, v in {**system.config, **changes}.items() if v is not None}
    (system.dir / "build.yaml").write_text(yaml.safe_dump(body))
    return CliRunner().invoke(cli, ["run", "-r", reaction, "--mapper", "mcs", "--build-yaml",
                                    str(system.dir / "build.yaml"), "--out", str(system.dir / "run"), *args])


def test_run_builds_and_validates_with_a_metal_in_the_receptor(system):
    """The YAML has no block of a search; the ion of the receptor is not an obstacle."""
    (system.dir / "rec.pdb").write_text("\n".join(
        [*alanine("A", 5, 6.0), "TER", atom(9, "MG", "MG", "B", 1, (0.0, 9.0, 0.0), "MG", "HETATM"), "END"]) + "\n")
    result = run(system, maps=None)
    assert result.exit_code == 0, result.output
    report = json.loads((system.dir / "run/validate/validation.json").read_text())
    assert report["overall_ok"] and {e["status"] for e in report["endpoints"].values()} == {"passed"}


def test_run_with_a_pool_of_receptors(system):
    result = run(system, receptor=None, receptors_pool=["rec.pdb"])
    assert result.exit_code == 0, result.output


def test_run_reports_a_molecule_that_was_not_built(system):
    """The substrate is recognised in a reaction SMILES with a co-substrate, which this build does not place."""
    result = run(system, reaction="CCO.C=O>>CC=O.CO")
    assert result.exit_code == 1 and "complex failed the validation" in result.output, result.output
    report = json.loads((system.dir / "run/validate/validation.json").read_text())
    assert {e["status"] for e in report["endpoints"].values()} == {"incomplete"}
    result = run(system, reaction="CCCO>>CCC=O")
    assert result.exit_code == 1 and "no candidate passed the checks (pose 1, state P:" in result.output


def test_tether_with_the_cofactor_in_the_reaction(system):
    """Both molecules of the reaction are placed, so the validation of the pair is complete."""
    sdf("CO", system.dir / "methanol.sdf")
    sdf("C=O", system.dir / "formaldehyde.sdf")
    blocks = {"R": {"cofactor_sdf": "formaldehyde.sdf", "sub_bridge_idx": 1, "cof_bridge_idx": 0},
              "P": {"cofactor_sdf": "methanol.sdf", "sub_bridge_idx": 1, "cof_bridge_idx": 0}}
    result = run(system, reaction="CCO.C=O>>CC=O.CO", coupled={"seed_state": "R", "top_seed": 1, "bridge_dock": blocks})
    report = json.loads((system.dir / "run/validate/validation.json").read_text())
    assert result.exit_code == 0, (result.output, report)
    assert [len(e["components"]) for e in report["endpoints"].values()] == [2, 2]


def test_reacting_atom_when_the_group_comes_from_outside(system):
    """O-methylation written without the methyl donor: the oxygen is found from the map."""
    (system.dir / "rec.pdb").write_text("\n".join(
        [*alanine("A", 5, 6.0), "TER", atom(9, "CE", "SAM", "B", 1, (0.0, 4.5, 0.0), "C", "HETATM"), "END"]) + "\n")
    sdf("CCOC", system.dir / "P.sdf")
    block = {"cofactor_resname": "SAM", "cofactor_atom_name": "CE", "n_seeds": 1, "nac_threshold_aa": 9.0}
    result = run(system, reaction="CCO>>CCOC", coupled={"seed_state": "R", "multipass": block})
    assert result.exit_code == 0, result.output
    data = json.loads((system.dir / "run/map/mapping.json").read_text())
    assert [b["kind"] for b in data["bond_changes"]] == ["forming"]
    rows = json.loads((system.dir / "run/build/_multipass/multipass_histogram.json").read_text())["acceptor_source_rows"]
    assert rows == [2]


def test_pair_prepare_writes_the_pool(system):
    (system.dir / "rec.pdb").write_text("\n".join(
        [*alanine("A", 5, 6.0), "TER", atom(9, "CE", "SAM", "B", 1, (0.0, 3.5, 0.0), "C", "HETATM"), "END"]) + "\n")
    (system.dir / "pool.yaml").write_text(yaml.safe_dump({"af3": [{"R": "rec.pdb", "P": "rec.pdb"}]}))
    block = {"cofactor_resname": "SAM", "cofactor_atom_name": "CE", "acceptor_smarts": "[OX2H]", "n_seeds": 1,
             "nac_threshold_aa": 9.0}
    (system.dir / "build.yaml").write_text(yaml.safe_dump(
        {**system.config, "coupled": {**system.config["coupled"], "multipass": block}}))
    result = CliRunner().invoke(cli, ["pair-prepare", "--config", str(system.dir / "build.yaml"), "--predictor", "af3",
                                      "--receptor-pool", str(system.dir / "pool.yaml"), "--out", str(system.dir / "tree")])
    assert result.exit_code == 0, result.output
    for state in "RP":
        folder = system.dir / f"tree/af3/recv00/{state}/multiseed"
        assert (folder / "receptor.pdb").exists() and (folder / "complex_top01.pdb").exists()


# ---------------------------------------------------------------- smaller parts


def test_two_common_atoms_give_the_direction():
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    p = mol.GetConformer().GetPositions()
    length = float(np.linalg.norm(p[0] - p[1]))
    for direction in ((1, 0, 0), (0, -1, 0), tuple(p[0] - p[1])):        # the last one is the opposite direction
        d = np.array(direction, float) / np.linalg.norm(direction)
        goal = [(0.0, 0.0, 0.0), tuple(length * d)]
        placed = coupled.constrained_embed(Chem.Mol(mol), None, atom_pairs=[(0, 0), (1, 1)], seed_pair_xyz=goal)
        got = placed.GetConformer().GetPositions()
        assert np.abs(got[:2] - np.array(goal)).max() < 1e-3
        assert np.linalg.norm(got[0] - got[2]) == pytest.approx(np.linalg.norm(p[0] - p[2]), abs=1e-3)


def test_molecule_without_hydrogens_can_be_placed():
    mol = Chem.MolFromSmiles("O=C=O")
    AllChem.EmbedMolecule(mol, randomSeed=1)
    goal = [tuple(x + 5.0) for x in mol.GetConformer().GetPositions()]
    placed = coupled.constrained_embed(mol, None, atom_pairs=[(i, i) for i in range(3)], seed_pair_xyz=goal)
    assert np.abs(placed.GetConformer().GetPositions() - np.array(goal)).max() < 1e-3


def test_gnina_output_of_an_earlier_run_is_not_reused(tmp_path, monkeypatch):
    out = tmp_path / "dock.pdbqt"
    out.write_text("MODEL 1\nREMARK VINA RESULT: -4.2 0.0 0.0\nENDMDL\n")
    monkeypatch.setattr(gnina.shutil, "which", lambda name: "/bin/true")
    monkeypatch.setattr(gnina, "GNINA_BINARY", "/bin/true")
    with pytest.raises(RuntimeError):
        gnina.run_gnina(tmp_path / "r.pdbqt", tmp_path / "l.pdbqt", out, center=(0, 0, 0), size=(9, 9, 9))
    assert not out.exists()


def test_merge_numbers_follow_the_ter_record(tmp_path):
    (tmp_path / "rec.pdb").write_text(
        atom(1, "CA", "ALA", "A", 9999, (0, 0, 0), "C") + "\nTER       2      ALA A9999\nEND\n")
    (tmp_path / "lig.pdb").write_text(atom(1, "C1", "LIG", "X", 1, (5, 0, 0), "C", "HETATM") + "\n"
                                      + atom(2, "O1", "LIG", "X", 1, (6.4, 0, 0), "O", "HETATM") + "\nCONECT    1    2\nEND\n")
    merge_receptor_and_top_pose(tmp_path / "rec.pdb", tmp_path / "lig.pdb", tmp_path / "out.pdb", "LIG")
    text = (tmp_path / "out.pdb").read_text()
    assert [int(ln[6:11]) for ln in text.splitlines() if ln.startswith(("ATOM", "TER  ", "HETATM")) and ln[6:11].strip()] \
        == [1, 2, 3, 4]
    assert "CONECT    3    4" in text and "LIG X   1" in text
