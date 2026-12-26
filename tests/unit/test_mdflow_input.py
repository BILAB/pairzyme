"""Offline tests for `pairzyme mdflow-input` / `mdflow-restraints`."""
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
from pairzyme.mdflow_input import (
    Atom,
    _fix_prepi_charge,
    build_mdflow_input,
    pdb_line,
    read_pdb,
    resolve_restraints,
)


def _protein(n_res: int = 6, offset: np.ndarray | None = None) -> list[Atom]:
    """A crude straight backbone (N, CA, C, O) along x; enough for a local fit."""
    atoms = []
    for i in range(n_res):
        base = np.array([3.8 * i, 0.0, 0.0])
        for name, d, el in (("N", (0, 0, 0), "N"), ("CA", (1.2, 0.9, 0.0), "C"),
                            ("C", (2.4, 0.2, 0.3), "C"), ("O", (2.6, -1.0, 0.8), "O")):
            atoms.append(Atom("ATOM", name, "GLY", "A", 10 + i, "", "", base + np.array(d, float), el))
    if offset is not None:
        for a in atoms:
            a.xyz = a.xyz + offset
    return atoms


def _ligand_atoms(smiles: str, resname: str, chain: str, resseq: int, shift=(8.0, 9.0, 0.0),
                  seed: int = 7) -> list[Atom]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    conf = mol.GetConformer()
    counts: dict[str, int] = {}
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue  # docked poses often lack H; the tool rebuilds them
        el = atom.GetSymbol()
        counts[el] = counts.get(el, 0) + 1
        p = conf.GetAtomPosition(atom.GetIdx())
        out.append(Atom("HETATM", f"{el}{counts[el]}", resname, chain, resseq, "", "",
                        np.array([p.x, p.y, p.z]) + np.array(shift), el))
    return out


def _write(path: Path, atoms: list[Atom]) -> Path:
    path.write_text("".join(pdb_line(i + 1, a) for i, a in enumerate(atoms)) + "END\n")
    return path


def _spec(tmp_path: Path, complex_atoms, components, **extra) -> Path:
    _write(tmp_path / "complex.pdb", complex_atoms)
    spec = {"complex": "complex.pdb", "protein": {"chains": ["A"]}, "components": components, **extra}
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_charge_state_and_hydrogens(tmp_path):
    lig = _ligand_atoms("CC(=O)O", "ACT", "X", 1)  # docked as neutral acid
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CC(=O)[O-]", "charge": -1}])
    m = build_mdflow_input(spec, tmp_path / "out")
    comp = m["components"][0]
    assert m["status"] == "ready_for_mdflow_prepare"
    assert comp["net_charge"] == -1 and comp["n_h_added"] == 3
    written = read_pdb(tmp_path / "out" / "complex_md.pdb")
    names = [a.name for a in written if a.resname == "ACT"]
    assert len(names) == len(set(names)) == 7
    assert sum(a.record == "ATOM" for a in written) == 24
    cfg = yaml.safe_load((tmp_path / "out" / "system.yaml").read_text())
    assert cfg["input"]["pdb"] == "complex_md.pdb" and "md" not in cfg


def test_spec_charge_must_match_smiles(tmp_path):
    lig = _ligand_atoms("CC(=O)O", "ACT", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CC(=O)O", "charge": -1}])
    with pytest.raises(ValueError, match="spec charge"):
        build_mdflow_input(spec, tmp_path / "out")


def test_double_bond_mismatch_is_reported(tmp_path):
    lig = _ligand_atoms("C/C=C/CO", "BUT", "X", 1)  # E in the structure
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C/C=C\\CO"}])
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["status"] == "stereo_mismatch"
    (bond,) = m["components"][0]["stereo"]
    assert (bond["smiles"], bond["structure"], bond["ok"]) == ("Z", "E", False)


def test_chirality_checked(tmp_path):
    lig = _ligand_atoms("C[C@H](N)C(=O)O", "ALA", "X", 1)
    ok = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C[C@H]([NH3+])C(=O)[O-]"}])
    assert build_mdflow_input(ok, tmp_path / "ok")["status"] == "ready_for_mdflow_prepare"
    bad = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C[C@@H]([NH3+])C(=O)[O-]"}])
    assert build_mdflow_input(bad, tmp_path / "bad")["status"] == "stereo_mismatch"


def test_graph_mismatch_fails(tmp_path):
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCCO"}])
    with pytest.raises(ValueError, match="heavy atoms"):
        build_mdflow_input(spec, tmp_path / "out")


def test_refuses_populated_output(tmp_path):
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}])
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="populated"):
        build_mdflow_input(spec, tmp_path / "out")


def _rotation(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def _source_with_ion(tmp_path: Path, ion_xyz: np.ndarray) -> Path:
    """The same backbone, renumbered (+16), without chain IDs, rotated and moved, plus an MG."""
    R, t = _rotation(40), np.array([5.0, -3.0, 2.0])
    src = []
    for a in _protein():
        src.append(Atom("ATOM", a.name, a.resname, "", a.resseq + 16, "", "", R @ a.xyz + t, a.element))
    src.append(Atom("HETATM", "MG", "MG", "", 500, "", "", R @ ion_xyz + t, "Mg"))
    return _write(tmp_path / "model.pdb", src)


def test_placed_atom_follows_local_fit(tmp_path):
    ion = np.array([9.0, 4.0, 1.0])
    _source_with_ion(tmp_path, ion)
    lig = _ligand_atoms("CCO", "ETH", "X", 1, shift=(30.0, 30.0, 0.0))
    placed = {"source": "model.pdb", "citation": "test model", "resseq_offset": 16, "fit_radius": 30.0,
              "atoms": [{"select": {"resname": "MG"}, "chain": "M"}]}
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["placement"]["fit_rmsd_A"] < 1e-3
    mg = [a for a in read_pdb(tmp_path / "out" / "complex_md.pdb") if a.resname == "MG"][0]
    assert np.linalg.norm(mg.xyz - ion) < 0.01


def test_placed_atom_adjusted_to_donor(tmp_path):
    ion = np.array([9.0, 4.0, 1.0])
    _source_with_ion(tmp_path, ion)
    placed = {"source": "model.pdb", "citation": "test model", "resseq_offset": 16, "fit_radius": 30.0,
              "atoms": [{"select": {"resname": "MG"}, "chain": "M",
                         "adjust": {"donors": ["A:12@O"], "target": 2.1, "min_other": 1.5}}]}
    lig = _ligand_atoms("CCO", "ETH", "X", 1, shift=(30.0, 30.0, 0.0))
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    m = build_mdflow_input(spec, tmp_path / "out")
    (rep,) = m["placement"]["atoms"]
    d = {x["atom"]: x["distance_A"] for x in rep["nearest_heavy_atoms"]}
    assert abs(d["A:12@O"] - 2.1) < 0.05


def test_unlisted_donor_of_a_placed_metal_is_reported(tmp_path):
    ion = np.array([8.4 + 2.6, 2.0, 0.8])                   # 2.1-3 A from the backbone oxygens around residue 12
    prot = _protein()
    near = [f"A:{a.resseq}@{a.name}" for a in prot if a.element in "NO" and np.linalg.norm(a.xyz - ion) <= 2.6]
    assert near
    _source_with_ion(tmp_path, ion)
    placed = {"source": "model.pdb", "citation": "test model", "resseq_offset": 16, "fit_radius": 30.0,
              "atoms": [{"select": {"resname": "MG"}, "chain": "M", "adjust": {"donors": ["A:10@O"]}}]}
    lig = _ligand_atoms("CCO", "ETH", "X", 1, shift=(30.0, 30.0, 0.0))
    spec = _spec(tmp_path, prot + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    with pytest.raises(ValueError, match="also coordinates the metal"):
        build_mdflow_input(spec, tmp_path / "out")


def test_placement_needs_citation(tmp_path):
    _source_with_ion(tmp_path, np.array([9.0, 4.0, 1.0]))
    placed = {"source": "model.pdb", "resseq_offset": 16, "atoms": [{"select": {"resname": "MG"}}]}
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    with pytest.raises(ValueError, match="citation"):
        build_mdflow_input(spec, tmp_path / "out")


@pytest.mark.parametrize("held", [None, True, False])
def test_restrained_stages(tmp_path, held):
    """The stages that hold and release the restraints run unless the spec leaves them out."""
    extra = {} if held is None else {"restrained_production": held}
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "ETH", "X", 1),
                 [{"from": {"chain": "X"}, "smiles": "CCO"}],
                 restraints=[{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}], **extra)
    build_mdflow_input(spec, tmp_path / "out")
    md = yaml.safe_load((tmp_path / "out" / "system.yaml").read_text()).get("md", {})
    off = {"rest_pr": {"enabled": False}, "pre_pr": {"enabled": False}}
    assert md == (off if held is False else {})


def test_restraints_resolved_after_prepare(tmp_path):
    """mdflow moves the system, puts ions before waters and may print hybrid-36 residue numbers."""
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    wat = Atom("HETATM", "O", "WAT", "W", 1, "", "", np.array([8.0, 6.0, 3.0]), "O")
    placed = {"source": "water.pdb", "citation": "test", "fit_radius": 50.0,
              "atoms": [{"select": {"resname": "WAT"}, "chain": "W"}]}
    # the water comes from a model in the same frame as the complex
    _write(tmp_path / "water.pdb", _protein() + [wat])
    restraints = [{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0},
                  {"atoms": ["X:1@O1", "W:1@O"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}]
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}],
                 placed=placed, restraints=restraints)
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["restraints"] == 2
    out = tmp_path / "out"
    cfg = yaml.safe_load((out / "system.yaml").read_text())
    assert "md" not in cfg  # mdflow's restrained stages stay on
    # fake prepared PDB: shifted, solute, 2 ions, 9998 waters with the target water last (hybrid-36)
    shift = np.array([-11.0, 4.0, 7.5])
    written = read_pdb(out / "complex_md.pdb")
    solute = [a for a in written if a.resname != "WAT"]
    target = [a for a in written if a.resname == "WAT"][0]
    lines, serial = [], 0
    for a in solute:
        serial += 1
        lines.append(pdb_line(serial, Atom(a.record, a.name, a.resname, "", a.resseq, "", "", a.xyz + shift,
                                           a.element)))
    for k in range(2):
        serial += 1
        lines.append(pdb_line(serial, Atom("HETATM", "Na+", "Na+", "", 900 + k, "", "",
                                           np.array([50.0 + k, 0, 0]), "Na")))
    for k in range(9998):
        serial += 1
        lines.append(pdb_line(serial, Atom("HETATM", "O", "WAT", "", (1000 + k) % 10000, "", "",
                                           np.array([-50.0, k * 0.01, 60.0]), "O")))
    last = pdb_line(serial + 1, Atom("HETATM", "O", "WAT", "", 0, "", "", target.xyz + shift, "O"))
    lines.append(last[:22] + "A000" + last[26:])
    (tmp_path / "prepared.pdb").write_text("".join(lines) + "END\n")
    res = resolve_restraints(out, tmp_path / "prepared.pdb")
    n_solute_res = 6 + 1
    water_res = n_solute_res + 2 + 9998 + 1
    assert res["restraints"][0]["to"] == ["3@O", f"{n_solute_res}@O1"]
    assert res["restraints"][1]["to"] == [f"{n_solute_res}@O1", f"{water_res}@O"]
    cfg = yaml.safe_load((out / "system.yaml").read_text())
    assert cfg["restraints"]["distance"][1]["atoms"] == [f"{n_solute_res}@O1", f"{water_res}@O"]
    assert cfg["restraints"]["distance"][0]["k"] == 10.0


def test_prepi_rounding_moved_to_largest_charge(tmp_path):
    prep = tmp_path / "LIG.prep"
    prep.write_text(
        "    0    0    2\n\nThis is a remark line\nmolecule.res\nLIG   INT  0\nCORRECT     OMIT DU   BEG\n"
        "  0.0000\n"
        "   1  DUMM  DU    M    0  -1  -2     0.000      .0        .0      .00000\n"
        "   4  C1    c3    M    3   2   1     1.540   111.208   180.000 -0.100000\n"
        "   5  O1    o     E    4   3   2     1.430   109.500   180.000 -0.899000\n\n\nDONE\nSTOP\n")
    residual = _fix_prepi_charge(prep, -1)
    assert abs(residual + 0.001) < 1e-9
    assert "-0.900000" in prep.read_text()


def test_cli_exit_codes(tmp_path):
    lig = _ligand_atoms("C/C=C/CO", "BUT", "X", 1)
    good = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C/C=C/CO"}])
    r = CliRunner().invoke(cli, ["mdflow-input", "--spec", str(good), "--out", str(tmp_path / "a")])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["status"] == "ready_for_mdflow_prepare"
    bad = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C/C=C\\CO"}])
    r = CliRunner().invoke(cli, ["mdflow-input", "--spec", str(bad), "--out", str(tmp_path / "b")])
    assert r.exit_code == 1


def test_protonation_state_renames_residue(tmp_path):
    prot = _protein()
    for a in prot:
        if a.resseq == 12:
            a.resname = "LYS"
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, prot + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}])
    data = yaml.safe_load(spec.read_text())
    data["protein"]["protonation"] = {"A:12": "LYN"}
    spec.write_text(yaml.safe_dump(data))
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["protonation"] == [{"residue": "A:12", "from": "LYS", "to": "LYN"}]
    written = read_pdb(tmp_path / "out" / "complex_md.pdb")
    assert {a.resname for a in written if a.resseq == 12 and a.chain == "A"} == {"LYN"}
    data["protein"]["protonation"] = {"A:12": "ASH"}  # not a state of LYS
    spec.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="allowed states"):
        build_mdflow_input(spec, tmp_path / "bad")


def test_restraint_atom_by_smarts(tmp_path):
    """Ligand atom names come from docking; a SMARTS picks the atom instead."""
    lig = _ligand_atoms("OCCN", "ETA", "X", 1)
    restraints = [{"atoms": ["A:12@O", "X:1@smarts:[OX2H1]CCN"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}]
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "OCCN"}],
                 restraints=restraints)
    build_mdflow_input(spec, tmp_path / "out")
    req = json.loads((tmp_path / "out" / "restraints.request.json").read_text())
    atom = req[0]["atoms"][1]
    assert atom["selector"] == "X:1@O1" and atom["given"] == "X:1@smarts:[OX2H1]CCN"
    restraints[0]["atoms"][1] = "X:1@smarts:[#6]"  # two carbons
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "OCCN"}],
                 restraints=restraints)
    with pytest.raises(ValueError, match="matches 2 atoms"):
        build_mdflow_input(spec, tmp_path / "bad")


def test_charge_calculation_that_does_not_converge_is_explained(tmp_path):
    tool = tmp_path / "antechamber"
    tool.write_text('#!/bin/sh\necho "QMMM: No convergence in SCF after   1000 steps." > sqm.out\nexit 1\n')
    tool.chmod(0o755)
    lig = _ligand_atoms("CC(=O)O", "ACT", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CC(=O)[O-]"}])
    with pytest.raises(ValueError, match="did not converge.*Give prep and frcmod"):
        build_mdflow_input(spec, tmp_path / "out", parameterize_components=True, amber_bin=tmp_path)


# ---------------------------------------------------------------- hydrogens, charges and double bonds


def _mol3d(smiles: str, seed: int = 11):
    """RDKit conformer with every hydrogen: the reference for where hydrogens are."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def _residue_of(mol, order=None, *, hydrogens=True, resname="LIG", shift=(8.0, 12.0, 0.0)) -> list[Atom]:
    """The atoms of ``mol`` as a residue; ``order`` of the heavy atoms gives their names (C1, C2, O1, ...)."""
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    rows = list(order or heavy) + ([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1] if hydrogens else [])
    xyz, counts, out = mol.GetConformer().GetPositions() + np.array(shift), {}, []
    for i in rows:
        el = mol.GetAtomWithIdx(int(i)).GetSymbol()
        counts[el] = counts.get(el, 0) + 1
        out.append(Atom("HETATM", f"{el}{counts[el]}", resname, "X", 1, "", "", xyz[i], el))
    return out


def _hydrogens_at(atoms: list[Atom], radius: float = 1.25) -> dict[str, int]:
    """Number of hydrogens at each heavy atom, by distance."""
    heavy, hyd = [a for a in atoms if a.element != "H"], [a for a in atoms if a.element == "H"]
    return {a.name: sum(np.linalg.norm(a.xyz - h.xyz) < radius for h in hyd) for a in heavy}


def _component(tmp_path, residue, smiles, out="out", **entry) -> tuple[dict, list[Atom]]:
    spec = _spec(tmp_path, _protein() + residue, [{"from": {"chain": "X"}, "smiles": smiles, **entry}])
    m = build_mdflow_input(spec, tmp_path / out)
    return m, [a for a in read_pdb(tmp_path / out / "complex_md.pdb") if a.chain == "X"]


@pytest.mark.parametrize("smiles", [
    "CCC(=O)O", "C[C@H](O)C(=O)O", "COP(=O)(O)[O-]", "NC(=N)c1ccccc1", "C/C(O)=C/C(C)=O", "O=C(O)CCC(=O)[O-]",
    "OC1=CC(O)CC(=O)C1"])
def test_hydrogens_stay_where_the_input_has_them(tmp_path, smiles):
    """Equivalent heavy atoms in any order of the file: every hydrogen keeps its atom and its place."""
    mol = _mol3d(smiles)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    for k in range(4):
        order = [int(i) for i in np.random.default_rng(k).permutation(heavy)]
        given = _residue_of(mol, order)
        m, written = _component(tmp_path, given, smiles, out=f"out{k}")
        assert m["status"] == "ready_for_mdflow_prepare"
        assert _hydrogens_at(written) == _hydrogens_at(given)
        where = sorted(tuple(np.round(a.xyz, 2)) for a in given if a.element == "H")
        assert np.allclose(where, sorted(tuple(np.round(a.xyz, 2)) for a in written if a.element == "H"), atol=0.011)


def test_deprotonated_oxygen_does_not_depend_on_how_the_smiles_is_written(tmp_path):
    mol = _mol3d("[O-]c1ccccc1O")
    given = _residue_of(mol)
    for k, smiles in enumerate(("[O-]c1ccccc1O", "Oc1ccccc1[O-]")):
        _, written = _component(tmp_path, given, smiles, out=f"a{k}")
        assert _hydrogens_at(written) == _hydrogens_at(given)
        charged = [ln for ln in (tmp_path / f"a{k}/complex_md.pdb").read_text().splitlines() if ln[78:80] == "1-"]
        assert [ln[12:16].strip() for ln in charged] == ["O1"]
    with pytest.raises(ValueError, match="which of O1, O2 carry the hydrogens"):
        _component(tmp_path, _residue_of(mol, hydrogens=False), "Oc1ccccc1[O-]", out="b")


def test_bond_lengths_place_the_proton_of_a_pose_without_hydrogens(tmp_path):
    mol = _mol3d("CCC(=O)O")                    # C2, O3 (=O), O4 (-OH)
    for k, order in enumerate(([0, 1, 2, 3, 4], [4, 3, 2, 1, 0])):
        given = _residue_of(mol, order, hydrogens=False)
        _, written = _component(tmp_path, given, "OC(=O)CC", out=f"a{k}")
        carbon = min((a for a in given if a.element == "C"),
                     key=lambda c: sum(np.linalg.norm(c.xyz - o.xyz) for o in given if o.element == "O"))
        far = max((o for o in given if o.element == "O"), key=lambda o: np.linalg.norm(o.xyz - carbon.xyz))
        assert {n for n, h in _hydrogens_at(written).items() if h and n[0] == "O"} == {far.name}


def _equal_lengths(atoms: list[Atom], centre: str, ends: tuple[str, ...], length: float) -> list[Atom]:
    """The ends at one distance from their neighbour, as refinement leaves them."""
    by_name = {a.name: a for a in atoms}
    for name in ends:
        d = by_name[name].xyz - by_name[centre].xyz
        by_name[name].xyz = by_name[centre].xyz + d * length / np.linalg.norm(d)
    return atoms


def test_acid_with_equal_oxygens_stops_unless_deprotonated(tmp_path):
    given = _equal_lengths(_residue_of(_mol3d("CCC(=O)O"), hydrogens=False), "C3", ("O1", "O2"), 1.25)
    with pytest.raises(ValueError, match="which of O1, O2 carry the hydrogens.*Give this residue the hydrogens"):
        _component(tmp_path, given, "CCC(=O)O", out="a")
    m, written = _component(tmp_path, given, "CCC(=O)[O-]", out="b")
    assert m["net_charge_ligands"] == -1 and _hydrogens_at(written) == {"C1": 3, "C2": 2, "C3": 0, "O1": 0, "O2": 0}


@pytest.mark.parametrize("smiles", ["CO[P@](O)(=O)OCC", "CO[P@@](O)(=O)OCC", "C[P@](O)(=O)OC"])
def test_stereo_of_the_smiles_places_the_proton_of_a_phosphate(tmp_path, smiles):
    """Crystal structure: no hydrogens and equal P-O lengths. The oxygen with the proton follows from the label."""
    mol = _mol3d(smiles)
    p = next(a for a in mol.GetAtoms() if a.GetSymbol() == "P")
    hydroxyl = next(n.GetIdx() for n in p.GetNeighbors() if any(q.GetAtomicNum() == 1 for q in n.GetNeighbors()
                                                                ) and n.GetAtomicNum() == 8)
    oxo = next(b.GetOtherAtomIdx(p.GetIdx()) for b in p.GetBonds() if b.GetBondTypeAsDouble() == 2)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    swapped = [{hydroxyl: oxo, oxo: hydroxyl}.get(i, i) for i in heavy]
    for k, order in enumerate((heavy, swapped)):
        given = _residue_of(mol, order, hydrogens=False)
        free = [given[order.index(n.GetIdx())].name for n in p.GetNeighbors()
                if n.GetAtomicNum() == 8 and all(q.GetAtomicNum() in (1, 15) for q in n.GetNeighbors())]
        m, written = _component(tmp_path, _equal_lengths(given, "P1", tuple(free), 1.5), smiles, out=f"a{k}")
        assert m["status"] == "ready_for_mdflow_prepare" and m["components"][0]["stereo"]
        assert {n for n, h in _hydrogens_at(written).items() if h and n[0] == "O"} == {
            given[order.index(hydroxyl)].name}


def test_wrong_enantiomer_is_not_read_as_another_place_of_the_hydrogens(tmp_path):
    """The aldehyde and the alcohol of glyceraldehyde are equivalent by bonds alone, but not by their lengths."""
    given = _residue_of(_mol3d("OC[C@H](O)C=O"), hydrogens=False)
    assert _component(tmp_path, given, "OC[C@H](O)C=O", out="a")[0]["status"] == "ready_for_mdflow_prepare"
    assert _component(tmp_path, given, "OC[C@@H](O)C=O", out="b")[0]["status"] == "stereo_mismatch"


@pytest.mark.parametrize("smiles", ["CC(C)=CCOP(=O)([O-])OP(=O)([O-])[O-]", "OP(=O)([O-])OP(=O)([O-])[O-]"])
def test_diphosphate_with_phosphorus_atoms_close_together(tmp_path, smiles):
    """In the dictionary geometry of ADP, NAD and CoA the P atoms are 2.58 A apart, and not bonded."""
    from rdkit.Chem import rdMolTransforms

    mol = _mol3d(smiles)
    bridge = mol.GetSubstructMatch(Chem.MolFromSmarts("POP"))
    conf = mol.GetConformer()
    for i in (0, 2):
        rdMolTransforms.SetBondLength(conf, bridge[1], bridge[i], 1.61)
    rdMolTransforms.SetAngleDeg(conf, *bridge, 106.5)
    x = conf.GetPositions()
    assert np.linalg.norm(x[bridge[0]] - x[bridge[2]]) == pytest.approx(2.58, abs=0.01)
    m, written = _component(tmp_path, _residue_of(mol), smiles)
    assert m["net_charge_ligands"] == Chem.GetFormalCharge(mol)
    assert _hydrogens_at(written) == _hydrogens_at(_residue_of(mol))


@pytest.mark.parametrize("smiles, with_h", [("[H]/N=C(/N)c1ccccc1", True), ("[H]/N=C(\\N)c1ccccc1", True),
                                            ("[H]/N=C(/C)c1ccccc1", False), ("[H]/N=C(\\C)c1ccccc1", False)])
def test_hydrogen_written_in_the_smiles_of_an_imine(tmp_path, smiles, with_h):
    """The SMILES says on which side of C=N the hydrogen is; RDKit's conformer has it there."""
    mol = _mol3d(smiles)
    nitrogen = mol.GetSubstructMatch(Chem.MolFromSmarts("[NX2]=C"))[0]
    hydrogen, = [n.GetIdx() for n in mol.GetAtomWithIdx(nitrogen).GetNeighbors() if n.GetAtomicNum() == 1]
    want = mol.GetConformer().GetPositions()[hydrogen] + [8.0, 12.0, 0.0]
    m, written = _component(tmp_path, _residue_of(mol, hydrogens=with_h), smiles, out="a")
    assert m["status"] == "ready_for_mdflow_prepare" and len(written) == mol.GetNumAtoms()
    assert min(np.linalg.norm(a.xyz - want) for a in written if a.element == "H") < 0.3     # 1.7 A on the other side
    if with_h:                                      # the input shows the other isomer
        other = _component(tmp_path, _residue_of(mol), smiles.replace("[H]/", "[H]\\"), out="b")[0]
        assert other["status"] == "stereo_mismatch"


def test_smarts_on_oxygens_that_the_structure_does_not_tell_apart(tmp_path):
    """[O-] of an acetate with equal bonds is either oxygen; a restraint must name the one it means."""
    given = _equal_lengths(_residue_of(_mol3d("CC(=O)[O-]")), "C2", ("O1", "O2"), 1.25)
    comps = [{"from": {"chain": "X"}, "smiles": "CC(=O)[O-]"}]

    def request(atom, out):
        build_mdflow_input(_spec(tmp_path, _protein() + given, comps, restraints=[
            {"atoms": ["A:12@O", atom], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}]), tmp_path / out)
        return json.loads((tmp_path / out / "restraints.request.json").read_text())[0]["atoms"][1]
    with pytest.raises(ValueError, match="does not tell O1, O2 apart"):
        request("X:1@smarts:[O-]", "a")
    assert request("X:1@O2", "b")["name"] == "O2"
    assert request("X:1@smarts:[CX3]", "c")["name"] == "C2"


def test_restraint_names_a_hydrogen_of_the_input(tmp_path):
    """The hydrogens get new names in the output; a selector means the name in the complex."""
    mol = _mol3d("CCC(=O)O")
    given = _residue_of(mol, [4, 2, 1, 0, 3])
    for k, a in enumerate(reversed([a for a in given if a.element == "H"]), start=1):
        a.name = f"H{k}"
    hydroxyl = next(a for a in given if a.element == "H" and any(
        np.linalg.norm(a.xyz - o.xyz) < 1.25 for o in given if o.element == "O"))
    spec = _spec(tmp_path, _protein() + given, [{"from": {"chain": "X"}, "smiles": "CCC(=O)O"}], restraints=[
        {"atoms": ["A:12@O", f"X:1@{hydroxyl.name}"], "r2": 1.5, "r3": 2.0, "r4": 4.0, "k": 10.0}])
    build_mdflow_input(spec, tmp_path / "out")
    atom = json.loads((tmp_path / "out/restraints.request.json").read_text())[0]["atoms"][1]
    assert np.allclose(atom["xyz"], hydroxyl.xyz, atol=2e-3)
    named, = [a for a in read_pdb(tmp_path / "out/complex_md.pdb") if a.chain == "X" and a.name == atom["name"]]
    assert np.allclose(named.xyz, hydroxyl.xyz, atol=2e-3)
    build_mdflow_input(_spec(tmp_path, _protein() + given, [{"from": {"chain": "X"}, "smiles": "CCC(=O)[O-]"}]),
                       tmp_path / "ion")
    spec = _spec(tmp_path, _protein() + given, [{"from": {"chain": "X"}, "smiles": "CCC(=O)[O-]"}], restraints=[
        {"atoms": ["A:12@O", f"X:1@{hydroxyl.name}"], "r2": 1.5, "r3": 2.0, "r4": 4.0, "k": 10.0}])
    with pytest.raises(ValueError, match="this hydrogen is not written"):
        build_mdflow_input(spec, tmp_path / "gone")


# ---------------------------------------------------------------- supplied parameter files


PREP = """    0    0    2

This is a remark line
molecule.res
{res}   INT  0
CORRECT     OMIT DU   BEG
  0.0000
   1  DUMM  DU    M    0  -1  -2     0.000      .0        .0      .00000
   2  DUMM  DU    M    1   0  -1     1.449      .0        .0      .00000
   3  DUMM  DU    M    2   1   0     1.523   111.21       .0      .00000
{rows}

LOOP

IMPROPER

DONE
STOP
"""


def _prep_text(res, rows):
    """rows: (name, type, name of the atom it is bonded to)."""
    index = {name: k for k, (name, _, _) in enumerate(rows, start=4)}
    return PREP.format(res=res, rows="\n".join(
        f"{index[n]:4d}  {n:<4s}  {t:<2s}    E {index.get(p, 3):4d}{2:4d}{1:4d}     1.500   109.500   180.000  0.000000"
        for n, t, p in rows))


ETHANOL = [("C2", "c3", None), ("H4", "hc", "C2"), ("H2", "hc", "C2"), ("H6", "hc", "C2"), ("C1", "c3", "C2"),
           ("H1", "h1", "C1"), ("H3", "h1", "C1"), ("O1", "oh", "C1"), ("H5", "ho", "O1")]


@pytest.mark.parametrize("with_h", [True, False])
def test_supplied_prep_keeps_its_hydrogen_names(tmp_path, with_h):
    """tleap pairs atoms by name: a hydrogen of the structure must have the name it has in the prep file."""
    (tmp_path / "LIG.prep").write_text(_prep_text("LIG", ETHANOL))
    (tmp_path / "frcmod.LIG").write_text("remark\n")
    given = _residue_of(_mol3d("CCO"), [1, 0, 2], hydrogens=with_h)          # C1 is the carbon next to O
    m, written = _component(tmp_path, given, "OCC", prep="LIG.prep", frcmod="frcmod.LIG")
    at = {a.name: a.xyz for a in written}
    bonded = {n: p for n, _, p in ETHANOL if p}
    assert set(at) == {n for n, _, _ in ETHANOL}
    assert all(np.linalg.norm(at[n] - at[p]) < 1.6 for n, p in bonded.items())


def test_supplied_prep_of_another_state_stops(tmp_path):
    (tmp_path / "frcmod.LIG").write_text("remark\n")
    (tmp_path / "LIG.prep").write_text(_prep_text("LIG", ETHANOL))
    given = _residue_of(_mol3d("CC[O-]"), [1, 0, 2])
    with pytest.raises(ValueError, match="number of hydrogens on O1"):
        _component(tmp_path, given, "CC[O-]", prep="LIG.prep", frcmod="frcmod.LIG", out="a")
    (tmp_path / "LIG.prep").write_text(_prep_text("LIG", [tuple("O9" if x == "O1" else x for x in r) for r in ETHANOL]))
    with pytest.raises(ValueError, match="only in the prep file \\['O9'\\]"):
        _component(tmp_path, _residue_of(_mol3d("CCO"), [1, 0, 2]), "CCO", prep="LIG.prep", frcmod="frcmod.LIG", out="b")


def test_parameter_file_whose_hydrogen_names_are_not_read_builds_them_itself(tmp_path):
    (tmp_path / "LIG.lib").write_text('!!index array str\n "LIG"\n')
    (tmp_path / "frcmod.LIG").write_text("remark\n")
    m, written = _component(tmp_path, _residue_of(_mol3d("CCO")), "CCO", prep="LIG.lib", frcmod="frcmod.LIG")
    assert [a.name for a in written] == ["C1", "C2", "O1"] and "tleap builds them" in m["components"][0]["hydrogens"]


# ---------------------------------------------------------------- ions


def _ion(name, resname, element, chain="M", xyz=(30.0, 30.0, 30.0)):
    return Atom("HETATM", name, resname, chain, 1, "", "", np.array(xyz), element)


# unit, atom, charge: AmberTools atomic_ions.lib and frcmod.ionslm_126_opc
@pytest.mark.parametrize("name, resname, smiles, unit, atom", [
    ("FE", "FE", "[Fe+2]", "FE2", "FE2"), ("FE", "FE2", "[Fe+2]", "FE2", "FE2"), ("FE", "FE2", "[Fe+3]", "FE", "FE"),
    ("CU", "CU", "[Cu+]", "CU1", "CU"), ("CU", "CU1", "[Cu+2]", "CU", "CU"), ("EU", "EU", "[Eu+3]", "EU3", "EU3"),
    ("ZN", "ZN", "[Zn+2]", "ZN", "ZN"), ("TL", "TL", "[Tl+3]", "Tl", "Tl"), ("NA", "NA", "[Na+]", "Na+", "Na+")])
def test_ion_gets_the_unit_of_its_charge(tmp_path, name, resname, smiles, unit, atom):
    element = Chem.MolFromSmiles(smiles).GetAtomWithIdx(0).GetSymbol()
    spec = _spec(tmp_path, _protein() + [_ion(name, resname, element)], [{"from": "M:1", "smiles": smiles}],
                 restraints=[{"atoms": ["A:12@O", f"M:1@{name}"], "r2": 2.0, "r3": 3.0, "r4": 4.0, "k": 1.0}])
    m = build_mdflow_input(spec, tmp_path / "out")
    written, = [a for a in read_pdb(tmp_path / "out/complex_md.pdb") if a.chain == "M"]
    assert (written.resname, written.name) == (unit, atom) == (m["components"][0]["resname"], atom)
    assert json.loads((tmp_path / "out/restraints.request.json").read_text())[0]["atoms"][1]["name"] == atom


@pytest.mark.parametrize("element, smiles, known", [("Mn", "[Mn+3]", "MN \\(Mn2\\+\\)"), ("Co", "[Co+3]", "CO \\(Co2\\+\\)"),
                                                    ("Zn", "[Zn]", "ZN \\(Zn2\\+\\)")])
def test_ion_without_a_unit_stops(tmp_path, element, smiles, known):
    ion = _ion(element.upper(), element.upper(), element)
    with pytest.raises(ValueError, match=f"no unit for {element}.*{known}"):
        build_mdflow_input(_spec(tmp_path, _protein() + [ion], [{"from": "M:1", "smiles": smiles}]), tmp_path / "a")
    for f in ("x.prep", "x.frcmod"):
        (tmp_path / f).write_text("own parameters\n")
    m = build_mdflow_input(_spec(tmp_path, _protein() + [ion], [
        {"from": "M:1", "smiles": smiles, "prep": "x.prep", "frcmod": "x.frcmod"}]), tmp_path / "b")
    assert m["components"][0]["parameters"]["supplied"] is True


def test_ion_units_come_from_the_library_of_ambertools(tmp_path):
    """A library with another unit for Mn is followed; the names are not fixed in PairZyme."""
    lib = tmp_path / "amber/dat/leap/lib/atomic_ions.lib"
    lib.parent.mkdir(parents=True)
    (tmp_path / "amber/bin").mkdir()
    lib.write_text('!!index array str\n "MX3"\n!entry.MX3.unit.atoms table  str name  str type  int typex  int resx  '
                   'int flags  int seq  int elmnt  dbl chg\n "MQ" "Mn3+" 0 1 131072 1 25 3.000000\n'
                   '!entry.MX3.unit.atomspertinfo table  str pname\n "MQ" "Mn3+" 0 -1 0.0\n')
    spec = _spec(tmp_path, _protein() + [_ion("MN", "MN", "Mn")], [{"from": "M:1", "smiles": "[Mn+3]"}])
    m = build_mdflow_input(spec, tmp_path / "out", amber_bin=tmp_path / "amber/bin")
    written, = [a for a in read_pdb(tmp_path / "out/complex_md.pdb") if a.chain == "M"]
    assert (written.resname, written.name) == ("MX3", "MQ") and m["ion_library"] == str(lib)


def test_placed_ion_needs_a_name_that_gives_its_charge(tmp_path):
    src = _protein() + [_ion("FE", "FEO", "Fe", chain="", xyz=(9.0, 4.0, 1.0))]
    for a in src:
        a.chain = ""
    _write(tmp_path / "model.pdb", src)
    atoms = {"select": {"resname": "FEO"}, "chain": "M"}
    placed = {"source": "model.pdb", "citation": "test", "fit_radius": 30.0, "atoms": [atoms]}
    with pytest.raises(ValueError, match="FEO is not the name of a Fe ion.*FE \\(Fe3\\+\\), FE2 \\(Fe2\\+\\)"):
        build_mdflow_input(_spec(tmp_path, _protein(), [], placed=placed), tmp_path / "a")
    atoms.update(resname="FE2", adjust={"donors": ["A:12@O"], "min_other": 1.5})
    m = build_mdflow_input(_spec(tmp_path, _protein(), [], placed=placed), tmp_path / "b")
    written, = [a for a in read_pdb(tmp_path / "b/complex_md.pdb") if a.chain == "M"]
    assert (written.resname, written.name, m["placement"]["atoms"][0]["charge"]) == ("FE2", "FE2", 2)


def test_salt_ions_and_waters_follow_the_ligand(tmp_path):
    """mdflow restrains residues 1-n by number and does not count alkali and halide ions or water."""
    ions = [_ion("O", "HOH", "O", "W"), _ion("NA", "NA", "Na", "N", (30, 0, 30)), _ion("K", "K", "K", "K", (0, 30, 30)),
            _ion("CL", "CL", "Cl", "C", (30, 30, 0)), _ion("CU", "CU1", "Cu", "U", (-30, 0, 0)), _ion("ZN", "ZN", "Zn")]
    smiles = {"W": "O", "N": "[Na+]", "K": "[K+]", "C": "[Cl-]", "U": "[Cu+]", "M": "[Zn+2]"}
    comps = [{"from": f"{c}:1", "smiles": s} for c, s in smiles.items()] + [{"from": "X:1", "smiles": "CCO"}]
    build_mdflow_input(_spec(tmp_path, _protein() + ions + _residue_of(_mol3d("CCO")), comps), tmp_path / "out")
    order = list(dict.fromkeys(a.chain for a in read_pdb(tmp_path / "out/complex_md.pdb")))
    assert order[0] == "A" and set(order[1:4]) == {"U", "M", "X"} and set(order[4:7]) == {"N", "K", "C"}
    assert order[7:] == ["W"]


# ---------------------------------------------------------------- the protein chain


def _chain(steps: list[float], numbers: list[int], resname="GLY") -> list[Atom]:
    """Residues along x; ``steps``: C-N distance from each residue to the next one."""
    atoms, x0 = [], 0.0
    for k, number in enumerate(numbers):
        for name, d, el in (("N", (0, 0, 0), "N"), ("CA", (1.2, 0.9, 0.0), "C"), ("C", (2.4, 0.0, 0.0), "C"),
                            ("O", (2.6, -1.2, 0.0), "O")):
            atoms.append(Atom("ATOM", name, resname, "A", number, "", "", np.array([x0, 0, 0]) + np.array(d, float), el))
        x0 += 2.4 + (steps[k] if k < len(steps) else 0)
    return atoms


def _joined(path: Path) -> list[bool]:
    """For neighbours of chain A in the file: whether no TER is between them and SEQRES has them side by side."""
    import gemmi

    lines = path.read_text().splitlines()
    ters, last, seen = set(), None, []
    for ln in lines:
        if ln.startswith("ATOM") and ln[21] == "A":
            if ln[22:27] != last:
                seen.append(ln[22:27])
            last = ln[22:27]
        elif ln.startswith("TER") and last is not None:
            ters.add(last)
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.assign_label_seq_id()
    label = {f"{r.seqid.num:4d}{r.seqid.icode}": r.label_seq for r in st[0]["A"]}
    return [a not in ters and label[a] is not None and label[b] == label[a] + 1 for a, b in zip(seen, seen[1:])]


@pytest.mark.parametrize("steps, numbers, joined", [
    ([1.33, 8.2, 1.33], [10, 11, 12, 13], [True, False, True]),            # a gap that the numbers hide
    ([1.33, 8.2, 1.33], [10, 11, 41, 42], [True, False, True]),            # missing residues
    ([1.33, 1.33, 1.33], [124, 125, 127, 128], [True, True, True]),        # a complete chain that skips a number
    ([1.75, 6.4, 1.33, 9.0], [5, 6, 9, 11, 12], [True, False, True, False])])
def test_chain_breaks_follow_the_coordinates(tmp_path, steps, numbers, joined):
    m = build_mdflow_input(_spec(tmp_path, _chain(steps, numbers), []), tmp_path / "out")
    assert _joined(tmp_path / "out/complex_md.pdb") == joined
    assert [round(b["distance_A"], 1) for b in m["chain_breaks"]] == [round(s, 1) for s in steps if s > 3]


def test_breaks_of_a_nucleic_acid_strand(tmp_path):
    """O3'-P joins nucleotides: residues 1-2 are bonded, 2-3 are apart, 4 starts without phosphate."""
    atoms = []
    for k, x in enumerate((0.0, 6.1, 22.0, 28.1), start=1):
        for name, d, el in (("P", 0.0, "P"), ("O5'", 1.5, "O"), ("C5'", 2.8, "C"), ("C3'", 3.8, "C"), ("O3'", 4.5, "O")):
            if (k, name) != (4, "P"):
                atoms.append(Atom("ATOM", name, "DA", "A", k, "", "", np.array([x + d, 0.0, 0.0]), el))
    spec = _spec(tmp_path, atoms, [], mdflow={"forcefield": {"general": "DNA.OL15"}})
    protein = [Atom("ATOM", "CA", "GLY", "B", 1, "", "", np.array([0.0, 40.0, 0.0]), "C")]
    _write(tmp_path / "complex.pdb", atoms + protein)
    spec.write_text(yaml.safe_dump({**yaml.safe_load(spec.read_text()), "protein": {"chains": ["A", "B"]}}))
    m = build_mdflow_input(spec, tmp_path / "out")
    assert [b["between"] for b in m["chain_breaks"]] == [["DA A:2", "DA A:3"], ["DA A:3", "DA A:4"]]
    assert (tmp_path / "out/complex_md.pdb").read_text().count("TER\n") == 4


def test_chain_ends_that_are_neither_bonded_nor_apart_stop(tmp_path):
    with pytest.raises(ValueError, match="GLY A:11 and GLY A:12: the chain ends are 2.70 A apart"):
        build_mdflow_input(_spec(tmp_path, _chain([1.33, 2.7], [10, 11, 12]), []), tmp_path / "out")


@pytest.mark.parametrize("cap", ["ACE", "NME"])
def test_cap_in_hetatm_records_belongs_to_the_chain(tmp_path, cap):
    prot = _chain([1.33] * 3, [10, 11, 12, 13])
    x = 2.4 * 4 + 1.33 * 4
    atoms = (("C", (-1.33, 0, 0), "C"), ("O", (-1.9, 1.1, 0), "O"), ("CH3", (-2.1, -1.3, 0), "C")) if cap == "ACE" else (
        ("N", (x, 0, 0), "N"), ("C", (x + 1.2, 0.9, 0), "C"))
    caps = [Atom("HETATM", n, cap, "A", 9 if cap == "ACE" else 14, "", "", np.array(p, float), e) for n, p, e in atoms]
    build_mdflow_input(_spec(tmp_path, caps + prot if cap == "ACE" else prot + caps, []), tmp_path / "out")
    lines = [ln for ln in (tmp_path / "out/complex_md.pdb").read_text().splitlines() if ln[:6] in ("ATOM  ", "HETATM", "TER")]
    assert sum(ln[17:20] == cap for ln in lines) == len(atoms) and lines.count("TER") == 1 and lines[-1] == "TER"
    free = [Atom("HETATM", a.name, "GLY", "X", 1, "", "", a.xyz + [0, 30, 0], a.element) for a in _chain([], [1])]
    with pytest.raises(ValueError, match="GLY X:1"):             # a free amino acid is still not the chain
        build_mdflow_input(_spec(tmp_path, prot + free, []), tmp_path / "free")


# ---------------------------------------------------------------- protonation states


def _peptide(sequence: str, change=None) -> list[Atom]:
    """RDKit peptide with all hydrogens and PDB names. RDKit draws HID or HIE, ASP and GLU with a proton on the
    second oxygen, and LYS and ARG neutral; ``change(mol)`` edits the charges first."""
    mol = Chem.MolFromSequence(sequence)
    if change:
        change(mol)
        Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol, addResidueInfo=True)
    AllChem.EmbedMolecule(mol, randomSeed=2)
    AllChem.MMFFOptimizeMolecule(mol)
    out = []
    for a, x in zip(mol.GetAtoms(), mol.GetConformer().GetPositions()):
        info = a.GetPDBResidueInfo()
        out.append(Atom("ATOM", info.GetName().strip(), info.GetResidueName(), "A", info.GetResidueNumber(), "", "",
                        np.round(x, 3), a.GetSymbol()))
    return out


def _states(path: Path) -> dict[int, str]:
    return {a.resseq: a.resname for a in read_pdb(path) if a.record == "ATOM"}


def _charge(name, charge):
    def change(mol):
        for a in mol.GetAtoms():
            if a.GetPDBResidueInfo().GetName().strip() == name:
                a.SetFormalCharge(charge)
                a.SetNoImplicit(False)
    return change


@pytest.mark.parametrize("sequence, change, states", [
    ("GDG", None, {2: "ASH"}), ("GEG", None, {2: "GLH"}), ("GKG", None, {2: "LYN"}), ("GCG", None, {2: "CYS"}),
    ("GDG", _charge("OD2", -1), {2: "ASP"}), ("GEG", _charge("OE2", -1), {2: "GLU"}),
    ("GKG", _charge("NZ", 1), {2: "LYS"}), ("GCG", _charge("SG", -1), {2: "CYM"})])
def test_state_shown_by_the_hydrogens_is_kept(tmp_path, sequence, change, states):
    m = build_mdflow_input(_spec(tmp_path, _peptide(sequence, change), []), tmp_path / "out")
    written = _states(tmp_path / "out/complex_md.pdb")
    assert {k: written[k] for k in states} == states
    assert [s["to"] for s in m["protonation_states"]] == [s for s in states.values() if s in ("ASH", "GLH", "LYN", "CYM")]
    bare = [a for a in _peptide(sequence, change) if a.element != "H"]
    build_mdflow_input(_spec(tmp_path, bare, []), tmp_path / "bare")
    assert _states(tmp_path / "bare/complex_md.pdb")[2] in ("ASP", "GLU", "LYS", "CYS")


def _histidine(protons: set[str]) -> list[Atom]:
    """GHG with hydrogens on the given ring nitrogens, from the protonated ring."""
    def change(mol):
        ring = {a.GetPDBResidueInfo().GetName().strip(): a for a in mol.GetAtoms()}
        for name in ("ND1", "NE2"):
            ring[name].SetNoImplicit(False)
            ring[name].SetNumExplicitHs(0)
        for a, b, kind in (("CG", "CD2", "DOUBLE"), ("ND1", "CE1", "DOUBLE"), ("CG", "ND1", "SINGLE"),
                           ("CD2", "NE2", "SINGLE"), ("CE1", "NE2", "SINGLE")):
            mol.GetBondBetweenAtoms(ring[a].GetIdx(), ring[b].GetIdx()).SetBondType(getattr(Chem.BondType, kind))
        ring["ND1"].SetFormalCharge(1)
    atoms = _peptide("GHG", change)
    out = []
    for a in atoms:
        on = [n.name for n in atoms if n.resseq == 2 and n.name in ("ND1", "NE2") and np.linalg.norm(n.xyz - a.xyz) < 1.15]
        if a.element == "H" and on and on[0] not in protons:
            continue
        out.append(a)
    return out


@pytest.mark.parametrize("protons, state", [({"ND1"}, "HID"), ({"NE2"}, "HIE"), ({"ND1", "NE2"}, "HIP")])
def test_histidine_state_is_read_from_the_ring_nitrogens(tmp_path, protons, state):
    build_mdflow_input(_spec(tmp_path, _histidine(protons), []), tmp_path / "out")
    assert _states(tmp_path / "out/complex_md.pdb")[2] == state


def _without(atoms, donor, keep=0):
    """The atoms without the hydrogens on ``donor`` of residue 2, except the first ``keep``."""
    at = next(a.xyz for a in atoms if a.resseq == 2 and a.name == donor)
    near = [id(a) for a in atoms if a.element == "H" and np.linalg.norm(a.xyz - at) < 1.45]
    return [a for a in atoms if id(a) not in near[keep:]]


@pytest.mark.parametrize("sequence, donor, keep, state, count", [
    ("GYG", "OH", 0, "TYR", "0 H on OH"), ("GKG", "NZ", 0, "LYS", "0 H on NZ"), ("GKG", "NZ", 1, "LYS", "1 H on NZ"),
    ("GRG", "NH1", 0, "ARG", "0 H on NH1"), ("GHG", None, 0, "HIS", "0 H on ND1, 0 H on NE2"),
    ("SCS", "SG", 0, "CYS", "0 H on SG")])
def test_hydrogens_that_do_not_decide_a_state_leave_the_usual_one(tmp_path, sequence, donor, keep, state, count):
    """Models often leave out some hydrogens. That is no evidence for another state, and the output says so."""
    atoms = _histidine(set()) if donor is None else _without(_peptide(sequence), donor, keep)
    if sequence == "SCS":                          # the Ser of this model lack their hydroxyl hydrogens as well
        oxygens = [a.xyz for a in atoms if a.name == "OG"]
        atoms = [a for a in atoms if a.element != "H" or all(np.linalg.norm(a.xyz - o) > 1.2 for o in oxygens)]
    m = build_mdflow_input(_spec(tmp_path, atoms, []), tmp_path / "out")
    assert _states(tmp_path / "out/complex_md.pdb")[2] == state
    row, = [r for r in m["protonation_states"] if r["residue"] == "A:2"]
    assert row["to"] == state and "not shown by the input" in row["reason"] and count in row["reason"]


def test_hydrogens_that_contradict_a_state_stop(tmp_path):
    named = _histidine({"ND1"})
    for a in named:
        a.resname = "HIE" if a.resname == "HIS" else a.resname
    with pytest.raises(ValueError, match="HIE A:2 \\(its hydrogens show HID\\)"):
        build_mdflow_input(_spec(tmp_path, named, []), tmp_path / "a")
    acid = _peptide("GDG")                          # a second proton, on the carbonyl oxygen
    at = {a.name: a.xyz for a in acid if a.resseq == 2}
    acid.append(Atom("ATOM", "HD1", "ASP", "A", 2, "", "", at["OD1"] + 0.8 * (at["OD1"] - at["CG"]), "H"))
    with pytest.raises(ValueError, match="ASP A:2 \\(1 H on OD1, 1 H on OD2\\)"):
        build_mdflow_input(_spec(tmp_path, acid, []), tmp_path / "b")
    amine = _peptide("GKG", _charge("NZ", 1))
    for a in amine:
        a.resname = "LYN" if a.resname == "LYS" else a.resname
    with pytest.raises(ValueError, match="LYN A:2 \\(its hydrogens show LYS\\)"):
        build_mdflow_input(_spec(tmp_path, amine, []), tmp_path / "c")
    for a in amine:
        a.resname = "LYS" if a.resname == "LYN" else a.resname
    assert build_mdflow_input(_spec(tmp_path, amine, []), tmp_path / "d")["protonation_states"] == []


def test_named_state_with_missing_hydrogens_is_kept(tmp_path):
    named = _histidine({"ND1"})
    for a in named:
        a.resname = "HIP" if a.resname == "HIS" else a.resname
    build_mdflow_input(_spec(tmp_path, named, []), tmp_path / "out")
    assert _states(tmp_path / "out/complex_md.pdb")[2] == "HIP"


@pytest.mark.parametrize("first", [True, False])
def test_proton_of_an_acid_stays_on_its_oxygen(tmp_path, first):
    """AMBER has the proton of ASH on OD2, so an acid with the proton on OD1 swaps the two names."""
    atoms = _peptide("GDG")
    if first:
        for a in atoms:
            a.name = {"OD1": "OD2", "OD2": "OD1"}.get(a.name, a.name) if a.resseq == 2 else a.name
    proton_on = "OD1" if first else "OD2"
    oxygen = next(a for a in atoms if a.name == proton_on and a.resseq == 2)
    assert any(a.element == "H" and np.linalg.norm(a.xyz - oxygen.xyz) < 1.1 for a in atoms)
    spec = _spec(tmp_path, atoms, [], restraints=[
        {"atoms": [f"A:2@{proton_on}", "A:1@CA"], "r2": 2.0, "r3": 9.0, "r4": 12.0, "k": 1.0}])
    build_mdflow_input(spec, tmp_path / "out")
    written, = [a for a in read_pdb(tmp_path / "out/complex_md.pdb") if a.resseq == 2 and a.name == "OD2"]
    assert written.resname == "ASH" and np.allclose(written.xyz, oxygen.xyz, atol=2e-3)
    request = json.loads((tmp_path / "out/restraints.request.json").read_text())[0]["atoms"][0]
    assert request["name"] == "OD2" and np.allclose(request["xyz"], oxygen.xyz, atol=2e-3)


def _with_metal(atoms, donors, distance=2.1, element="Zn"):
    """A metal on the side of the donors that points away from their residue."""
    ring = {a.name: a.xyz for a in atoms if a.resseq == 2}
    out = []
    for k, d in enumerate(donors, start=1):
        near = np.mean([ring[n] for n in ring if n != d and np.linalg.norm(ring[n] - ring[d]) < 1.9 and n[0] != "H"], axis=0)
        u = (ring[d] - near) / np.linalg.norm(ring[d] - near)
        ion = _ion(element.upper(), element.upper(), element, xyz=tuple(ring[d] + distance * u))
        ion.resseq = k
        out.append(ion)
    return out


@pytest.mark.parametrize("sequence, donor, state", [("GHG", "NE2", "HID"), ("GHG", "ND1", "HIE"), ("GCG", "SG", "CYM")])
def test_metal_on_a_side_chain_sets_its_state(tmp_path, sequence, donor, state):
    """Without hydrogens in the input, tleap would put one between the donor and the metal."""
    bare = [a for a in _peptide(sequence) if a.element != "H"]
    zinc = _with_metal(bare, [donor])
    zn = [{"from": "M:1", "smiles": "[Zn+2]"}]
    m = build_mdflow_input(_spec(tmp_path, bare + zinc, zn), tmp_path / "out")
    assert _states(tmp_path / "out/complex_md.pdb")[2] == state
    row, = m["protonation_states"]
    assert (row["residue"], row["to"]) == ("A:2", state) and f"{donor} is 2.10 A from ZN" in row["reason"]


def test_metal_and_hydrogen_on_one_nitrogen_stop(tmp_path):
    zn = [{"from": "M:1", "smiles": "[Zn+2]"}]
    shown = _histidine({"NE2"})
    with pytest.raises(ValueError, match="HIE has a hydrogen on NE2, but NE2 is 2.10 A from ZN"):
        build_mdflow_input(_spec(tmp_path, shown + _with_metal(shown, ["NE2"]), zn), tmp_path / "a")
    bare = [a for a in shown if a.element != "H"]
    both = _with_metal(bare, ["ND1", "NE2"])
    with pytest.raises(ValueError, match="HIS A:2 \\(ND1 is 2.10 A from ZN M:1, NE2 is 2.10 A from ZN M:2"):
        build_mdflow_input(_spec(tmp_path, bare + both, [*zn, {"from": "M:2", "smiles": "[Zn+2]"}]), tmp_path / "b")
    thiol = _peptide("GCG")
    with pytest.raises(ValueError, match="CYS has a hydrogen on SG, but SG is 2.35 A from ZN"):
        build_mdflow_input(_spec(tmp_path, thiol + _with_metal(thiol, ["SG"], 2.35), zn), tmp_path / "c")


# sums of the covalent radii (Cordero 2008): Zn-S 2.27, Cd-S 2.49, Hg-S 2.37, Fe-S 2.37, Ni-S 2.29 A.
# A bond is at most 0.40 A longer, and 0.45 A longer is none.
@pytest.mark.parametrize("element, distance, state", [
    ("Zn", 2.35, "CYM"), ("Zn", 2.66, "CYM"), ("Zn", 2.70, None), ("Zn", 2.75, "CYS"), ("Zn", 3.15, "CYS"),
    ("Cd", 2.55, "CYM"), ("Cd", 2.88, "CYM"), ("Cd", 2.92, None), ("Cd", 3.05, "CYS"), ("Hg", 2.50, "CYM"),
    ("Fe", 2.30, "CYM"), ("Ni", 2.85, "CYS")])
def test_bond_of_a_cysteine_to_a_metal_depends_on_the_element(tmp_path, element, distance, state):
    bare = [a for a in _peptide("GCG") if a.element != "H"]
    spec = _spec(tmp_path, bare + _with_metal(bare, ["SG"], distance, element), [{"from": "M:1", "smiles": f"[{element}+2]"}])
    if state is None:
        with pytest.raises(ValueError, match=f"CYS A:2 \\(SG is {distance:.2f} A from {element.upper()}"):
            build_mdflow_input(spec, tmp_path / "out")
        return
    m = build_mdflow_input(spec, tmp_path / "out")
    assert _states(tmp_path / "out/complex_md.pdb")[2] == state
    assert [r["to"] for r in m["protonation_states"]] == (["CYM"] if state == "CYM" else [])


@pytest.mark.parametrize("distance, state", [(2.1, "HID"), (2.76, "HID"), (4.2, "HIS")])
def test_hydrogen_of_a_histidine_never_points_at_a_metal(tmp_path, distance, state):
    """At 2.76 A (Fe and His 99 in 1OS7) the hydrogen that tleap puts on NE2 would be 1.8 A from the metal."""
    bare = [a for a in _peptide("GHG") if a.element != "H"]
    spec = _spec(tmp_path, bare + _with_metal(bare, ["NE2"], distance, "Fe"), [{"from": "M:1", "smiles": "[Fe+2]"}])
    build_mdflow_input(spec, tmp_path / "out")
    assert _states(tmp_path / "out/complex_md.pdb")[2] == state


def test_state_without_a_terminal_residue_stops_at_a_chain_end(tmp_path):
    with pytest.raises(ValueError, match="ASH A:3 is at a chain end"):
        build_mdflow_input(_spec(tmp_path, _peptide("GGD"), []), tmp_path / "out")


# ---------------------------------------------------------------- system.yaml


def test_lists_of_the_user_join_the_generated_ones(tmp_path):
    for f in ("LIG.lib", "frcmod.LIG"):
        (tmp_path / f).write_text("x\n")
    mine = {"atoms": ["3@CA", "5@CA"], "r2": 1.0, "r3": 9.0, "r4": 12.0, "k": 5.0}
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "LIG", "X", 1),
                 [{"from": "X:1", "smiles": "CCO", "prep": "LIG.lib", "frcmod": "frcmod.LIG"}],
                 restraints=[{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}],
                 mdflow={"forcefield": {"custom_frcmod": ["mine.frcmod"], "custom_prep": ["mine.prep"]},
                         "restraints": {"distance": [mine]}})
    out = tmp_path / "out"
    build_mdflow_input(spec, out)
    ff = yaml.safe_load((out / "system.yaml").read_text())["forcefield"]
    assert ff == {"custom_prep": ["components/supplied_LIG.lib", "mine.prep"],
                  "custom_frcmod": ["components/supplied_frcmod.LIG", "mine.frcmod"]}
    prepared = _write(tmp_path / "prepared.pdb", read_pdb(out / "complex_md.pdb"))
    for _ in range(2):                                 # a second run writes its own entry anew
        resolve_restraints(out, prepared)
        rows = yaml.safe_load((out / "system.yaml").read_text())["restraints"]["distance"]
        assert rows[0] == mine and [r["atoms"] for r in rows] == [["3@CA", "5@CA"], ["3@O", "7@O1"]]


def test_replicas_are_left_to_mdflow(tmp_path):
    lig = _ligand_atoms("CCO", "LIG", "X", 1)
    comps = [{"from": "X:1", "smiles": "CCO"}]
    build_mdflow_input(_spec(tmp_path, _protein() + lig, comps), tmp_path / "a")
    assert "replicas" not in yaml.safe_load((tmp_path / "a/system.yaml").read_text())
    build_mdflow_input(_spec(tmp_path, _protein() + lig, comps, mdflow={"replicas": 5}), tmp_path / "b")
    assert yaml.safe_load((tmp_path / "b/system.yaml").read_text())["replicas"] == 5


def _fake_ambertools(root: Path) -> Path:
    """antechamber and parmchk2 that record their arguments and write files of the right form."""
    root.mkdir()
    (root / "antechamber").write_text(
        '#!/bin/sh\necho "$@" >> args.txt\n'
        'awk \'BEGIN{print "x"} /^HETATM/{n++; printf "%4d  %s  c3  M  3  2  1  1.5  109.5  180.0  %s\\n", '
        'n+3, substr($0,13,4), (n==1)?Q:"0.0"}\' Q=0.0 "$2" > "$6"\n')
    (root / "parmchk2").write_text('#!/bin/sh\necho "$@" >> args.txt\necho remark > "$6"\n')
    for f in root.iterdir():
        f.chmod(0o755)
    return root


@pytest.mark.parametrize("method, field", [("bcc", "gaff"), ("abcg2", "gaff2"), (None, "gaff2")])
def test_charge_method_and_force_field_belong_together(tmp_path, method, field):
    amber = _fake_ambertools(tmp_path / "bin")
    comp = {"from": "X:1", "smiles": "CCO", **({"charge_method": method} if method else {})}
    lig = _ligand_atoms("CCO", "LIG", "X", 1)
    build_mdflow_input(_spec(tmp_path, _protein() + lig, [comp]), tmp_path / "out", parameterize_components=True,
                       amber_bin=amber)
    ante, chk = (tmp_path / "out/components/args.txt").read_text().splitlines()
    assert ante.split()[ante.split().index("-at") + 1] == field and chk.split()[chk.split().index("-s") + 1] == field
    ff = yaml.safe_load((tmp_path / "out/system.yaml").read_text())["forcefield"]
    assert ff.get("general", "gaff2") == field                   # mdflow's default is gaff2
    other = {"gaff": "gaff2", "gaff2": "gaff"}[field]
    with pytest.raises(ValueError, match=f"needs mdflow.forcefield.general: {field}"):
        build_mdflow_input(_spec(tmp_path, _protein() + lig, [comp], mdflow={"forcefield": {"general": other}}),
                           tmp_path / "clash", parameterize_components=True, amber_bin=amber)


def test_two_charge_methods_of_different_force_fields_stop(tmp_path):
    ligands = _ligand_atoms("CCO", "LIG", "X", 1) + _ligand_atoms("CCN", "AMN", "Y", 1, shift=(8.0, 30.0, 0.0))
    comps = [{"from": "X:1", "smiles": "CCO", "charge_method": "bcc"}, {"from": "Y:1", "smiles": "CCN"}]
    with pytest.raises(ValueError, match="AMN.*use bcc .gaff. or abcg2 .gaff2. for every component"):
        build_mdflow_input(_spec(tmp_path, _protein() + ligands, comps), tmp_path / "out", parameterize_components=True,
                           amber_bin=_fake_ambertools(tmp_path / "bin"))


@pytest.mark.parametrize("change, message", [
    ({"restraint": []}, "restraint in the spec; did you mean restraints"),
    ({"protein": {"chains": ["A"], "protonations": {}}}, "protein.protonations in the spec; did you mean protonation"),
    ({"components": [{"from": "X:1", "smiles": "CCO", "charges": 0}]}, "components\\[0\\].charges .* charge"),
    ({"components": [{"from": {"chain": "X", "resnum": 1}, "smiles": "CCO"}]}, "components\\[0\\].from.resnum"),
    ({"omit": [{"resi": "SO4"}]}, "omit\\[0\\].resi"),
    ({"restraints": [{"atoms": ["A:12@O", "X:1@O1"], "rk2": 5}]}, "restraints\\[0\\].rk2"),
    ({"placed": {"source": "x", "citation": "y", "atoms": [{"select": {}, "adjust": {"donor": []}}]}},
     "placed.atoms\\[0\\].adjust.donor in the spec; did you mean donors"),
    ({"restrained-production": False}, "restrained-production in the spec; did you mean restrained_production")])
def test_unknown_key_of_the_spec_stops(tmp_path, change, message):
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "LIG", "X", 1), [{"from": "X:1", "smiles": "CCO"}])
    spec.write_text(yaml.safe_dump({**yaml.safe_load(spec.read_text()), **change}))
    with pytest.raises(ValueError, match=f"unknown key {message}"):
        build_mdflow_input(spec, tmp_path / "out")


def test_restraint_stays_on_its_copy_when_the_prepared_pdb_has_another_order(tmp_path):
    """Two identical chains: the names match twice, the coordinates once."""
    a = _protein()
    b = [Atom(x.record, x.name, x.resname, "B", x.resseq, "", "", x.xyz + [0, 20, 0], x.element) for x in a]
    spec = _spec(tmp_path, a + b, [], protein={"chains": ["A", "B"]}, restraints=[
        {"atoms": ["A:12@CA", "B:12@CA"], "r2": 2.5, "r3": 30.0, "r4": 35.0, "k": 10.0}])
    shift = np.array([-3.0, 7.0, 2.0])

    def prepared(*chains):
        moved = [Atom(x.record, x.name, x.resname, "", x.resseq + 100 * k, "", "", x.xyz + shift, x.element)
                 for k, chain in enumerate(chains) for x in chain]
        return _write(tmp_path / "prepared.pdb", moved)
    for name, chains, to in (("same", (a, b), ["3@CA", "9@CA"]), ("other", (b, a), ["9@CA", "3@CA"])):
        build_mdflow_input(spec, tmp_path / name)
        res = resolve_restraints(tmp_path / name, prepared(*chains))
        assert res["restraints"][0]["to"] == to and np.allclose(res["translation_A"], shift, atol=2e-3)
    build_mdflow_input(spec, tmp_path / "half")
    with pytest.raises(ValueError, match="0 translations put all 48 heavy solute atoms"):
        resolve_restraints(tmp_path / "half", prepared(b))


def _prepared_dna_and_cystine(tmp_path):
    """A DNA strand, a disulfide and a His, and the file that tleap writes for them with its own names."""
    atoms = []
    for k, (res, x) in enumerate((("DT", 0.0), ("DT", 6.1), ("DT", 12.2)), start=1):
        for j, (name, el) in enumerate((("P", "P"), ("O1P", "O"), ("O2P", "O"), ("C5M", "C"), ("C3*", "C"), ("O3'", "O"))):
            if k > 1 or j > 2:
                atoms.append(Atom("ATOM", name, res, "D", k, "", "", np.array([x + 0.9 * j, 0.3 * (j % 2), 0.0]), el))
    protein = _chain([1.33, 1.33], [1, 2, 3])
    for a in protein:
        a.xyz = a.xyz + [0.0, 30.0, 0.0]
        a.resname = {1: "CYS", 2: "HIS", 3: "CYS"}[a.resseq]
    sulfur = [Atom("ATOM", "SG", "CYS", "A", n, "", "", np.array([3.0 + dx, 33.5, 0.0]), "S") for n, dx in ((1, 0.0), (3, 2.05))]
    protein = [x for n in (1, 2, 3) for x in protein + sulfur if x.resseq == n]
    leap = {"O1P": "OP1", "O2P": "OP2", "C5M": "C7", "C3*": "C3'"}      # addPdbAtomMap of leaprc.DNA.OL15
    ends = {("D", 1): "DT5", ("D", 3): "DT3", ("A", 1): "CYX", ("A", 2): "HIE", ("A", 3): "CYX"}
    prepared = [Atom("ATOM", leap.get(a.name, a.name), ends.get((a.chain, a.resseq), a.resname), "", a.resseq, "", "",
                     a.xyz + [5.0, -2.0, 1.0], a.element) for a in protein + atoms]
    for a, b in zip(prepared, protein + atoms):
        a.resseq += 3 * (b.chain == "D")
    spec = _spec(tmp_path, protein + atoms, [], protein={"chains": ["A", "D"]},
                 mdflow={"forcefield": {"general": "DNA.OL15"}},
                 restraints=[{"atoms": ["A:2@CA", "D:2@O1P"], "r2": 2.5, "r3": 30.0, "r4": 35.0, "k": 10.0}])
    text = (tmp_path / "complex.pdb").read_text()
    (tmp_path / "complex.pdb").write_text("SSBOND   1 CYS A    1    CYS A    3\n" + text)
    return spec, prepared


def test_names_that_tleap_changes_on_purpose_are_accepted(tmp_path):
    spec, prepared = _prepared_dna_and_cystine(tmp_path)
    build_mdflow_input(spec, tmp_path / "out")
    res = resolve_restraints(tmp_path / "out", _write(tmp_path / "prepared.pdb", prepared))
    assert res["restraints"][0]["to"] == ["2@CA", "5@OP1"]


@pytest.mark.parametrize("change", ["atoms", "nucleic", "residue", "residues"])
def test_other_labels_in_the_prepared_pdb_stop(tmp_path, change):
    """Every solute atom is where it was, but some labels that no restraint uses are exchanged."""
    spec, prepared = _prepared_dna_and_cystine(tmp_path)
    build_mdflow_input(spec, tmp_path / "out")
    at = {(a.resseq, a.name): a for a in prepared}
    if change == "atoms":
        at[1, "N"].name, at[1, "C"].name = "C", "N"
    elif change == "nucleic":
        at[6, "OP1"].name, at[6, "OP2"].name = "OP2", "OP1"
    elif change == "residue":
        for a in prepared:
            a.resname = "ALA" if a.resseq == 2 else a.resname
    else:                                          # same residue and atom names, but in the neighbour's place
        at[1, "O"].xyz, at[3, "O"].xyz = at[3, "O"].xyz, at[1, "O"].xyz
    with pytest.raises(ValueError, match="names in the prepared PDB differ"):
        resolve_restraints(tmp_path / "out", _write(tmp_path / "prepared.pdb", prepared))


def test_ligand_of_mmpbsa_is_written_or_asked_for(tmp_path):
    """Without a mask mdflow takes the second chain, here protein, as the ligand."""
    a = _protein()
    b = [Atom(x.record, x.name, x.resname, "B", x.resseq, "", "", x.xyz + [0, 40, 0], x.element) for x in a]
    lig, second = _ligand_atoms("CCO", "LIG", "X", 1), _ligand_atoms("CCN", "AMN", "Y", 1, shift=(8.0, 25.0, 0.0))
    zinc, chains = _ion("ZN", "ZN", "Zn"), {"chains": ["A", "B"]}
    comps = [{"from": "M:1", "smiles": "[Zn+2]"}, {"from": "X:1", "smiles": "CCO"}]

    def build(out, atoms, comps, **extra):
        m = build_mdflow_input(_spec(tmp_path, a + b + atoms, comps, protein=chains, **extra), tmp_path / out)
        text = (tmp_path / out / "system.yaml").read_text()
        return (yaml.safe_load(text).get("mmpbsa") or {}), text, " ".join(m["next"])
    cfg, _, steps = build("one", [zinc] + lig, comps)
    assert cfg == {"ligand_mask": ":LIG"} and "ligand_mask" not in steps
    two = comps + [{"from": "Y:1", "smiles": "CCN"}]
    cfg, text, steps = build("two", [zinc] + lig + second, two)
    assert cfg == {} and all("set mmpbsa.ligand_mask" in t and ":AMN, :LIG" in t for t in (text, steps))
    cfg, _, steps = build("given", [zinc] + lig + second, two, mdflow={"mmpbsa": {"ligand_mask": ":AMN"}})
    assert cfg == {"ligand_mask": ":AMN"} and "ligand_mask" not in steps
    cfg, _, _ = build("chains", [zinc] + lig, comps, mdflow={"mmpbsa": {"ligand_chains": ["X"]}})
    assert cfg == {"ligand_chains": ["X"]}                       # mdflow refuses a mask together with chains
    named = [Atom(x.record, x.name, "017", x.chain, x.resseq, "", "", x.xyz, x.element) for x in lig]
    cfg, _, steps = build("digits", named, [{"from": "X:1", "smiles": "CCO"}])
    assert cfg == {} and "set mmpbsa.ligand_mask" in steps       # :017 is residue 17 for AMBER


@pytest.mark.parametrize("held", [True, False])
def test_output_says_which_stages_the_restraints_act_in(tmp_path, held):
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "LIG", "X", 1), [{"from": "X:1", "smiles": "CCO"}],
                 restraints=[{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}],
                 restrained_production=held)
    m = build_mdflow_input(spec, tmp_path / "out")
    for text in (m["restraint_stages"], (tmp_path / "out/system.yaml").read_text()):
        assert "The production run is not restrained" in text and ("equilibrate only" in text) is not held


@pytest.mark.parametrize("entry, message", [
    ({"atoms": ["A:12@O"]}, "needs 2 different atoms"),
    ({"atoms": ["A:12@O", "A:12@O"], "r3": 3.0}, "needs 2 different atoms"),
    ({"atoms": ["A:12@O", "X:1@O1", "X:1@C1"], "r3": 180}, "an angle needs r2, r3 and k"),
    ({"atoms": ["A:12@O", "X:1@O1", "X:1@C1"], "r2": 150, "r3": 180, "r4": 181, "k": 20}, "no value above 180"),
    ({"atoms": ["A:12@O", "X:1@O1"], "r2": 3.5, "r3": 3.0}, "r1 <= r2 <= r3 <= r4"),
    ({"atoms": ["A:12@O", "X:1@O1"], "k": 0}, "k must be positive"),
    ({"atoms": ["A:12@O", "X:1@O1"], "r2": 4.0}, "r1 <= r2 <= r3 <= r4"),
    ({"atoms": ["A:12@O", "X:1@O1"], "r3": 3.0, "r4": 3.0}, "no force on one side"),
    ({"atoms": ["A:12@O", "X:1@O1"], "r3": "3.0"}, "finite numbers")])
def test_a_restraint_that_mdflow_refuses_stops_at_once(tmp_path, entry, message):
    """mdflow reads the restraints only after the charges and the topology are made."""
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "ETH", "X", 1), [{"from": {"chain": "X"}, "smiles": "CCO"}],
                 restraints=[entry])
    with pytest.raises(ValueError, match=message):
        build_mdflow_input(spec, tmp_path / "out")
    assert not (tmp_path / "out").exists()
