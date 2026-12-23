"""Superposition by sequence, and distances that do not depend on the atom order."""
from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from enzyrxpair.docking.cofactor_inject import extract_cofactor_to_sdf, resolve_cofactor_yaml
from enzyrxpair.docking.reactive_distance import compute_reactive_distance
from enzyrxpair.docking.receptor_align import align_protein_backbone

NAMES = ["ALA", "GLY", "SER", "LEU", "ASP", "LYS", "PHE", "TRP", "HIS", "VAL", "THR", "GLU"]


def _pdb(path, xyz, names, start=1, chain="A", ligand=None):
    lines = [f"ATOM  {i + 1:5d}  CA  {n} {chain}{start + i:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00           C"
             for i, (p, n) in enumerate(zip(xyz, names))]
    for i, p in enumerate(ligand if ligand is not None else []):
        lines.append(f"HETATM{900 + i:5d}  C{i + 1}  LIG {chain} 500    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                     "  1.00  0.00           C")
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


@pytest.fixture
def protein():
    rng = np.random.default_rng(1)
    return np.cumsum(rng.normal(0, 2.2, (80, 3)), axis=0), [NAMES[k] for k in rng.integers(0, len(NAMES), 80)]


def _moved(x):
    t = np.radians(50)
    return np.asarray(x) @ np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]).T + 7


@pytest.mark.parametrize("change", ["same", "no N-terminus", "gap", "mutated", "other numbering"])
def test_cofactor_lands_in_its_site(tmp_path, protein, change):
    xyz, names = protein
    site = xyz[40] + np.array([[4.0, 0, 0], [5.4, 0, 0]])
    rows, given, start = list(range(80)), list(names), 1
    if change == "no N-terminus":
        rows = rows[3:]
    elif change == "gap":
        rows = rows[:20] + rows[27:]
    elif change == "mutated":
        given[::7] = ["MET"] * len(given[::7])
    elif change == "other numbering":
        start = 200
    receptor = _pdb(tmp_path / "r.pdb", xyz, names)
    source = _pdb(tmp_path / "c.pdb", _moved(xyz[rows]), [given[i] for i in rows], start, ligand=_moved(site))
    extract_cofactor_to_sdf(source, "LIG", receptor, tmp_path / "o.sdf")
    got = Chem.SDMolSupplier(str(tmp_path / "o.sdf"), sanitize=False)[0].GetConformer().GetPositions()
    assert np.linalg.norm(got - site, axis=1).max() < 0.02


def test_moved_domain_does_not_pull_the_fit(tmp_path, protein):
    xyz, names = protein
    bent = xyz.copy()
    bent[60:] += [0, 9, 0]
    _, _, rmsd = align_protein_backbone(_pdb(tmp_path / "a.pdb", bent, names), _pdb(tmp_path / "b.pdb", xyz, names))
    assert rmsd < 0.01


def test_unrelated_protein_and_missing_cofactor_stop(tmp_path, protein):
    xyz, names = protein
    receptor = _pdb(tmp_path / "r.pdb", xyz, names)
    other = _pdb(tmp_path / "o.pdb", np.random.default_rng(5).normal(0, 20, (80, 3)), names[::-1], ligand=[[0, 0, 0]])
    with pytest.raises(ValueError, match="no 30 residues"):
        extract_cofactor_to_sdf(other, "LIG", receptor, tmp_path / "x.sdf")
    with pytest.raises(ValueError, match="no HETATM NAD"):
        resolve_cofactor_yaml({"R": {"pdb": str(receptor), "resname": "NAD"}}, {"R": receptor}, tmp_path)


def test_reactive_distance_does_not_assume_the_smiles_order(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("OCCCCCl"))
    AllChem.EmbedMolecule(mol, randomSeed=2)
    mol = Chem.RemoveHs(mol)
    p = mol.GetConformer().GetPositions()
    lines = [f"HETATM{i + 1:5d} {a.GetSymbol() + str(i + 1):<4s} LIG X   1    {q[0]:8.3f}{q[1]:8.3f}{q[2]:8.3f}"
             f"  1.00  0.00          {a.GetSymbol().upper():>2s}" for i, (a, q) in enumerate(zip(mol.GetAtoms(), p))]
    (tmp_path / "c.pdb").write_text("\n".join(lines) + "\nEND\n")
    (tmp_path / "m.json").write_text(json.dumps({
        "mapped_smiles": {"R": "[Cl:6][CH2:5][CH2:4][CH2:3][CH2:2][OH:1]", "P": "[Cl-:6].[CH2:5]1[CH2:4][CH2:3][CH2:2][O:1]1"},
        "bond_changes": [{"map_i": 1, "map_j": 5, "kind": "forming"}]}))
    d = compute_reactive_distance(tmp_path / "c.pdb", tmp_path / "m.json", "R")
    assert d["mean"] == pytest.approx(np.linalg.norm(p[0] - p[4]), abs=2e-3)
