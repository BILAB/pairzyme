"""Superposition by sequence, and distances that do not depend on the atom order."""
from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.docking.cofactor_inject import extract_cofactor_to_sdf, resolve_cofactor_yaml
from pairzyme.docking.reactive_distance import compute_reactive_distance
from pairzyme.docking.receptor_align import align_protein_backbone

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


def _protein(length, seed):
    """A random chain: residue names and CA positions."""
    rng = np.random.default_rng(seed)
    letters = ["ALA", "ARG", "ASN", "ASP", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "SER", "THR", "TRP", "TYR", "VAL"]
    steps = rng.normal(size=(length, 3))
    return [letters[i] for i in rng.integers(0, len(letters), length)], np.cumsum(
        3.8 * steps / np.linalg.norm(steps, axis=1, keepdims=True), axis=0)


def _complex(path, chains):
    """``chains``: (chain name, residue names, CA positions)."""
    lines = []
    for chain, names, xyz in chains:
        for n, (name, p) in enumerate(zip(names, xyz), start=1):
            lines.append(f"ATOM  {len(lines) + 1:5d}  CA  {name} {chain}{n:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                         "  1.00  0.00           C")
    path.write_text("\n".join([*lines, "END"]) + "\n")
    return path


@pytest.mark.parametrize("names", ["AB", "BA"])
@pytest.mark.parametrize("moved", [0.0, 1.0, 9.0])
def test_every_subunit_has_to_be_in_the_frame(tmp_path, names, moved):
    """Homodimer: one subunit is displaced by a known distance in the second file, whatever the chain names."""
    from pairzyme.docking.assembly import require_same_frame
    from pairzyme.docking.receptor_align import frame_shift

    seq, xyz = _protein(60, 1)
    partner = -xyz + [40.0, 0, 0]
    a = _complex(tmp_path / "a.pdb", [("A", seq, xyz), ("B", seq, partner)])
    b = _complex(tmp_path / "b.pdb", [(names[0], seq, xyz), (names[1], seq[:55], partner[:55] + [0, moved, 0])])
    assert frame_shift(a, b) == pytest.approx(moved, abs=0.01) and frame_shift(b, a) == pytest.approx(moved, abs=0.01)
    if moved > 2:
        with pytest.raises(ValueError, match="not superposed"):
            require_same_frame(a, b)
    else:
        require_same_frame(a, b)


def test_corresponding_chains_of_a_heteromer_are_compared(tmp_path):
    """Two different subunits, a peptide of one file only and a missing copy."""
    from pairzyme.docking.receptor_align import frame_shift

    (alpha, x), (beta, y), (peptide, z) = _protein(80, 1), _protein(70, 2), _protein(9, 3)
    y, z = y + [50.0, 0, 0], z + [0, 60.0, 0]
    a = _complex(tmp_path / "a.pdb", [("A", alpha, x), ("B", beta, y), ("P", peptide, z)])
    assert frame_shift(a, _complex(tmp_path / "b.pdb", [("H", beta, y), ("L", alpha, x)])) < 0.01
    assert frame_shift(a, _complex(tmp_path / "c.pdb", [("H", beta, y + [6.0, 0, 0]), ("L", alpha, x)])) == pytest.approx(6, abs=0.01)
    dimer = _complex(tmp_path / "d.pdb", [("A", alpha, x), ("B", alpha, x + [70.0, 0, 0])])
    assert frame_shift(dimer, _complex(tmp_path / "e.pdb", [("A", alpha, x + [70.0, 0, 0])])) < 0.01
    # a mutated homologue is still compared
    changed = ["GLY" if i % 3 else name for i, name in enumerate(alpha)]
    assert frame_shift(_complex(tmp_path / "f.pdb", [("A", alpha, x)]),
                       _complex(tmp_path / "g.pdb", [("A", changed, x + [0, 0, 7.0])])) == pytest.approx(7, abs=0.01)
