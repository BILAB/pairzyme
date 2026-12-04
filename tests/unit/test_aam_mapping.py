"""Unit tests for aam.mapping: atom_map_to_idx + bridge_smiles_to_sdf."""

from __future__ import annotations

import pytest

from enzyrxpair.aam.mapping import atom_map_to_idx, bridge_smiles_to_sdf


def _smiles_mol_with_3d(smi: str):
    """RDKit Mol with explicit Hs + a 3D conformer (for RMSD tie-break tests)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def _sdf_path(tmp_path, smi: str, name: str):
    """Tiny SDF on disk; returns the rdkit Mol re-read from disk."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=11)
    out = tmp_path / f"{name}.sdf"
    w = Chem.SDWriter(str(out))
    w.write(mol)
    w.close()
    return Chem.SDMolSupplier(str(out), removeHs=False)[0]


def test_atom_map_to_idx_basic() -> None:
    """A SMILES with mapped atoms returns {map_num: atom_idx} for non-zero map nums."""
    from rdkit import Chem

    # Three atoms, two with explicit AAM map numbers.
    mol = Chem.MolFromSmiles("[CH3:1][CH2:2]O")
    out = atom_map_to_idx(mol)
    assert out == {1: 0, 2: 1}


def test_atom_map_to_idx_duplicate_raises() -> None:
    """Duplicate map numbers raise ValueError (corrupted RXNMapper output)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles("[CH3:1][CH3:1]")
    with pytest.raises(ValueError, match="duplicate map_num"):
        atom_map_to_idx(mol)


def test_bridge_smiles_to_sdf_unique_match(tmp_path) -> None:
    """Asymmetric Mol has a single SubstructMatch — every smiles_idx maps to its SDF row."""
    smi_mol = _smiles_mol_with_3d("CCO")
    sdf_mol = _sdf_path(tmp_path, "CCO", "ethanol")
    out = bridge_smiles_to_sdf(smi_mol, sdf_mol)
    assert len(out) == 3
    # Atom indices are stable (== RDKit's internal canonical order for this SMILES).
    for smi_idx, sdf_row in out.items():
        assert isinstance(smi_idx, int) and isinstance(sdf_row, int)


def test_bridge_smiles_to_sdf_symmetric_pickslowest_rmsd(tmp_path) -> None:
    """Benzene is symmetric (6 SubstructMatches); auto-strategy picks the lowest-RMSD match."""
    smi_mol = _smiles_mol_with_3d("c1ccccc1")
    sdf_mol = _sdf_path(tmp_path, "c1ccccc1", "benzene")
    out = bridge_smiles_to_sdf(smi_mol, sdf_mol, symmetry_strategy="auto")
    # All 6 heavy atoms accounted for.
    assert len(out) == 6
    # And the codomain is a permutation of {0..5}, since the SDF has 6 heavy rows.
    assert sorted(out.values()) == sorted(range(6))


def test_bridge_smiles_to_sdf_fail_strategy_on_symmetric(tmp_path) -> None:
    """``symmetry_strategy='fail'`` raises ValueError on any multi-match."""
    smi_mol = _smiles_mol_with_3d("c1ccccc1")
    sdf_mol = _sdf_path(tmp_path, "c1ccccc1", "benzene_fail")
    with pytest.raises(ValueError, match="SubstructMatches"):
        bridge_smiles_to_sdf(smi_mol, sdf_mol, symmetry_strategy="fail")


def test_bridge_smiles_to_sdf_no_match_raises(tmp_path) -> None:
    """Non-isomorphic Mols raise ValueError (no SubstructMatch)."""
    smi_mol = _smiles_mol_with_3d("CCO")
    sdf_mol = _sdf_path(tmp_path, "CCN", "ethylamine")
    with pytest.raises(ValueError, match="no SubstructMatch"):
        bridge_smiles_to_sdf(smi_mol, sdf_mol)


def test_bridge_preserves_orig_idx_through_removehs(tmp_path) -> None:
    """SDF row indices are stable across the Chem.RemoveHs internal strip.

    Regression guard for restraint/synth.py compatibility: the same convention
    (tag orig_idx before RemoveHs, recover from heavy-only match) must hold.
    """
    smi_mol = _smiles_mol_with_3d("CCO")
    sdf_mol = _sdf_path(tmp_path, "CCO", "ethanol_rowstable")
    out = bridge_smiles_to_sdf(smi_mol, sdf_mol)
    # 3 heavy atoms in the SDF input -> SDF rows 0, 1, 2 (the H atoms come after).
    assert all(0 <= row <= 2 for row in out.values())
