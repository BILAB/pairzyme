"""Convert RDKit Mol → PDBQT for gnina/vina docking.

The meeko library is heavyweight (depends on gemmi); we keep imports lazy so
test collection without meeko installed is still cheap.
"""

from __future__ import annotations

from pathlib import Path


def smiles_to_3d_mol(smiles: str, *, seed: int = 42):
    """SMILES → RDKit Mol with 3D coordinates and explicit H."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"failed to parse SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def mol_to_pdbqt_string(mol) -> str:
    """RDKit Mol with 3D coords → PDBQT string (meeko).

    meeko (≥ 0.5) rejects multi-fragment Mols and Mols with implicit Hs with
    a ValueError raised from deep inside its own internals. We mirror both
    checks here so the failure surfaces at the PairZyme API boundary with
    an actionable error message. We deliberately do NOT silently call
    ``Chem.AddHs`` because that would shift atom indices the caller depends
    on (e.g. AAM map_num → atom_idx bridges).
    """
    from rdkit import Chem

    frags = Chem.GetMolFrags(mol)
    if len(frags) > 1:
        raise ValueError(
            f"mol_to_pdbqt_string: meeko requires a single-fragment Mol; "
            f"got {len(frags)} fragments. Use coupled-dock's static-merge "
            "policy: keep only the main fragment in the ligand Mol and merge "
            "small byproducts (CO2 / H2O / PPi) into the receptor as HETATM."
        )
    n_h_explicit = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "H")
    n_h_implicit_total = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    if n_h_explicit == 0 and n_h_implicit_total > 0:
        raise ValueError(
            "mol_to_pdbqt_string: meeko requires explicit Hs. Call "
            "Chem.AddHs(mol, addCoords=True) on the caller side before "
            "handing the Mol to this helper (writer-side AddHs would shift "
            "atom indices that AAM map bridges rely on)."
        )

    from meeko import MoleculePreparation, PDBQTWriterLegacy

    # an opened macrocycle gets the atom type CG0 at the cut bond, which gnina cannot read: its ring stays rigid
    prep = MoleculePreparation(rigid_macrocycles=True)
    setups = prep.prepare(mol)
    if not setups:
        raise RuntimeError("meeko returned no setups")
    pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise RuntimeError(f"meeko PDBQT export failed: {err}")
    return pdbqt


def write_mol_pdbqt(mol, out_path: Path | str) -> Path:
    """RDKit Mol with 3D coords → PDBQT file (thin file wrapper).

    The Mol must already be single-fragment with explicit Hs (see
    :func:`mol_to_pdbqt_string` for the contract). Use this entry point
    when the caller (e.g. ``docking.coupled.run_coupled``) has already
    prepared a ConstrainedEmbed pose and just needs a file on disk for
    gnina to consume.
    """
    out_path = Path(out_path)
    pdbqt = mol_to_pdbqt_string(mol)
    out_path.write_text(pdbqt)
    return out_path


def write_ligand_pdbqt(smiles: str, out_path: Path | str, *, seed: int = 42) -> Path:
    """Convenience: SMILES → PDBQT file."""
    out_path = Path(out_path)
    mol = smiles_to_3d_mol(smiles, seed=seed)
    pdbqt = mol_to_pdbqt_string(mol)
    out_path.write_text(pdbqt)
    return out_path
