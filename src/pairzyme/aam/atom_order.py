"""Cross-check the atom ordering of a ligand parsed from a PDB against a
canonical reference SMILES. Useful in `product` mode where the user wants
to keep the existing ligand pose but the PairZyme pipeline assumes a
particular atom-ordering convention (e.g. RXNMapper-mapped reactant /
product).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AtomOrderResult:
    matched: bool
    n_atoms_mol: int
    n_atoms_smiles: int
    map_pdb_to_smiles: dict[int, int]


def _ligand_mol_from_pdb(
    pdb_path: Path | str, ligand_resname: str, residue: str | None = None
):  # pragma: no cover - rdkit branch
    from rdkit import Chem

    from ..validation.qmmm_oracle import residue_id
    from ..validation.structure_io import read_as_pdb_text

    text = read_as_pdb_text(pdb_path)
    keep_lines: list[str] = []
    for line in text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if line[17:20].strip() == ligand_resname and (residue is None or residue_id(line) == residue):
            keep_lines.append(line[:22] + "   1" + line[26:] if residue is not None else line)
    if not keep_lines:
        raise ValueError(f"ligand {ligand_resname!r} not found in {pdb_path}")
    keep_lines.append("END")
    block = "\n".join(keep_lines) + "\n"
    mol = Chem.MolFromPDBBlock(block, sanitize=True, removeHs=False)
    if mol is None:
        raise ValueError(
            f"RDKit failed to parse ligand {ligand_resname!r} from {pdb_path}"
        )
    return mol


def verify_ligand_atom_order(
    pdb_path: Path | str,
    ligand_resname: str,
    canonical_smiles: str,
    *, residue: str | None = None,
) -> AtomOrderResult:
    """Match the heavy-atom skeleton of the in-PDB ligand against the
    canonical SMILES and return a per-atom mapping.

    Returns AtomOrderResult.matched=True iff every heavy atom in the
    canonical SMILES maps to exactly one heavy atom in the PDB ligand.
    """
    from rdkit import Chem

    mol = _ligand_mol_from_pdb(pdb_path, ligand_resname, residue)
    template = Chem.MolFromSmiles(canonical_smiles)
    if template is None:
        raise ValueError(f"failed to parse SMILES: {canonical_smiles!r}")
    template_h = Chem.RemoveHs(template)
    mol_h = Chem.RemoveHs(mol)
    matches = mol_h.GetSubstructMatch(template_h)
    if not matches or mol_h.GetNumAtoms() != template_h.GetNumAtoms():
        return AtomOrderResult(
            matched=False,
            n_atoms_mol=mol_h.GetNumAtoms(),
            n_atoms_smiles=template_h.GetNumAtoms(),
            map_pdb_to_smiles={},
        )
    mapping = {pdb_idx: smi_idx for smi_idx, pdb_idx in enumerate(matches)}
    return AtomOrderResult(
        matched=True,
        n_atoms_mol=mol_h.GetNumAtoms(),
        n_atoms_smiles=template_h.GetNumAtoms(),
        map_pdb_to_smiles=mapping,
    )
