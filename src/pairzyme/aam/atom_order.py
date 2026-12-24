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

    from ..validation.qmmm_oracle import parse_residue_id, residue_id
    from ..validation.structure_io import detect_format, read_with_chain_names, with_decimal_serials

    text, shortened = read_with_chain_names(pdb_path)
    selected = None
    if ":" in ligand_resname:
        chain, number, icode = parse_residue_id(ligand_resname)
        selected = f"{shortened.get(chain, chain)}:{number}{icode}"
    keep_lines: list[str] = []
    for line in text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        matches = (residue_id(line) == selected if selected is not None
                   else line[17:20].strip() == ligand_resname)
        if matches:
            keep_lines.append(line)
    if not keep_lines:
        raise ValueError(f"ligand {ligand_resname!r} not found in {pdb_path}")
    if len({residue_id(line) for line in keep_lines}) != 1:
        raise ValueError(f"ligand {ligand_resname!r} occurs more than once; use CHAIN:RESSEQ")
    serials = {line[6:11] for line in keep_lines}
    for line in text.splitlines():
        if not line.startswith("CONECT") or line[6:11] not in serials:
            continue
        neighbors = [line[i:i + 5] for i in range(11, len(line), 5)
                     if line[i:i + 5] in serials]
        if neighbors:
            keep_lines.append(line[:11] + "".join(neighbors))
    cif_bonds = {}
    if detect_format(pdb_path) == "cif":
        import gemmi

        component = keep_lines[0][17:20].strip()
        block = gemmi.cif.read(str(pdb_path)).sole_block()
        rows = block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
        for row in rows:
            name, a, b, order = map(gemmi.cif.as_string, row)
            if name == component:
                cif_bonds[a, b] = order.upper()
    has_bonds = bool(cif_bonds) or any(line.startswith("CONECT") for line in keep_lines)
    keep_lines.append("END")
    block = "\n".join(with_decimal_serials(keep_lines)) + "\n"
    mol = Chem.MolFromPDBBlock(block, sanitize=not cif_bonds, removeHs=False, proximityBonding=not has_bonds)
    if mol is None:
        raise ValueError(
            f"RDKit failed to parse ligand {ligand_resname!r}"
        )
    if cif_bonds:
        from rdkit.Chem import rdchem

        bond_types = {"SING": rdchem.BondType.SINGLE, "DOUB": rdchem.BondType.DOUBLE,
                      "TRIP": rdchem.BondType.TRIPLE, "AROM": rdchem.BondType.AROMATIC,
                      "QUAD": rdchem.BondType.QUADRUPLE}
        indexed = {a.GetPDBResidueInfo().GetName().strip(): a.GetIdx() for a in mol.GetAtoms()}
        editable = Chem.RWMol(mol)
        for (a, b), order in cif_bonds.items():
            if a not in indexed or b not in indexed:
                continue
            i, j = indexed[a], indexed[b]
            if order not in bond_types:
                raise ValueError(f"ligand {ligand_resname!r}: unsupported mmCIF bond order {order!r}")
            bond = editable.GetBondBetweenAtoms(i, j)
            if bond is None:
                editable.AddBond(i, j, bond_types[order])
            else:
                bond.SetBondType(bond_types[order])
        mol = editable.GetMol()
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol)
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
    from .mapping import _molecular_matches

    matches = _molecular_matches(template_h, mol_h, max_matches=1)
    if not matches:
        return AtomOrderResult(
            matched=False,
            n_atoms_mol=mol_h.GetNumAtoms(),
            n_atoms_smiles=template_h.GetNumAtoms(),
            map_pdb_to_smiles={},
        )
    mapping = {pdb_idx: smi_idx for smi_idx, pdb_idx in enumerate(matches[0])}
    return AtomOrderResult(
        matched=True,
        n_atoms_mol=mol_h.GetNumAtoms(),
        n_atoms_smiles=template_h.GetNumAtoms(),
        map_pdb_to_smiles=mapping,
    )
