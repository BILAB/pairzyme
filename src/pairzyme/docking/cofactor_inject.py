"""Variant C wire-up (2026-05-12) — extract cofactor from co-crystal PDB,
align to receptor frame, return SDF for use as byproducts.

User-facing yaml schema (proposed):

    coupled:
      cofactor_from_pdb:
        R:
          pdb: bench_30/pdbs/1ZB6.pdb
          resname: DIN          # cofactor resname in co-crystal
          smiles: "..."         # optional: bond orders and charges
        P:
          pdb: bench_30/pdbs/1ZCW.pdb
          resname: DIN

At run_coupled time, for each state, this helper:
1. Reads co-crystal protein CA atoms + cofactor HETATM
2. Reads the per-state receptor protein CA atoms
3. Superposes the co-crystal on the receptor (CA atoms paired by sequence)
4. Applies transform to cofactor atoms
5. Writes a per-state SDF (or PDB) in the receptor frame
6. Returns the SDF path so it can be merged into byproducts

The returned SDF can then be added to ``spec.byproduct_sdfs_by_state``,
which feeds ``merge_static_byproducts`` (= existing variant C path).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _read_hetatm_lines(text: str, resname: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        if not ln.startswith("HETATM"):
            continue
        if ln[17:20].strip() != resname:
            continue
        out.append(ln)
    return out


def _cofactor_mol(cof_lines: list[str], moved: list[str], text: str, smiles: str | None, resname: str):
    """The cofactor at its new position, with bond orders and charges from ``smiles`` or the CONECT records."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from ..pose_select import BondAssignError, match_smiles
    from ..receptor.curator import _conect_serials
    from ..validation.qmmm_oracle import _guess_element

    if smiles:
        heavy = [ln for ln in moved if (ln[76:78].strip() or _guess_element(ln[12:16])).upper() not in {"H", "D"}]
        xyz = np.array([[float(ln[i:i + 8]) for i in (30, 38, 46)] for ln in heavy])
        try:
            _, order = match_smiles([(ln[76:78].strip() or _guess_element(ln[12:16])).upper() for ln in heavy],
                                    xyz, smiles)
        except BondAssignError as exc:
            raise ValueError(f"cofactor {resname}: the SMILES does not match the residue ({exc})") from exc
        mol = Chem.MolFromSmiles(smiles)
        conf = Chem.Conformer(mol.GetNumAtoms())
        for k, i in enumerate(order):
            conf.SetAtomPosition(k, Point3D(*map(float, xyz[i])))
        mol.AddConformer(conf, assignId=True)
        return Chem.AddHs(mol, addCoords=True)
    serials = {int(ln[6:11]) for ln in cof_lines}
    conect = []
    for ln in text.splitlines():
        if ln.startswith("CONECT"):
            record = _conect_serials(ln)
            partners = [x for x in record[1:] if x in serials]
            if record and record[0] in serials and partners:
                conect.append("CONECT" + "".join(f"{x:5d}" for x in (record[0], *partners)))
    block = "\n".join([*moved, *conect, "END"]) + "\n"
    mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False, proximityBonding=False)
    if mol is not None and len(Chem.GetMolFrags(mol)) > 1:
        # some or all bonds are not recorded: add those that the distances show, and keep the recorded orders
        mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False, proximityBonding=True)
    if mol is None:
        raise ValueError(f"cofactor {resname}: RDKit could not read the residue")
    if all(b.GetBondTypeAsDouble() == 1 for b in mol.GetBonds()):
        log.warning("cofactor %s: no bond orders are recorded, so all bonds are written as single; "
                    "give `smiles:` next to its resname to set them", resname)
    try:
        Chem.SanitizeMol(mol, sanitizeOps=(Chem.SanitizeFlags.SANITIZE_ALL
                                           ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES))
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"cofactor {resname}: its bonds do not make a valid molecule ({exc})") from exc
    return mol


def extract_cofactor_to_sdf(
    cocrystal_pdb: Path,
    cofactor_resname: str,
    receptor_pdb: Path,
    out_sdf: Path,
    smiles: str | None = None,
) -> Path:
    """Extract `cofactor_resname` from `cocrystal_pdb`, align via CA to
    `receptor_pdb`, write result to `out_sdf` (uses PDB-as-SDF approximation
    via RDKit MolFromPDBBlock since byproducts code expects SDF input).

    Returns out_sdf path. Raises if alignment fails (<30 common CAs) or no
    cofactor atoms found.
    """
    from rdkit import Chem

    from .receptor_align import align_protein_backbone

    from ..validation.structure_io import read_as_pdb_text, require_single_model

    text = read_as_pdb_text(cocrystal_pdb)
    require_single_model(text, str(cocrystal_pdb))
    cof_lines = _read_hetatm_lines(text, cofactor_resname)
    if not cof_lines:
        raise ValueError(
            f"extract_cofactor_to_sdf: no HETATM {cofactor_resname} in {cocrystal_pdb}"
        )
    residues = {ln[21:27] for ln in cof_lines}
    if len(residues) > 1:
        # one copy per chain is common; take the first, with the protein chain it sits on
        first = cof_lines[0][21:27]
        log.warning("extract_cofactor_to_sdf: %d copies of %s in %s; using residue %s",
                    len(residues), cofactor_resname, cocrystal_pdb, first.strip())
        cof_lines = [ln for ln in cof_lines if ln[21:27] == first]
    centre = np.mean([[float(ln[i:i + 8]) for i in (30, 38, 46)] for ln in cof_lines], axis=0)
    rot, trans, rmsd = align_protein_backbone(cocrystal_pdb, receptor_pdb, near=centre)
    log.info("extract_cofactor_to_sdf: CA RMSD of the fit %.2f A", rmsd)

    # Apply transform and write a mini PDB block
    out_lines = []
    for ln in cof_lines:
        try:
            x = float(ln[30:38]); y = float(ln[38:46]); z = float(ln[46:54])
        except ValueError:
            continue
        v = rot @ np.array([x, y, z]) + trans
        padded = ln.ljust(80)
        out_lines.append(
            padded[:30] + f"{float(v[0]):>8.3f}{float(v[1]):>8.3f}{float(v[2]):>8.3f}" + padded[54:].rstrip()
        )

    mol = _cofactor_mol(cof_lines, out_lines, text, smiles, cofactor_resname)

    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(out_sdf))
    w.write(mol)
    w.close()
    log.info(
        "extract_cofactor_to_sdf(%s, %s): %d atoms aligned to %s -> %s",
        cocrystal_pdb.name, cofactor_resname, len(out_lines), receptor_pdb.name, out_sdf.name,
    )
    return out_sdf


def resolve_cofactor_yaml(
    cofactor_block: dict,
    receptor_pdb_by_state: dict[str, Path],
    out_dir: Path,
) -> dict[str, list[Path]]:
    """Convert yaml `coupled.cofactor_from_pdb: {R: {pdb, resname}, P: {...}}`
    to `byproduct_sdfs_by_state: {R: [sdf_path]}` for each state.

    Receptor frame is per-state, so each state's SDF is aligned to that
    state's receptor.
    """
    out: dict[str, list[Path]] = {}
    for state, entry in cofactor_block.items():
        receptor = receptor_pdb_by_state.get(state)
        if receptor is None:
            log.warning("resolve_cofactor_yaml: no receptor for state %s, skipping", state)
            continue
        pdb = Path(entry["pdb"])
        resname = entry["resname"]
        sdf_path = out_dir / f"cofactor_{state}_{resname}.sdf"
        # a state without its cofactor would be another reaction: do not go on without it
        extract_cofactor_to_sdf(pdb, resname, receptor, sdf_path, smiles=entry.get("smiles"))
        out[state] = [sdf_path]
    return out
