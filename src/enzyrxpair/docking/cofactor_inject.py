"""Variant C wire-up (2026-05-12) — extract cofactor from co-crystal PDB,
align to receptor frame, return SDF for use as byproducts.

User-facing yaml schema (proposed):

    coupled:
      cofactor_from_pdb:
        R:
          pdb: bench_30/pdbs/1ZB6.pdb
          resname: DIN          # cofactor resname in co-crystal
        P:
          pdb: bench_30/pdbs/1ZCW.pdb
          resname: DIN

At run_coupled time, for each state, this helper:
1. Reads co-crystal protein CA atoms + cofactor HETATM
2. Reads the per-state receptor protein CA atoms
3. Computes Kabsch alignment co-crystal→receptor on CA backbone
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


def _read_ca(pdb_path: Path) -> list[tuple[float, float, float]]:
    out = []
    for ln in Path(pdb_path).read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        if ln[12:16].strip() != "CA":
            continue
        try:
            out.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
        except ValueError:
            continue
    return out


def _read_hetatm_lines(pdb_path: Path, resname: str) -> list[str]:
    out = []
    for ln in Path(pdb_path).read_text().splitlines():
        if not ln.startswith("HETATM"):
            continue
        if ln[17:20].strip() != resname:
            continue
        out.append(ln)
    return out


def _kabsch(P: np.ndarray, Q: np.ndarray):
    """Compute rigid transform mapping P -> Q (atom-by-atom pair)."""
    n = min(len(P), len(Q))
    P = np.asarray(P[:n]); Q = np.asarray(Q[:n])
    p_c = P.mean(0); q_c = Q.mean(0)
    h = (P - p_c).T @ (Q - q_c)
    u, _, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    trans = q_c - rot @ p_c
    return rot, trans


def extract_cofactor_to_sdf(
    cocrystal_pdb: Path,
    cofactor_resname: str,
    receptor_pdb: Path,
    out_sdf: Path,
) -> Path:
    """Extract `cofactor_resname` from `cocrystal_pdb`, align via CA to
    `receptor_pdb`, write result to `out_sdf` (uses PDB-as-SDF approximation
    via RDKit MolFromPDBBlock since byproducts code expects SDF input).

    Returns out_sdf path. Raises if alignment fails (<30 common CAs) or no
    cofactor atoms found.
    """
    from rdkit import Chem

    cocrystal_ca = _read_ca(cocrystal_pdb)
    receptor_ca = _read_ca(receptor_pdb)
    if len(cocrystal_ca) < 30 or len(receptor_ca) < 30:
        raise ValueError(
            f"extract_cofactor_to_sdf: too few CA atoms (co-crystal "
            f"{len(cocrystal_ca)}, receptor {len(receptor_ca)})"
        )
    rot, trans = _kabsch(np.asarray(cocrystal_ca), np.asarray(receptor_ca))

    cof_lines = _read_hetatm_lines(cocrystal_pdb, cofactor_resname)
    if not cof_lines:
        raise ValueError(
            f"extract_cofactor_to_sdf: no HETATM {cofactor_resname} in {cocrystal_pdb}"
        )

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

    mini_pdb = "\n".join(out_lines) + "\nEND\n"
    mol = Chem.MolFromPDBBlock(mini_pdb, sanitize=False, removeHs=False, proximityBonding=True)
    if mol is None:
        raise ValueError("extract_cofactor_to_sdf: RDKit could not parse cofactor PDB block")
    try:
        Chem.SanitizeMol(
            mol,
            sanitizeOps=(Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES),
        )
    except Exception:
        pass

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
        try:
            extract_cofactor_to_sdf(pdb, resname, receptor, sdf_path)
            out[state] = [sdf_path]
        except Exception as exc:
            log.warning(
                "resolve_cofactor_yaml: cofactor extract failed for state %s: %s", state, exc
            )
    return out
