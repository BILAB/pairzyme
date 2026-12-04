"""Patch the MG atom in an AF3 receptor PDB using a homologue PDB.

Align homologue protein backbone CA atoms to the AF3 receptor's CA atoms
(rigid Kabsch), apply the same transform to the homologue MG coords, and
overwrite the AF3 receptor's MG atom with the transformed coords.

Usage:
    python patch_mg_from_homologue.py <af3_receptor.pdb> <homologue.pdb> <out.pdb>
"""

import sys
from pathlib import Path

import numpy as np


def _read_ca_xyz(pdb: Path) -> list[tuple[float, float, float]]:
    """Ordered list of CA xyz (file order). Pairing by N-th CA assumes the same
    residue sequence; we Kabsch over min(len, len) common atoms."""
    out: list[tuple[float, float, float]] = []
    for line in pdb.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        try:
            out.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    return out


def _read_mg_xyz(pdb: Path) -> tuple[float, float, float] | None:
    """First MG atom xyz in the PDB."""
    for line in pdb.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if line[17:20].strip() != "MG":
            continue
        try:
            return (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
    return None


def kabsch(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid Kabsch: returns (rotation, translation) sending p onto q."""
    p_c = p.mean(axis=0)
    q_c = q.mean(axis=0)
    h = (p - p_c).T @ (q - q_c)
    u, _, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    trans = q_c - rot @ p_c
    return rot, trans


def main(af3_pdb: Path, homologue_pdb: Path, out_pdb: Path) -> None:
    af3_ca = _read_ca_xyz(af3_pdb)
    homo_ca = _read_ca_xyz(homologue_pdb)
    # Pair by index (= sequential CA order). Take the longer one's prefix /
    # suffix? For bezA: QMMM has 1 extra N-terminal residue, so QMMM[1:] ↔ AF3[0:].
    # We try both alignments (offset 0, +1, -1) and pick the lowest residual.
    best_residual = float("inf")
    best_p, best_q = None, None
    for shift in (-2, -1, 0, 1, 2):
        if shift >= 0:
            p_list = homo_ca[shift:]
            q_list = af3_ca
        else:
            p_list = homo_ca
            q_list = af3_ca[-shift:]
        n = min(len(p_list), len(q_list))
        if n < 50:
            continue
        p = np.array(p_list[:n])
        q = np.array(q_list[:n])
        p_c = p.mean(axis=0); q_c = q.mean(axis=0)
        h = (p - p_c).T @ (q - q_c)
        u, _, vt = np.linalg.svd(h)
        d = float(np.sign(np.linalg.det(vt.T @ u.T)))
        rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        residual = float(np.sqrt(((p - p_c) @ rot.T - (q - q_c)).reshape(-1) @ ((p - p_c) @ rot.T - (q - q_c)).reshape(-1) / n))
        if residual < best_residual:
            best_residual = residual
            best_p, best_q = p, q
            best_shift = shift
    if best_p is None:
        print("ERROR: could not align (too few CA pairs)")
        sys.exit(1)
    print(f"best CA shift={best_shift}, n={len(best_p)}, pre-fit RMSD = {best_residual:.3f} Å")
    p, q = best_p, best_q
    rot, trans = kabsch(p, q)
    ca_residual = float(np.sqrt(((p @ rot.T + trans - q) ** 2).sum() / len(p)))
    print(f"CA align: {len(p)} pairs, post-fit RMSD = {ca_residual:.3f} Å")

    homo_mg = _read_mg_xyz(homologue_pdb)
    if homo_mg is None:
        print("ERROR: no MG atom in homologue PDB")
        sys.exit(1)
    new_mg = rot @ np.array(homo_mg) + trans
    print(f"  homologue MG: {homo_mg}")
    print(f"  transformed MG (AF3 frame): {tuple(new_mg)}")

    af3_mg = _read_mg_xyz(af3_pdb)
    if af3_mg is None:
        print("WARNING: no MG atom in AF3 PDB; appending instead of overwriting")
    else:
        print(f"  original AF3 MG: {af3_mg}")
        print(f"  shift: {np.linalg.norm(new_mg - np.array(af3_mg)):.3f} Å")

    out_lines: list[str] = []
    replaced = False
    for line in af3_pdb.read_text().splitlines(keepends=True):
        if line.startswith(("ATOM", "HETATM")) and line[17:20].strip() == "MG" and not replaced:
            x, y, z = new_mg
            padded = line.ljust(80)
            new = padded[:30] + f"{x:>8.3f}{y:>8.3f}{z:>8.3f}" + padded[54:]
            out_lines.append(new.rstrip() + "\n")
            replaced = True
        else:
            out_lines.append(line)
    if not replaced and af3_mg is None:
        x, y, z = new_mg
        out_lines.append(
            f"HETATM 9999 MG    MG  X   1    {x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          MG\n"
        )
    Path(out_pdb).write_text("".join(out_lines))
    print(f"wrote {out_pdb}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
