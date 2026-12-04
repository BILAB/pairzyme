"""State-specific receptor alignment helpers.

The MVP of coupled-multistate docking (plan/coupled_dock_v3.md §1) ships
with ``--shared-receptor`` as the default, so these two helpers are not on
the critical path for the bezA / CqsB1 / CqsB2 / CqsB4 smoke gate.

The full implementation is post-MVP (v3.1 / Step 8) and uses biopython
``Bio.PDB.Superimposer().set_atoms(fixed=anchor_CAs, moving=mobile_CAs)``
with CA pairing by ``(chain_id, resseq, icode)``. For now both functions
raise ``NotImplementedError`` so the public API surface is complete and
``cli.py`` can refuse ``--state-specific-receptor`` with a clean message.
"""

from __future__ import annotations

from pathlib import Path


def _read_ca_xyz(pdb_path: Path) -> list[tuple[float, float, float]]:
    """Heavy-atom xyz list for CA atoms in protein file order."""
    out: list[tuple[float, float, float]] = []
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        try:
            out.append(
                (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            )
        except ValueError:
            continue
    return out


def align_protein_backbone(
    mobile_pdb: Path,
    anchor_pdb: Path,
):
    """Rigid Kabsch alignment of ``mobile_pdb``'s CA backbone onto ``anchor_pdb``'s.

    Returns ``(rotation_3x3, translation_3, ca_rmsd)``. Pairs by sequential
    CA order (= N-th CA of mobile to N-th CA of anchor); for the AF3
    multi-sample case this is correct because all samples share the same
    sequence. Min(len, len) atoms used.

    Numpy-based SVD; biopython is not strictly required for the AF3
    multi-sample alignment because the sequences match (= no chain or
    residue gap handling needed). For homologue alignment with sequence
    gaps, use the biopython ``Superimposer`` route from Council Skeptic S8.
    """
    import numpy as np

    mobile = _read_ca_xyz(mobile_pdb)
    anchor = _read_ca_xyz(anchor_pdb)
    n = min(len(mobile), len(anchor))
    if n < 30:
        raise ValueError(
            f"align_protein_backbone: only {n} CA atoms common; need ≥ 30 "
            "for reliable Kabsch alignment"
        )
    p = np.asarray(mobile[:n], dtype=float)
    q = np.asarray(anchor[:n], dtype=float)
    p_c = p.mean(axis=0)
    q_c = q.mean(axis=0)
    h = (p - p_c).T @ (q - q_c)
    u, _, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    trans = q_c - rot @ p_c
    residual = float(np.sqrt(((p @ rot.T + trans - q) ** 2).sum() / n))
    return rot, trans, residual


def apply_transform_to_pdb(
    pdb_in: Path,
    rotation,
    translation,
    pdb_out: Path,
) -> Path:
    """Apply a rigid (R, t) transform to every ATOM/HETATM record."""
    import numpy as np

    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    out_lines: list[str] = []
    for line in pdb_in.read_text().splitlines(keepends=True):
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            out_lines.append(line)
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            out_lines.append(line)
            continue
        v = rotation @ np.array([x, y, z]) + translation
        padded = line.ljust(80)
        out_lines.append(
            padded[:30]
            + f"{float(v[0]):>8.3f}{float(v[1]):>8.3f}{float(v[2]):>8.3f}"
            + padded[54:].rstrip("\n")
            + "\n"
        )
    pdb_out.write_text("".join(out_lines))
    return pdb_out
