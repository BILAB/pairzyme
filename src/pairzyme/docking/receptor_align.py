"""Superposition of two receptors by the CA atoms of their matching chains."""

from __future__ import annotations

from pathlib import Path


def _chains(pdb_path: Path) -> dict[str, tuple[str, list[tuple[float, float, float]]]]:
    """{chain: (one-letter sequence, CA positions)} of the protein, one entry per residue."""
    from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS
    from ..validation.structure_io import read_as_pdb_text

    out: dict[str, tuple[list[str], list[tuple[float, float, float]]]] = {}
    seen = set()
    for line in read_as_pdb_text(pdb_path).splitlines():
        if line.startswith("ENDMDL"):
            break
        name = line[17:20].strip()
        if not line.startswith(("ATOM", "HETATM")) or line[12:16].strip() != "CA" or line[21:27] in seen \
                or not (line.startswith("ATOM") or name in STANDARD_AMINO_ACIDS):
            continue
        seen.add(line[21:27])
        letters, xyz = out.setdefault(line[21:22], ([], []))
        letters.append(_ONE_LETTER.get(name, "X"))
        xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return {c: ("".join(letters), xyz) for c, (letters, xyz) in out.items()}


_ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "ASH": "D", "CYS": "C", "CYX": "C", "CYM": "C",
    "GLN": "Q", "GLU": "E", "GLH": "E", "GLY": "G", "HIS": "H", "HID": "H", "HIE": "H", "HIP": "H",
    "HSD": "H", "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K", "LYN": "K", "MET": "M",
    "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
_MAX_DEVIATION_A = 3.0      # residues that deviate more after the fit moved, and do not define it


def _fit(p, q):
    import numpy as np

    p_c, q_c = p.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((p - p_c).T @ (q - q_c))
    rot = vt.T @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T)))]) @ u.T
    return rot, q_c - rot @ p_c


def _sequence_aligner():
    """A function that pairs the residues of two sequences: [(index in the first, index in the second)]."""
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner(mode="global", open_gap_score=-10, extend_gap_score=-0.5)
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.end_gap_score = 0.0

    def align(first: str, second: str) -> list[tuple[int, int]]:
        blocks = aligner.align(first, second)[0].aligned
        return [(i, j) for (a, b), (c, d) in zip(*blocks) for i, j in zip(range(a, b), range(c, d))]
    return align


_SAME_CHAIN = 0.5       # identical residues, of the shorter chain, in two structures of one protein


def frame_shift(pdb_a: Path, pdb_b: Path) -> float | None:
    """Largest median CA distance between corresponding chains of two structures as they are,
    without superposing them.

    Chains correspond by sequence, not by name, each to one other. Of equal chains the closest
    ones are paired, so a symmetric oligomer whose chains are named in another order is in the same
    frame, and one with a displaced subunit is not. A chain without a counterpart is not compared.
    None if the structures have no protein residues to compare.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    align = _sequence_aligner()
    first, second = list(_chains(Path(pdb_a)).values()), list(_chains(Path(pdb_b)).values())
    if not first or not second:
        return None
    identity, shift = np.zeros((len(first), len(second))), np.zeros((len(first), len(second)))
    for i, (seq_a, xyz_a) in enumerate(first):
        for j, (seq_b, xyz_b) in enumerate(second):
            pairs = align(seq_a, seq_b)
            if pairs:
                p, q = np.array([xyz_a[k] for k, _ in pairs]), np.array([xyz_b[k] for _, k in pairs])
                identity[i, j] = sum(seq_a[k] == seq_b[m] for k, m in pairs) / min(len(seq_a), len(seq_b))
                shift[i, j] = np.median(np.linalg.norm(p - q, axis=1))
    if not identity.any():
        return None
    # a paralogous subunit is less similar than the counterpart; a homologue may be the only counterpart
    counterpart = 0.9 * np.maximum(identity.max(axis=1, keepdims=True), identity.max(axis=0, keepdims=True))
    same = identity >= np.maximum(counterpart, min(_SAME_CHAIN, 0.9 * identity.max()))
    rows, columns = linear_sum_assignment(np.where(same, shift, 1e6))
    return float(max(shift[i, j] for i, j in zip(rows, columns) if same[i, j]))


def align_protein_backbone(mobile_pdb: Path, anchor_pdb: Path, *, near=None):
    """Rigid fit of ``mobile_pdb``'s CA atoms onto ``anchor_pdb``'s.

    Returns ``(rotation_3x3, translation_3, ca_rmsd)``. Residues are paired by
    sequence alignment, so missing residues, other numbering and homologues are
    allowed. Of all pairs of chains the one with the most residues that fit is
    used, and residues that deviate by more than 3 A are left out of the fit.
    ``near`` (a point in ``mobile_pdb``) prefers the chain that is closest to it.

    In a homo-oligomer several chains of the anchor fit equally well. The one
    that also brings the other chains onto each other is used, then the one with
    the same chain ID.
    """
    import numpy as np

    align = _sequence_aligner()
    mobile, anchor = _chains(Path(mobile_pdb)), _chains(Path(anchor_pdb))
    every_m = np.array([p for _, xyz in mobile.values() for p in xyz]).reshape(-1, 3)
    every_a = np.array([p for _, xyz in anchor.values() for p in xyz]).reshape(-1, 3)
    if near is not None and mobile:
        first = min(mobile, key=lambda c: np.linalg.norm(np.array(mobile[c][1]) - np.asarray(near), axis=1).min())
        mobile = {first: mobile[first]}
    best, longest = None, 0
    for name_m, (seq_m, xyz_m) in mobile.items():
        for name_a, (seq_a, xyz_a) in anchor.items():
            pairs = align(seq_m, seq_a)
            longest = max(longest, len(pairs))
            if len(pairs) < 30:
                continue
            p, q = np.array([xyz_m[i] for i, _ in pairs]), np.array([xyz_a[j] for _, j in pairs])
            keep = np.ones(len(pairs), dtype=bool)
            for _ in range(20):
                rot, trans = _fit(p[keep], q[keep])
                deviation = np.linalg.norm(p @ rot.T + trans - q, axis=1)
                # start from the better half and grow, so that a moved domain does not pull the fit
                new = deviation < max(_MAX_DEVIATION_A, float(np.median(deviation)))
                if (new == keep).all():
                    break
                keep = new
            fitted = deviation < _MAX_DEVIATION_A
            if fitted.sum() >= 30:
                rot, trans = _fit(p[fitted], q[fitted])
                rmsd = float(np.sqrt(((p[fitted] @ rot.T + trans - q[fitted]) ** 2).sum(1).mean()))
                moved = every_m @ rot.T + trans
                covered = sum(int(np.linalg.norm(every_a - x, axis=1).min() < _MAX_DEVIATION_A) for x in moved)
                rank = (int(fitted.sum()), covered, name_m == name_a)
                if best is None or rank > best[0]:
                    best = (rank, rot, trans, rmsd)
    if best is None:
        raise ValueError(
            f"align_protein_backbone: {Path(mobile_pdb).name} and {Path(anchor_pdb).name} have no 30 residues "
            f"in common that superpose within {_MAX_DEVIATION_A} A (longest sequence alignment: {longest})")
    return best[1], best[2], best[3]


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
