"""Receptor preparation: strip ligand / cofactor / water from a QM/MM PDB,
and convert to PDBQT via openbabel.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES, parse_pdb
from .receptor_hbond import set_hydrogen_bond_roles


def strip_to_protein(
    in_pdb: Path | str,
    out_pdb: Path | str,
    *,
    keep_extra: list[str] | None = None,
    drop_hydrogens: bool = False,
) -> Path:
    """Strip a PDB to ATOM records of standard amino acids only (plus
    optionally a `keep_extra` list of resnames such as MG / ZN / FAD).
    """
    keep = set(STANDARD_AMINO_ACIDS)
    if keep_extra:
        keep.update(keep_extra)
    in_pdb = Path(in_pdb)
    out_pdb = Path(out_pdb)
    kept_lines: list[str] = []
    from ..validation.structure_io import read_as_pdb_text

    text = read_as_pdb_text(in_pdb)
    for raw_line in text.splitlines():
        line = raw_line + "\n"
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            # We drop CONECT / TER / HEADER for safety; gnina needs
            # only ATOM/HETATM.
            continue
        resname = line[17:20].strip()
        element = line[76:78].strip().upper()
        if drop_hydrogens and element == "H":
            continue
        # name-based hydrogen guess as fallback
        if drop_hydrogens and not element:
            name = line[12:16].strip()
            if name and name[0] == "H":
                continue
        if resname in WATER_RESNAMES:
            continue
        if resname in keep:
            kept_lines.append(line)
    if not kept_lines:
        raise ValueError(f"no kept atoms after stripping {in_pdb}")
    out_pdb.write_text("".join(kept_lines) + "END\n")
    return out_pdb


def receptor_pdb_to_pdbqt(
    in_pdb: Path | str,
    out_pdbqt: Path | str,
    *,
    strip: bool = True,
    keep_resnames: list[str] | None = None,
    roles: dict[tuple[str, str, str], tuple[bool, bool]] | None = None,
) -> Path:
    """Convert receptor PDB to rigid PDBQT via openbabel (``-xr`` rigid flag).

    gnina adds no hydrogens to a PDBQT, and reads from them which atoms donate a
    hydrogen bond. Open Babel adds them (``-h``), and
    :func:`~pairzyme.docking.receptor_hbond.set_hydrogen_bond_roles` corrects
    them: standard residues follow their names (states at pH 7), and the acids of
    other molecules are ionised. Hydrogens in the file are kept. ``roles`` sets
    single atoms.

    With ``strip=True`` (default), HETATM ligand / water / unfamiliar
    residues are first removed via :func:`strip_to_protein` (= protein-only
    path). This avoids the obabel ``-xr`` atom-typing failure that produces
    a silently-empty PDBQT when uncommon HETATM elements are present
    (typical for raw AF3 / Boltz curated PDBs with cofactors).

    Pass ``keep_resnames`` (e.g. ``["MG", "FAD"]``) to retain specific
    cofactors that gnina is supposed to see as part of the receptor.
    """
    in_pdb = Path(in_pdb)
    out_pdbqt = Path(out_pdbqt)
    pdb_for_obabel = in_pdb
    tmp_path: Path | None = None
    if strip:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pdb", delete=False, dir=out_pdbqt.parent
        ) as tf:
            tmp_path = Path(tf.name)
        try:
            strip_to_protein(in_pdb, tmp_path, keep_extra=keep_resnames or [])
            pdb_for_obabel = tmp_path
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
    try:
        from .gnina import obabel

        cmd = [obabel(), str(pdb_for_obabel), "-O", str(out_pdbqt), "-xr", "-h"]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0 or not out_pdbqt.exists():
            raise RuntimeError(
                f"obabel failed: rc={proc.returncode} "
                f"stdout={proc.stdout[:300]} stderr={proc.stderr[:300]}"
            )
        pdbqt = out_pdbqt.read_text()
        if not pdbqt.strip():
            raise RuntimeError(f"obabel read no atoms from {in_pdb}")
        out_pdbqt.write_text(set_hydrogen_bond_roles(pdb_for_obabel.read_text(), pdbqt, roles))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return out_pdbqt


def estimate_box_from_ligand(in_pdb: Path | str, ligand_resname: str, *, padding: float = 6.0):
    """Centroid + half-extent box around a ligand residue in the source PDB."""
    structure = parse_pdb(in_pdb)
    coords = [
        (a.x, a.y, a.z) for a in structure.atoms if a.resname == ligand_resname and a.is_heavy
    ]
    if not coords:
        raise ValueError(f"ligand {ligand_resname!r} not found in {in_pdb}")
    xs, ys, zs = zip(*coords, strict=False)
    cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
    sx = max(xs) - min(xs) + 2 * padding
    sy = max(ys) - min(ys) + 2 * padding
    sz = max(zs) - min(zs) + 2 * padding
    return (cx, cy, cz), (sx, sy, sz)
