"""Export native R/P endpoints, transforming every P atom into R's frame.

Only P coordinate columns change. Native components, atom identities and
connection records remain intact. A separate common-R-topology diagnostic is
emitted only when every native atom has a unique exact R/P identity match.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from .enumerate import PoseRecord, _atom_key, _corresponding_keys, _identity_atoms


DIAGNOSTIC_FILES = ("R_diagnostic.pdb", "P_diagnostic.pdb", "common_topology_diagnostic.json")


def _rewrite_xyz(line: str, x: float, y: float, z: float) -> str:
    xyz = f"{x:8.3f}{y:8.3f}{z:8.3f}"
    if len(xyz) != 24:
        raise ValueError("pair emit: transformed coordinates exceed PDB field width")
    return line[:30] + xyz + line[54:]


def _is_atom(line: str) -> bool:
    return line.startswith(("ATOM  ", "HETATM"))


def _write_diagnostic(r_bytes: bytes, transformed_p: bytes, out_dir: Path) -> None:
    """Use R records plus identity-mapped P coordinates, solely for diagnostics."""
    # Retain old attempts, but never leave their filenames current after a
    # failed correspondence. Native endpoints are outside this archive set.
    stale = [out_dir / name for name in DIAGNOSTIC_FILES if (out_dir / name).exists()]
    if stale:
        archive = Path(tempfile.mkdtemp(prefix="diagnostic_previous_", dir=out_dir))
        for path in stale:
            path.rename(archive / path.name)
    meta = {
        "kind": "common_R_topology_geometry_only",
        "status": "not_emitted",
        "accepted_for_md": False,
        "product_chemistry": {"status": "unassessed", "accepted_for_md": False},
        "identity_method": "exact_unique_chain_residue_insertion_atom_altloc_element_isotope",
    }
    try:
        r_lines = r_bytes.decode().splitlines(keepends=True)
        r_atoms = _identity_atoms(r_lines)
        p_atoms = _identity_atoms(transformed_p.decode().splitlines())
        keys = _corresponding_keys(r_atoms, p_atoms)
        diagnostic_p = "".join(
            _rewrite_xyz(line, *p_atoms[_atom_key(line)][1]) if _is_atom(line) else line
            for line in r_lines
        ).encode()
    except (ValueError, UnicodeError) as exc:
        meta["reason"] = str(exc)
    else:
        r_path, p_path = (out_dir / name for name in DIAGNOSTIC_FILES[:2])
        r_path.write_bytes(r_bytes)
        p_path.write_bytes(diagnostic_p)
        meta.update(status="emitted", r_pdb=str(r_path), p_pdb=str(p_path), n_atoms=len(keys))
        meta["reason"] = "R atom/connectivity records with corresponding transformed native P coordinates; chemistry unassessed"
    (out_dir / DIAGNOSTIC_FILES[2]).write_text(json.dumps(meta, indent=2))


def write_pair(
    r: PoseRecord,
    p: PoseRecord,
    *,
    rotation: np.ndarray,
    translation: np.ndarray,
    out_dir: Path,
    ligand_chain: str = "X",
) -> tuple[Path, Path]:
    """Write native ``out_dir/{R,P}.pdb`` and return their paths.

    R is preserved byte-for-byte. Every P ATOM/HETATM coordinate, including
    protein, cofactors and hydrogens, becomes ``rotation @ xyz + translation``.
    All other P text is preserved, including CONECT/LINK/SSBOND and native
    element/charge fields. R/P need not share identities, order or atom counts.

    ``ligand_chain`` is retained for caller compatibility; it does not restrict
    the native export. A separate ``{R,P}_diagnostic.pdb`` pair uses R records
    only after complete exact unique correspondence, including hydrogens.
    ``common_topology_diagnostic.json`` records emission/omission and its reason.
    Diagnostics do not assess product chemistry or infer bonds, and are never
    accepted for MD. Source files are never replaced.
    """
    r_path = out_dir / "R.pdb"
    p_path = out_dir / "P.pdb"
    sources = {r.complex_pdb.resolve(), p.complex_pdb.resolve()}
    if any(dest.resolve() in sources for dest in (r_path, p_path, *(out_dir / n for n in DIAGNOSTIC_FILES))):
        raise ValueError("pair emit: output would overwrite a source PDB")
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    if (rotation.shape != (3, 3) or translation.shape != (3,)
            or not np.isfinite(rotation).all() or not np.isfinite(translation).all()):
        raise ValueError("pair emit: expected finite (3, 3) rotation and (3,) translation")

    r_bytes = r.complex_pdb.read_bytes()
    p_out: list[str] = []
    for row, line in enumerate(p.complex_pdb.read_bytes().decode().splitlines(keepends=True), 1):
        if _is_atom(line):
            try:
                xyz = np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
            except ValueError as exc:
                raise ValueError(f"pair emit: invalid P coordinates at row {row}") from exc
            transformed = rotation @ xyz + translation
            if not np.isfinite(xyz).all() or not np.isfinite(transformed).all():
                raise ValueError(f"pair emit: nonfinite P coordinates at row {row}")
            line = _rewrite_xyz(line, *transformed)
        p_out.append(line)

    out_dir.mkdir(parents=True, exist_ok=True)
    r_path.write_bytes(r_bytes)
    transformed_p = "".join(p_out).encode()
    p_path.write_bytes(transformed_p)
    _write_diagnostic(r_bytes, transformed_p, out_dir)
    return r_path, p_path
