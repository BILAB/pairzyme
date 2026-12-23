"""Pose-pool enumeration for cross-product R/P pair selection.

The orchestrator (cli.py ``pair_search``) lays out docked complexes under
``<out_dir>/docked/<predictor>/recv<NN>/<state>/<strategy>/complex_top{NN}.pdb``
together with the matching receptor file. :func:`iter_pose_pool` walks that
tree and yields a :class:`PoseRecord` for each complex. Scoring reads verified
PDB identities; cached coordinate row order is not an atom correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..validation.structure_io import decode_pdb_number


@dataclass
class PoseRecord:
    """A single docked complex from one (predictor, receptor, state, strategy, pose_idx) tuple.

    Attributes
    ----------
    complex_pdb
        Path to the docked complex PDB (protein + cofactor + ligand on chain X).
    receptor_pdb
        Path to the matching receptor-only PDB for this state. Used by
        :func:`pairzyme.docking.receptor_align.align_protein_backbone` to
        bring a P pose into an R pose's frame for RMSD evaluation.
    state
        ``"R"`` or ``"P"``.
    predictor
        ``"af3"`` or ``"boltz2"``.
    receptor_idx
        Sample index within the predictor (0..N-1).
    strategy
        Reactive-dock strategy that produced this pose (``"multiseed"`` or
        ``"tether"``). Multiple strategies pool into one R-side / P-side pool.
    pose_idx
        Rank within (receptor, state, strategy). 1-indexed.
    ligand_xyz
        ``(n_heavy, 3)`` ndarray of ligand heavy-atom coordinates in PDB file
        order on ``ligand_chain``. Retained for caller compatibility; scoring
        obtains coordinates with identities from the source PDB.
    """

    complex_pdb: Path
    receptor_pdb: Path
    state: str
    predictor: str
    receptor_idx: int
    strategy: str
    pose_idx: int
    ligand_xyz: np.ndarray = field(repr=False)
    ligand_chain: str = "X"


# Residue names, formal charges and bonds describe the reaction state, not
# atom identity. D/T remain distinct from H (and from each other).
AtomKey = tuple[str, str, str, str, str, str]


def _atom_key(line: str) -> AtomKey:
    name, residue, element = line[12:16].strip(), line[22:26].strip(), line[76:78].strip().upper()
    if not name or not residue or not element or not element.isalpha():
        raise ValueError("atom correspondence: missing/invalid atom name, residue or element/isotope")
    try:
        residue = str(decode_pdb_number(line[22:26]))
    except ValueError as exc:
        raise ValueError("atom correspondence: invalid residue number") from exc
    return line[21:22], residue, line[26:27], name, line[16:17], element


def _identity_atoms(
    lines: Iterable[str], *, chain: str | None = None,
    heavy_only: bool = False, ca_only: bool = False,
) -> dict[AtomKey, tuple[str, np.ndarray]]:
    """Read unique exact PDB identities and finite coordinates, never infer them."""
    atoms: dict[AtomKey, tuple[str, np.ndarray]] = {}
    for line in lines:
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if chain is not None and line[21:22] != chain:
            continue
        if ca_only and not (line.startswith("ATOM  ") and line[12:16].strip() == "CA"):
            continue
        key = _atom_key(line)
        if heavy_only and key[-1] in {"H", "D", "T"}:
            continue
        if key in atoms:
            raise ValueError(f"atom correspondence: duplicated/ambiguous identity {key!r}")
        try:
            xyz = np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
        except ValueError as exc:
            raise ValueError(f"atom correspondence: invalid coordinates for {key!r}") from exc
        if not np.isfinite(xyz).all():
            raise ValueError(f"atom correspondence: nonfinite coordinates for {key!r}")
        atoms[key] = line, xyz
    return atoms


def _corresponding_keys(r_atoms: dict, p_atoms: dict) -> list[AtomKey]:
    if not r_atoms or not p_atoms:
        raise ValueError("atom correspondence: no atoms for a complete R/P correspondence")
    if len(r_atoms) != len(p_atoms):
        raise ValueError(
            f"atom correspondence: atom-count mismatch (R={len(r_atoms)}, P={len(p_atoms)}); "
            "atom-count-changing states require complete authoritative correspondence; no subset is scored/projected"
        )
    missing, extra = r_atoms.keys() - p_atoms.keys(), p_atoms.keys() - r_atoms.keys()
    if missing or extra:
        raise ValueError(
            "atom correspondence: missing or element/isotope-incompatible identities; "
            f"R-only={sorted(missing)!r}, P-only={sorted(extra)!r}"
        )
    return list(r_atoms)


def _read_heavy_ligand_xyz(
    complex_pdb: Path, ligand_chain: str = "X"
) -> np.ndarray:
    """Heavy-atom xyz (n, 3) for ATOM/HETATM records on ``ligand_chain``."""
    atoms = _identity_atoms(complex_pdb.read_text().splitlines(), chain=ligand_chain, heavy_only=True)
    return np.asarray([xyz for _line, xyz in atoms.values()], dtype=float).reshape(-1, 3)


def iter_pose_pool(
    docked_dir: Path,
    state: str,
    *,
    ligand_chain: str = "X",
) -> Iterator[PoseRecord]:
    """Yield :class:`PoseRecord` instances under ``<docked_dir>/<predictor>/recv*/<state>/<strategy>/``.

    Layout::

        docked_dir/
            af3/                       (or boltz2/, or both pooled)
                recv00/
                    R/
                        multiseed/
                            complex_top01.pdb
                            complex_top02.pdb
                            ...
                            receptor.pdb
                        tether/
                            ...
                    P/
                        ...
                recv01/
                ...

    ``state`` filters to one side (``"R"`` or ``"P"``). The receptor PDB is
    expected as ``<strategy>/receptor.pdb`` alongside the docked complexes.
    """
    if not docked_dir.exists():
        return
    for predictor_dir in sorted(p for p in docked_dir.iterdir() if p.is_dir()):
        predictor = predictor_dir.name
        for recv_dir in sorted(p for p in predictor_dir.iterdir() if p.is_dir()):
            try:
                receptor_idx = int(recv_dir.name.lstrip("recv"))
            except ValueError:
                continue
            state_dir = recv_dir / state
            if not state_dir.is_dir():
                continue
            for strategy_dir in sorted(s for s in state_dir.iterdir() if s.is_dir()):
                strategy = strategy_dir.name
                receptor_pdb = strategy_dir / "receptor.pdb"
                if not receptor_pdb.exists():
                    continue
                for complex_pdb in sorted(strategy_dir.glob("complex_top*.pdb")):
                    stem = complex_pdb.stem  # complex_top07
                    try:
                        pose_idx = int(stem.split("top")[-1])
                    except ValueError:
                        continue
                    xyz = _read_heavy_ligand_xyz(complex_pdb, ligand_chain)
                    if xyz.size == 0:
                        continue
                    yield PoseRecord(
                        complex_pdb=complex_pdb,
                        receptor_pdb=receptor_pdb,
                        state=state,
                        predictor=predictor,
                        receptor_idx=receptor_idx,
                        strategy=strategy,
                        pose_idx=pose_idx,
                        ligand_xyz=xyz,
                        ligand_chain=ligand_chain,
                    )
