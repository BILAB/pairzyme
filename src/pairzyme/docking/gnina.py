"""Subprocess wrapper around the `gnina` binary.

Default mode: CPU, no CNN scoring. Caller supplies receptor PDBQT, ligand
PDBQT, box (center + size), and gets back a list of GninaPose objects parsed
from the output PDBQT.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..defaults import (
    DEFAULT_GNINA_CNN_SCORING,
    DEFAULT_GNINA_EXHAUSTIVENESS,
    DEFAULT_GNINA_NUM_MODES,
)


GNINA_BINARY = "gnina"


def obabel() -> str:
    """Path of Open Babel, which converts receptors and poses."""
    path = shutil.which("obabel")
    if path is None:
        raise RuntimeError("Open Babel (obabel) is not on PATH; install it with "
                           "`conda install -c conda-forge openbabel`")
    return path


@dataclass(frozen=True)
class GninaPose:
    rank: int
    affinity: float  # kcal/mol
    cnn_score: float | None
    cnn_affinity: float | None
    pdbqt_block: str


def _format_box(center: tuple[float, float, float], size: tuple[float, float, float]) -> list[str]:
    cx, cy, cz = center
    sx, sy, sz = size
    return [
        f"--center_x={cx:.3f}",
        f"--center_y={cy:.3f}",
        f"--center_z={cz:.3f}",
        f"--size_x={sx:.3f}",
        f"--size_y={sy:.3f}",
        f"--size_z={sz:.3f}",
    ]


def run_gnina(
    receptor_pdbqt: Path | str,
    ligand_pdbqt: Path | str,
    out_pdbqt: Path | str,
    *,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    num_modes: int = DEFAULT_GNINA_NUM_MODES,
    exhaustiveness: int = DEFAULT_GNINA_EXHAUSTIVENESS,
    cnn_scoring: str = DEFAULT_GNINA_CNN_SCORING,
    cpu: int = 8,
    seed: int = 42,
    minimize: bool = False,
    score_only: bool = False,
    minimize_iters: int | None = None,
    extra_args: list[str] | None = None,
    timeout: int = 1800,
) -> Path:
    """Invoke gnina and return the path of the output PDBQT.

    Modes (mutually exclusive when both set, ``score_only`` takes precedence):

    - ``minimize=True``: gnina ``--minimize`` (Vina local minimization only,
      no global search). ``--num_modes`` / ``--exhaustiveness`` are still
      forwarded but gnina ignores them in minimize mode.
    - ``score_only=True``: gnina ``--score_only`` (single-point scoring of
      the input ligand pose, no minimization, no search).
    - ``minimize_iters``: when set, appended as ``--minimize_iters=N`` —
      controls the steepest-descent step count that runs BEFORE the BFGS
      pass (gnina default is rotor-count-adaptive auto-scaling, NOT
      "0 SD steps + BFGS only"; see plan/coupled_dock_v3.md §1.5).

    Raises RuntimeError if gnina is missing or returns non-zero.
    """
    if shutil.which(GNINA_BINARY) is None:
        raise RuntimeError(f"{GNINA_BINARY!r} binary not found in PATH")
    out_pdbqt = Path(out_pdbqt)
    cmd: list[str] = [
        GNINA_BINARY,
        "-r",
        str(receptor_pdbqt),
        "-l",
        str(ligand_pdbqt),
        "-o",
        str(out_pdbqt),
        f"--num_modes={num_modes}",
        f"--exhaustiveness={exhaustiveness}",
        f"--cnn_scoring={cnn_scoring}",
        f"--cpu={cpu}",
        f"--seed={seed}",
        *_format_box(center, size),
    ]
    if score_only:
        cmd.append("--score_only")
    elif minimize:
        cmd.append("--minimize")
    if minimize_iters is not None:
        cmd.append(f"--minimize_iters={int(minimize_iters)}")
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"gnina failed (rc={proc.returncode}): "
            f"stderr={proc.stderr[-400:]}"
        )
    if not out_pdbqt.exists() or out_pdbqt.stat().st_size == 0:
        # gnina exits 0 when it cannot write a format (Open Babel plugins not found)
        raise RuntimeError(f"gnina wrote no pose to {out_pdbqt}: {proc.stderr.strip()[-400:] or 'no message'}")
    return out_pdbqt


_AFFINITY_RE = re.compile(r"REMARK\s+(?:VINA RESULT|minimizedAffinity)\s*[:=]?\s*([-\d.]+)")
_CNN_SCORE_RE = re.compile(r"REMARK\s+CNNscore\s*[:=]?\s*([-\d.]+)")
_CNN_AFFIN_RE = re.compile(r"REMARK\s+CNNaffinity\s*[:=]?\s*([-\d.]+)")


def parse_gnina_pdbqt(path: Path | str) -> list[GninaPose]:
    """Split a gnina-output PDBQT into per-pose blocks and pull the score
    REMARK lines.
    """
    text = Path(path).read_text()
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("MODEL"):
            current = [line]
        elif line.startswith("ENDMDL"):
            current.append(line)
            blocks.append("\n".join(current))
            current = []
        else:
            if current:
                current.append(line)
    poses: list[GninaPose] = []
    for rank, block in enumerate(blocks, start=1):
        aff_m = _AFFINITY_RE.search(block)
        cnn_m = _CNN_SCORE_RE.search(block)
        cna_m = _CNN_AFFIN_RE.search(block)
        aff_value = float(aff_m.group(1)) if aff_m else float("nan")
        poses.append(
            GninaPose(
                rank=rank,
                affinity=aff_value,
                cnn_score=float(cnn_m.group(1)) if cnn_m else None,
                cnn_affinity=float(cna_m.group(1)) if cna_m else None,
                pdbqt_block=block,
            )
        )
    return poses
