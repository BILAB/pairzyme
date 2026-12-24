"""An attractive potential at the reacting atom of the receptor (``--reactive-dock gauss``).

The seed state is docked with a Gaussian well, V(r) = -depth * exp(-|r - centre|^2 / (2 sigma^2)),
written as an AutoDock 4 ``.map`` file and given to gnina with ``--user_grid``. The well acts on
every atom of the ligand, not only on the one that reacts, so check the distance of the
reacting atoms afterwards.

- AutoDock 4 map format: https://autodock.scripps.edu/wp-content/uploads/sites/56/2021/10/AutoDock4.2.6_UserGuide.pdf
- gnina ``--user_grid``: https://github.com/gnina/gnina/blob/master/src/lib/user_grid.cpp
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_BIAS_WELL_DEPTH = 0.5     # kcal/mol, the depth of the well (--gauss-strength)


@dataclass(frozen=True)
class BiasGridSpec:
    """The YAML block ``coupled.bias_grid``."""

    enabled: bool
    target_atom_name: str
    target_resname: str
    target_residue: str | None
    well_depth: float
    sigma_aa: float
    spacing_aa: float
    user_grid_lambda: float

    @classmethod
    def from_yaml(cls, block: dict | None) -> "BiasGridSpec | None":
        """Parse the yaml block. Returns ``None`` when the block is missing
        or ``enabled: false`` so callers can no-op."""
        if not block or not block.get("enabled", True):
            return None
        known = set(cls.__dataclass_fields__)
        if set(block) - known:
            raise ValueError(f"unknown coupled.bias_grid keys: {sorted(set(block) - known)}")
        try:
            return cls(
                enabled=True,
                target_atom_name=str(block["target_atom_name"]),
                target_resname=str(block["target_resname"]),
                target_residue=str(block["target_residue"]) if block.get("target_residue") is not None else None,
                well_depth=-abs(float(block.get("well_depth", DEFAULT_BIAS_WELL_DEPTH))),
                sigma_aa=float(block.get("sigma_aa", 1.5)),
                spacing_aa=float(block.get("spacing_aa", 0.5)),
                user_grid_lambda=float(block.get("user_grid_lambda", 0.5)),
            )
        except KeyError as exc:
            raise ValueError(
                f"coupled.bias_grid: missing required key {exc!s} "
                f"(need target_atom_name + target_resname)"
            )


def _even_n_elements(extent_aa: float, spacing_aa: float) -> int:
    """Number of grid INTERVALS along an axis (must be even per AutoDock
    convention). Number of grid POINTS is NELEMENTS + 1."""
    n = max(2, int(math.ceil(extent_aa / spacing_aa)))
    if n % 2:
        n += 1
    return n


def write_gaussian_map(
    out_path: Path,
    *,
    well_depth: float,
    sigma_aa: float,
    center_xyz: tuple[float, float, float],
    pocket_center: tuple[float, float, float],
    pocket_size: tuple[float, float, float],
    spacing_aa: float = 0.5,
    macromolecule: str = "receptor.pdbqt",
    gpf_label: str = "bias.gpf",
) -> Path:
    """Write an AutoDock 4 ``.map`` file containing an attractive Gaussian
    well centred at ``center_xyz``.

    The grid spans the pocket bounding box (``pocket_center`` ± ``pocket_size``/2).
    Each point r holds V(r) = ``well_depth`` · exp(-‖r-center_xyz‖² / (2σ²)).

    Parameters
    ----------
    out_path
        Destination ``.map`` path (parent dirs auto-created).
    well_depth
        Depth of the Gaussian well at ``center_xyz`` (kcal/mol). Negative
        values are attractive; positive values repulsive.
    sigma_aa
        Std deviation of the Gaussian (Å).
    center_xyz
        Cofactor reactive-atom xyz (the well centre).
    pocket_center, pocket_size
        Grid bounding box defined the same way as gnina's docking box.
    spacing_aa
        Grid spacing (Å). AutoDock convention is 0.375; we default to 0.5
        because a Gaussian well does not need sub-bond resolution.
    macromolecule, gpf_label
        Strings only used to fill the AutoDock ``.map`` header — gnina
        does not parse them. Defaults are fine for our use case.

    Returns
    -------
    Path
        ``out_path`` (the written file).
    """
    cx, cy, cz = pocket_center
    sx, sy, sz = pocket_size
    nx = _even_n_elements(sx, spacing_aa)
    ny = _even_n_elements(sy, spacing_aa)
    nz = _even_n_elements(sz, spacing_aa)
    # The actual rendered extent (might be slightly larger than pocket_size
    # because nx/ny/nz were rounded up).
    half_x = nx * spacing_aa / 2.0
    half_y = ny * spacing_aa / 2.0
    half_z = nz * spacing_aa / 2.0

    gx0, gy0, gz0 = cx - half_x, cy - half_y, cz - half_z
    wx, wy, wz = center_xyz
    inv_two_sigma_sq = 1.0 / (2.0 * sigma_aa * sigma_aa)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        # AutoDock 4 .map header (6 lines):
        fh.write(f"GRID_PARAMETER_FILE {gpf_label}\n")
        fh.write(f"GRID_DATA_FILE {out_path.stem}.fld\n")
        fh.write(f"MACROMOLECULE {macromolecule}\n")
        fh.write(f"SPACING {spacing_aa:.6f}\n")
        fh.write(f"NELEMENTS {nx} {ny} {nz}\n")
        fh.write(f"CENTER {cx:.6f} {cy:.6f} {cz:.6f}\n")
        # x varies fastest, then y, then z (AutoDock convention).
        # NELEMENTS is intervals → npts per axis = NELEMENTS + 1.
        npts_x = nx + 1
        npts_y = ny + 1
        npts_z = nz + 1
        for kz in range(npts_z):
            z = gz0 + kz * spacing_aa
            dz_sq = (z - wz) * (z - wz)
            for jy in range(npts_y):
                y = gy0 + jy * spacing_aa
                dy_sq = (y - wy) * (y - wy)
                for ix in range(npts_x):
                    x = gx0 + ix * spacing_aa
                    r2 = (x - wx) * (x - wx) + dy_sq + dz_sq
                    v = well_depth * math.exp(-r2 * inv_two_sigma_sq)
                    fh.write(f"{v:.5f}\n")
    log.info(
        "write_gaussian_map: %s — nelems=(%d,%d,%d) spacing=%.2f Å "
        "well=(%.2f kcal, σ=%.2f Å) at %s",
        out_path.name, nx, ny, nz, spacing_aa, well_depth, sigma_aa,
        f"({wx:.2f},{wy:.2f},{wz:.2f})",
    )
    return out_path


def build_bias_grid(
    spec: BiasGridSpec,
    receptor_pdb: Path,
    out_path: Path,
    *,
    pocket_center: tuple[float, float, float],
    pocket_size: tuple[float, float, float],
) -> Path:
    """Write the ``.map`` file with the well at the target atom of the receptor."""
    from .reactive_distance import receptor_atom

    _, xyz = receptor_atom(receptor_pdb, spec.target_resname, spec.target_atom_name, spec.target_residue,
                           "bias_grid: target atom")
    return write_gaussian_map(
        out_path,
        well_depth=spec.well_depth,
        sigma_aa=spec.sigma_aa,
        center_xyz=tuple(float(v) for v in xyz),
        pocket_center=pocket_center,
        pocket_size=pocket_size,
        spacing_aa=spec.spacing_aa,
    )


def gnina_user_grid_args(map_path: Path, user_grid_lambda: float) -> list[str]:
    """The ``extra_args`` of :func:`run_gnina` for a user grid."""
    return [
        f"--user_grid={map_path}",
        f"--user_grid_lambda={user_grid_lambda}",
    ]
