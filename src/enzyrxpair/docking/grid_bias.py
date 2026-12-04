"""Variant L4 wire-up (2026-05-12) — write an AutoDock-format user grid that
biases gnina toward the cofactor reactive atom, then pass the map to gnina
via ``--user_grid`` so the score function picks up an attractive Gaussian
well at the reactive site.

Motivation
----------

PHASE 10 receptor pool + reactive_distance pose re-rank brought bezA's
NAC distance (SAM_CE … GPP_C) down to 2.53 Å on R-state but still leaves
clashes with the active site for several bench_30 systems. The lit-review
2026-05-12 ranked gnina --user_grid + Gaussian bias as a complementary
ENRICH-1 candidate: instead of post-filtering poses, we tell the scoring
function during dock that being near the cofactor reactive atom is good.

User-facing yaml schema (lives under ``coupled.bias_grid``)::

    coupled:
      bias_grid:
        enabled: true
        target_atom_name: CE            # cofactor reactive atom (PDB column 13-16)
        target_resname: SAM             # cofactor HETATM resname (column 18-20)
        well_depth: -2.0                # kcal/mol attractive (negative = favorable)
        sigma_aa: 1.5                   # Gaussian std dev (Å)
        spacing_aa: 0.5                 # grid spacing (Å); default 0.5
        user_grid_lambda: 0.5           # gnina --user_grid_lambda blend factor

Algorithm
---------

1. Resolve the cofactor reactive-atom xyz from the per-state receptor PDB
   (``target_resname`` + ``target_atom_name``). If absent, the bias is
   skipped (warning + returns ``None``).
2. Generate a 3-D grid covering the pocket bounding box (``pocket_center``
   ± ``pocket_size`` / 2), with ``spacing_aa`` resolution. NELEMENTS is
   rounded UP to the nearest even number — AutoDock requires even
   ``NELEMENTS`` so the centre lands on a grid point.
3. Fill grid value at point r with V(r) = well_depth · exp(-‖r-center‖² / (2σ²)).
   Negative ``well_depth`` produces a favourable well (consistent with
   AutoDock convention: lower energy = better).
4. Write the grid in AutoDock 4 ASCII ``.map`` format (one float per line,
   x varies fastest, then y, then z).
5. Caller passes the ``.map`` path to gnina via ``--user_grid`` and
   ``--user_grid_lambda`` (forwarded through ``extra_args`` in
   :func:`enzyrxpair.docking.gnina.run_gnina`).
6. The dock is otherwise unchanged; the bias rides on top of the standard
   scoring function. Reactive-distance / clash reporting (variant E pipeline)
   stays valid post-dock.

References
----------

- AutoDock 4 grid map format (.map ASCII):
  https://autodock.scripps.edu/wp-content/uploads/sites/56/2021/10/AutoDock4.2.6_UserGuide.pdf §5.2
- gnina ``--user_grid`` source:
  https://github.com/gnina/gnina/blob/master/src/lib/user_grid.cpp
- Bianco et al. JCIM 2023 (reactive docking via biasing potential).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BiasGridSpec:
    """Resolved bias_grid yaml block (frozen so it can ride in CoupledRunSpec
    if a later refactor wants to plumb the bias through ``run_coupled`` instead
    of the CLI-side hand-off used in PHASE 11)."""

    enabled: bool
    target_atom_name: str
    target_resname: str
    well_depth: float
    sigma_aa: float
    spacing_aa: float
    user_grid_lambda: float

    @classmethod
    def from_yaml(cls, block: dict | None) -> "BiasGridSpec | None":
        """Parse the yaml block. Returns ``None`` when the block is missing
        or ``enabled: false`` so callers can no-op."""
        if not block:
            return None
        if not bool(block.get("enabled", True)):
            return None
        try:
            return cls(
                enabled=True,
                target_atom_name=str(block["target_atom_name"]),
                target_resname=str(block["target_resname"]),
                well_depth=float(block.get("well_depth", -2.0)),
                sigma_aa=float(block.get("sigma_aa", 1.5)),
                spacing_aa=float(block.get("spacing_aa", 0.5)),
                user_grid_lambda=float(block.get("user_grid_lambda", 0.5)),
            )
        except KeyError as exc:
            raise ValueError(
                f"coupled.bias_grid: missing required key {exc!s} "
                f"(need target_atom_name + target_resname)"
            )


def find_atom_xyz_in_pdb(
    pdb_path: Path,
    resname: str,
    atom_name: str,
) -> tuple[float, float, float] | None:
    """Scan ``pdb_path`` for the first ATOM / HETATM record whose residue
    name (cols 18-20) is ``resname`` and atom name (cols 13-16) is
    ``atom_name``. Returns ``(x, y, z)`` or ``None`` when absent.
    """
    target_res = resname.strip().upper()
    target_atom = atom_name.strip().upper()
    for ln in Path(pdb_path).read_text().splitlines():
        if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
            continue
        if ln[17:20].strip().upper() != target_res:
            continue
        if ln[12:16].strip().upper() != target_atom:
            continue
        try:
            return (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        except ValueError:
            continue
    return None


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
) -> Path | None:
    """Resolve the bias-grid yaml to an actual ``.map`` file for the given
    receptor + pocket.

    Returns the ``.map`` path on success or ``None`` when the cofactor
    reactive atom is not present in the receptor (= state-specific
    receptor where the cofactor has already swapped, e.g. P-state SAH).
    Callers should then dock without the bias for that state.
    """
    xyz = find_atom_xyz_in_pdb(
        receptor_pdb, spec.target_resname, spec.target_atom_name
    )
    if xyz is None:
        log.warning(
            "build_bias_grid: receptor %s has no %s:%s — skipping bias",
            receptor_pdb.name, spec.target_resname, spec.target_atom_name,
        )
        return None
    return write_gaussian_map(
        out_path,
        well_depth=spec.well_depth,
        sigma_aa=spec.sigma_aa,
        center_xyz=xyz,
        pocket_center=pocket_center,
        pocket_size=pocket_size,
        spacing_aa=spec.spacing_aa,
    )


def gnina_user_grid_args(
    map_path: Path | None,
    user_grid_lambda: float,
) -> list[str]:
    """Build the ``extra_args`` snippet for :func:`run_gnina` that wires
    a user grid into gnina. Returns an empty list when ``map_path`` is
    ``None`` so callers can splat unconditionally.
    """
    if map_path is None:
        return []
    return [
        f"--user_grid={map_path}",
        f"--user_grid_lambda={user_grid_lambda}",
    ]
