"""Unit tests for Variant L4 (gnina --user_grid Gaussian bias).

The module writes AutoDock 4 ``.map`` ASCII files that gnina consumes via
``--user_grid``. These tests cover the three pure-function entry points
(BiasGridSpec.from_yaml, find_atom_xyz_in_pdb, write_gaussian_map +
build_bias_grid) and never invoke gnina.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from enzyrxpair.docking.grid_bias import (
    BiasGridSpec,
    build_bias_grid,
    find_atom_xyz_in_pdb,
    gnina_user_grid_args,
    write_gaussian_map,
)


# ---------------------------------------------------------------------------
# Mini receptor PDB with a SAM HETATM block carrying a CE atom.
# Cofactor xyz: (-3.813, -0.479, 4.819) — matches bezA receptor.
# ---------------------------------------------------------------------------

PDB_WITH_SAM = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A   2       2.000   0.000   0.000  1.00  0.00           C
HETATM    3  N   SAM C   1      -0.254   3.594   3.124  1.00 98.71           N
HETATM    4  CE  SAM C   1      -3.813  -0.479   4.819  1.00 98.62           C
HETATM    5  SD  SAM C   1      -3.446   1.116   5.444  1.00 98.83           S
END
"""


# ---------------------------------------------------------------------------
# BiasGridSpec.from_yaml
# ---------------------------------------------------------------------------


def test_bias_grid_spec_from_yaml_minimal() -> None:
    block = {"enabled": True, "target_atom_name": "CE", "target_resname": "SAM"}
    spec = BiasGridSpec.from_yaml(block)
    assert spec is not None
    assert spec.target_atom_name == "CE"
    assert spec.target_resname == "SAM"
    # Defaults
    assert spec.well_depth == pytest.approx(-2.0)
    assert spec.sigma_aa == pytest.approx(1.5)
    assert spec.spacing_aa == pytest.approx(0.5)
    assert spec.user_grid_lambda == pytest.approx(0.5)


def test_bias_grid_spec_from_yaml_full() -> None:
    block = {
        "enabled": True,
        "target_atom_name": "C1",
        "target_resname": "DIN",
        "well_depth": -3.5,
        "sigma_aa": 2.0,
        "spacing_aa": 0.375,
        "user_grid_lambda": 1.0,
    }
    spec = BiasGridSpec.from_yaml(block)
    assert spec.well_depth == pytest.approx(-3.5)
    assert spec.sigma_aa == pytest.approx(2.0)
    assert spec.spacing_aa == pytest.approx(0.375)
    assert spec.user_grid_lambda == pytest.approx(1.0)


def test_bias_grid_spec_from_yaml_disabled() -> None:
    assert BiasGridSpec.from_yaml(None) is None
    assert BiasGridSpec.from_yaml({}) is None
    assert (
        BiasGridSpec.from_yaml(
            {"enabled": False, "target_atom_name": "CE", "target_resname": "SAM"}
        )
        is None
    )


def test_bias_grid_spec_missing_required_key() -> None:
    with pytest.raises(ValueError, match="bias_grid"):
        BiasGridSpec.from_yaml({"enabled": True, "target_resname": "SAM"})


# ---------------------------------------------------------------------------
# find_atom_xyz_in_pdb
# ---------------------------------------------------------------------------


def test_find_atom_xyz_finds_sam_ce(tmp_path: Path) -> None:
    pdb = tmp_path / "r.pdb"
    pdb.write_text(PDB_WITH_SAM)
    xyz = find_atom_xyz_in_pdb(pdb, "SAM", "CE")
    assert xyz is not None
    assert xyz[0] == pytest.approx(-3.813)
    assert xyz[1] == pytest.approx(-0.479)
    assert xyz[2] == pytest.approx(4.819)


def test_find_atom_xyz_returns_none_when_missing(tmp_path: Path) -> None:
    pdb = tmp_path / "r.pdb"
    pdb.write_text(PDB_WITH_SAM)
    # SAH (= product-side cofactor) is intentionally absent.
    assert find_atom_xyz_in_pdb(pdb, "SAH", "CE") is None
    # Wrong atom name on a present residue.
    assert find_atom_xyz_in_pdb(pdb, "SAM", "C99") is None


# ---------------------------------------------------------------------------
# write_gaussian_map
# ---------------------------------------------------------------------------


def _parse_map_header_and_values(path: Path) -> tuple[dict, list[float]]:
    """Lightweight parser for AutoDock 4 .map files (header keys + values)."""
    header: dict = {}
    values: list[float] = []
    saw_header_done = False
    for ln in path.read_text().splitlines():
        if not saw_header_done:
            parts = ln.split()
            if not parts:
                continue
            key = parts[0]
            if key in {
                "GRID_PARAMETER_FILE",
                "GRID_DATA_FILE",
                "MACROMOLECULE",
                "SPACING",
                "NELEMENTS",
                "CENTER",
            }:
                header[key] = parts[1:]
                if key == "CENTER":
                    saw_header_done = True
                continue
        else:
            values.append(float(ln.strip()))
    return header, values


def test_write_gaussian_map_header_and_size(tmp_path: Path) -> None:
    out = tmp_path / "bias.map"
    write_gaussian_map(
        out,
        well_depth=-2.0,
        sigma_aa=1.5,
        center_xyz=(0.0, 0.0, 0.0),
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(6.0, 6.0, 6.0),
        spacing_aa=1.0,
    )
    header, values = _parse_map_header_and_values(out)
    # NELEMENTS = ceil(6/1) = 6 (even already)
    assert header["NELEMENTS"] == ["6", "6", "6"]
    assert header["SPACING"][0] == "1.000000"
    assert header["CENTER"][:3] == ["0.000000", "0.000000", "0.000000"]
    # 7 x 7 x 7 = 343 grid points
    assert len(values) == 7 * 7 * 7


def test_write_gaussian_map_rounds_nelements_to_even(tmp_path: Path) -> None:
    out = tmp_path / "bias.map"
    # extent=5, spacing=1 → ceil(5)=5 odd → bumped to 6
    write_gaussian_map(
        out,
        well_depth=-1.0,
        sigma_aa=1.0,
        center_xyz=(0.0, 0.0, 0.0),
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(5.0, 5.0, 5.0),
        spacing_aa=1.0,
    )
    header, values = _parse_map_header_and_values(out)
    assert header["NELEMENTS"] == ["6", "6", "6"]
    assert len(values) == 7 * 7 * 7


def test_write_gaussian_map_well_at_centre_is_well_depth(tmp_path: Path) -> None:
    """The grid point exactly at center_xyz should hold approximately
    well_depth (peak of the Gaussian = well_depth · exp(0))."""
    out = tmp_path / "bias.map"
    well = -2.0
    write_gaussian_map(
        out,
        well_depth=well,
        sigma_aa=1.0,
        center_xyz=(0.0, 0.0, 0.0),
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(6.0, 6.0, 6.0),
        spacing_aa=1.0,
    )
    _, values = _parse_map_header_and_values(out)
    # nelements 6 → 7x7x7 grid, centre = index (3,3,3)
    # values laid out: x fastest, then y, then z → idx = kz*49 + jy*7 + ix
    idx = 3 * 49 + 3 * 7 + 3
    assert values[idx] == pytest.approx(well, abs=1e-5)


def test_write_gaussian_map_falls_off_with_distance(tmp_path: Path) -> None:
    """Value at the far corner should be much smaller (in magnitude) than the centre."""
    out = tmp_path / "bias.map"
    well = -2.0
    sigma = 1.0
    write_gaussian_map(
        out,
        well_depth=well,
        sigma_aa=sigma,
        center_xyz=(0.0, 0.0, 0.0),
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(6.0, 6.0, 6.0),
        spacing_aa=1.0,
    )
    _, values = _parse_map_header_and_values(out)
    # corner (ix=0, jy=0, kz=0) is at r = sqrt(3)*3 ≈ 5.196 from centre.
    corner = values[0]
    centre = values[3 * 49 + 3 * 7 + 3]
    assert abs(corner) < abs(centre) * 1e-3  # exp(-(5.196)²/2) ≈ 1.5e-6


# ---------------------------------------------------------------------------
# build_bias_grid + gnina_user_grid_args
# ---------------------------------------------------------------------------


def test_build_bias_grid_writes_map(tmp_path: Path) -> None:
    pdb = tmp_path / "r.pdb"
    pdb.write_text(PDB_WITH_SAM)
    spec = BiasGridSpec.from_yaml(
        {
            "enabled": True,
            "target_atom_name": "CE",
            "target_resname": "SAM",
            "well_depth": -2.0,
            "sigma_aa": 1.5,
            "spacing_aa": 1.0,
        }
    )
    out = tmp_path / "bias.map"
    result = build_bias_grid(
        spec,
        pdb,
        out,
        pocket_center=(-3.813, -0.479, 4.819),
        pocket_size=(6.0, 6.0, 6.0),
    )
    assert result == out
    assert out.exists()
    header, _ = _parse_map_header_and_values(out)
    assert header["NELEMENTS"] == ["6", "6", "6"]


def test_build_bias_grid_missing_atom_returns_none(tmp_path: Path) -> None:
    pdb = tmp_path / "r.pdb"
    pdb.write_text(PDB_WITH_SAM)
    # SAH is absent → bias is skipped for this receptor (= P-state with
    # SAH-bound receptor when target is SAM:CE).
    spec = BiasGridSpec.from_yaml(
        {"enabled": True, "target_atom_name": "CE", "target_resname": "SAH"}
    )
    out = tmp_path / "bias.map"
    assert (
        build_bias_grid(
            spec,
            pdb,
            out,
            pocket_center=(0.0, 0.0, 0.0),
            pocket_size=(6.0, 6.0, 6.0),
        )
        is None
    )
    assert not out.exists()


def test_gnina_user_grid_args_formatting(tmp_path: Path) -> None:
    map_path = tmp_path / "bias.map"
    map_path.write_text("")
    args = gnina_user_grid_args(map_path, 0.75)
    assert args == [f"--user_grid={map_path}", "--user_grid_lambda=0.75"]


def test_gnina_user_grid_args_none_returns_empty() -> None:
    assert gnina_user_grid_args(None, 0.75) == []
