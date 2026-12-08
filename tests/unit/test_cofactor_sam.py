"""SAH -> SAM (natural (S) sulfonium) and the SAM sulfonium check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from enzyrxpair.cli import cli
from enzyrxpair.receptor import cofactor_sam
from enzyrxpair.receptor.cofactor_sam import (
    check_sam,
    place_natural_ce,
    sah_to_sam,
    sulfonium_configuration,
    sulfonium_triple_product,
)

# PDB Chemical Component Dictionary SAM (sulfonium SD: pdbx_stereo_config S),
# https://files.rcsb.org/ligands/download/SAM.cif
CCD_SAM_IDEAL = {
    "SD": (-2.469, -0.429, -0.576),
    "CE": (-3.103, -1.751, -1.644),
    "CG": (-3.908, -0.176, 0.499),
    "C5'": (-1.413, -1.400, 0.534),
}
CCD_SAM_MODEL = {  # model coordinates (from PDB 1CMC)
    "SD": (-29.737, 28.269, 43.836),
    "CE": (-31.441, 28.679, 44.165),
    "CG": (-29.842, 26.488, 43.429),
    "C5'": (-29.475, 28.953, 42.169),
}

# PDB 7FBO chain A: SAH A 402 (all heavy atoms) and the protein heavy atoms
# within 3.6 A of the natural CE position.
PDB_7FBO_SAH = """\
ATOM   1140  O   ILE A 169      21.335  52.410  40.642  1.00 36.20           O
ATOM   1147  C   GLU A 170      18.870  50.601  40.981  1.00 32.63           C
ATOM   1148  O   GLU A 170      17.741  51.023  40.722  1.00 33.48           O
ATOM   1149  CB  GLU A 170      19.103  52.339  42.763  1.00 31.75           C
ATOM   1154  N   SER A 171      19.547  49.818  40.148  1.00 28.59           N
HETATM 6634  N   SAH A 402      22.841  54.250  38.233  1.00 39.64           N
HETATM 6635  CA  SAH A 402      21.719  55.188  38.080  1.00 38.50           C
HETATM 6636  CB  SAH A 402      20.432  54.392  38.199  1.00 40.08           C
HETATM 6637  CG  SAH A 402      19.172  54.911  37.535  1.00 38.43           C
HETATM 6638  SD  SAH A 402      17.730  54.072  38.265  1.00 38.52           S
HETATM 6639  C   SAH A 402      21.788  56.316  39.120  1.00 43.76           C
HETATM 6640  O   SAH A 402      21.865  57.528  38.806  1.00 41.77           O
HETATM 6641  OXT SAH A 402      21.787  56.008  40.312  1.00 43.58           O
HETATM 6642  C5' SAH A 402      17.417  52.768  37.042  1.00 37.39           C
HETATM 6643  C4' SAH A 402      18.347  52.620  35.844  1.00 44.12           C
HETATM 6644  O4' SAH A 402      18.284  51.270  35.400  1.00 41.72           O
HETATM 6645  C3' SAH A 402      17.913  53.480  34.665  1.00 42.39           C
HETATM 6646  O3' SAH A 402      19.062  53.786  33.900  1.00 36.76           O
HETATM 6647  C2' SAH A 402      17.077  52.543  33.841  1.00 41.26           C
HETATM 6648  O2' SAH A 402      17.071  52.976  32.502  1.00 42.15           O
HETATM 6649  C1' SAH A 402      17.893  51.280  34.040  1.00 41.98           C
HETATM 6650  N9  SAH A 402      17.189  50.043  33.608  1.00 44.16           N
HETATM 6651  C8  SAH A 402      15.910  49.667  33.933  1.00 40.28           C
HETATM 6652  N7  SAH A 402      15.641  48.484  33.316  1.00 40.11           N
HETATM 6653  C5  SAH A 402      16.726  48.119  32.616  1.00 39.47           C
HETATM 6654  C6  SAH A 402      16.967  47.007  31.829  1.00 39.69           C
HETATM 6655  N6  SAH A 402      15.990  46.126  31.717  1.00 44.92           N
HETATM 6656  N1  SAH A 402      18.164  46.829  31.198  1.00 43.24           N
HETATM 6657  C2  SAH A 402      19.132  47.796  31.359  1.00 44.23           C
HETATM 6658  N3  SAH A 402      18.898  48.908  32.143  1.00 41.54           N
HETATM 6659  C4  SAH A 402      17.711  49.078  32.774  1.00 41.35           C
END
"""


def _mirror_ce(coords: dict) -> dict:
    """Reflect CE through the C5'-SD-CG plane (the wrong, (R) placement)."""
    sd, cg, c5, ce = (np.asarray(coords[n], float) for n in ("SD", "CG", "C5'", "CE"))
    n = np.cross(cg - sd, c5 - sd)
    n /= np.linalg.norm(n)
    out = dict(coords)
    out["CE"] = ce - 2.0 * np.dot(ce - sd, n) * n
    return out


def _angle(a, b, c) -> float:
    u, v = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    return float(np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))))


@pytest.fixture
def sah_pdb(tmp_path: Path) -> Path:
    p = tmp_path / "7FBO_A_SAH.pdb"
    p.write_text(PDB_7FBO_SAH)
    return p


@pytest.mark.parametrize("ccd", [CCD_SAM_IDEAL, CCD_SAM_MODEL])
def test_ccd_sam_is_s_and_mirror_is_r(ccd):
    assert sulfonium_triple_product(ccd) > 0
    assert sulfonium_configuration(ccd) == "S"
    assert sulfonium_configuration(_mirror_ce(ccd)) == "R"


def test_place_natural_ce_geometry():
    c = CCD_SAM_IDEAL
    ce = place_natural_ce(c["SD"], c["CG"], c["C5'"])
    # same side as the CCD CE, CCD ideal bond and angles
    assert np.linalg.norm(ce - np.asarray(c["CE"])) < 0.05
    assert np.linalg.norm(ce - np.asarray(c["SD"])) == pytest.approx(1.814, abs=1e-3)
    assert _angle(ce, c["SD"], c["CG"]) == pytest.approx(100.0, abs=0.01)
    assert _angle(ce, c["SD"], c["C5'"]) == pytest.approx(100.0, abs=0.01)


def test_sah_to_sam_7fbo_natural(sah_pdb: Path, tmp_path: Path):
    out = tmp_path / "sam.pdb"
    rep = sah_to_sam(sah_pdb, "A", 402, out)
    assert rep["configuration"] == "S"
    assert rep["rdkit_cip"] == "S"
    assert rep["warnings"] == []
    # same sign of the triple product as the CCD SAM
    assert np.sign(rep["triple_product_A3"]) == np.sign(sulfonium_triple_product(CCD_SAM_IDEAL))
    assert rep["sd_ce_A"] == pytest.approx(1.814, abs=1e-3)
    assert rep["ce_closest_protein_heavy"]["atom"] == "GLU A 170 O"
    assert rep["ce_closest_protein_heavy"]["distance_A"] == pytest.approx(2.52, abs=0.02)

    lines = [ln for ln in out.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]
    assert len(lines) == PDB_7FBO_SAH.count("\n") - 1 + 1
    assert not any(ln[17:20] == "SAH" for ln in lines)
    ce = [ln for ln in lines if ln[12:16] == " CE " and ln[17:20] == "SAM"]
    assert len(ce) == 1 and ce[0][76:78] == " C" and int(ce[0][6:11]) == 6660

    chk = check_sam(out)
    assert len(chk) == 1 and chk[0]["configuration"] == "S" and chk[0]["natural"]


def test_wrong_ce_is_r(sah_pdb: Path, tmp_path: Path):
    out = tmp_path / "sam.pdb"
    rep = sah_to_sam(sah_pdb, "A", 402, out)
    sd = np.array([17.730, 54.072, 38.265])
    cg = np.array([19.172, 54.911, 37.535])
    c5 = np.array([17.417, 52.768, 37.042])
    wrong = _mirror_ce({"SD": sd, "CG": cg, "C5'": c5, "CE": rep["ce_xyz"]})["CE"]
    assert sulfonium_configuration({"SD": sd, "CG": cg, "C5'": c5, "CE": wrong}) == "R"

    text = []
    for ln in out.read_text().splitlines():
        if ln[12:16] == " CE " and ln[17:20] == "SAM":
            ln = f"{ln[:30]}{wrong[0]:8.3f}{wrong[1]:8.3f}{wrong[2]:8.3f}{ln[54:]}"
        text.append(ln)
    bad = tmp_path / "sam_R.pdb"
    bad.write_text("\n".join(text) + "\n")
    chk = check_sam(bad, chain="A", resseq=402)
    assert chk[0]["configuration"] == "R"
    assert chk[0]["rdkit_cip"] == "R"
    assert not chk[0]["natural"]

    res = CliRunner().invoke(cli, ["check-sam", "--pdb", str(bad)])
    assert res.exit_code == 1
    assert json.loads(res.output)[0]["configuration"] == "R"


def test_disagreement_warns(sah_pdb: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cofactor_sam, "rdkit_cip_label", lambda atoms: "R")
    with pytest.warns(UserWarning, match="disagrees"):
        rep = sah_to_sam(sah_pdb, "A", 402, tmp_path / "sam.pdb")
    assert rep["configuration"] == "S" and rep["warnings"]


def test_cli_sah_to_sam(sah_pdb: Path, tmp_path: Path):
    out = tmp_path / "cli_sam.pdb"
    res = CliRunner().invoke(cli, ["sah-to-sam", "--pdb", str(sah_pdb), "--chain", "A",
                                   "--resseq", "402", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["configuration"] == "S"
    res2 = CliRunner().invoke(cli, ["check-sam", "--pdb", str(out)])
    assert res2.exit_code == 0
    bad = CliRunner().invoke(cli, ["sah-to-sam", "--pdb", str(sah_pdb), "--chain", "B",
                                   "--resseq", "402", "--out", str(out)])
    assert bad.exit_code != 0
