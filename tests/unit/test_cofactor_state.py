"""Generic cofactor state builder and stereo check (SAH -> SAM, ADP -> ATP)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pairzyme.cli import cli
from pairzyme.receptor.cofactor_state import build_cofactor_state, check_stereo
from pairzyme.validation.qmmm_oracle import parse_pdb

# Natural SAM: sulfonium (S), L-Met, D-ribose (CCD SAM, pdbx_stereo_config of SD = S).
SAM = "C[S@@+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"
ADP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"

# CCD SAM ideal coordinates (https://files.rcsb.org/ligands/download/SAM.cif):
# (C5'-SD) . ((CG-SD) x (CE-SD)) is +5.66 A^3 for the natural (S) sulfonium.
CCD_SAM_IDEAL = {
    "SD": (-2.469, -0.429, -0.576),
    "CE": (-3.103, -1.751, -1.644),
    "CG": (-3.908, -0.176, 0.499),
    "C5'": (-1.413, -1.400, 0.534),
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


def _triple(c: dict) -> float:
    sd, c5, cg, ce = (np.asarray(c[n], float) for n in ("SD", "C5'", "CG", "CE"))
    return float(np.dot(c5 - sd, np.cross(cg - sd, ce - sd)))


def _residue(pdb: Path, resname: str) -> dict:
    return {a.name: a.coord for a in parse_pdb(pdb).atoms if a.resname == resname}


@pytest.fixture
def sah_pdb(tmp_path: Path) -> Path:
    p = tmp_path / "7FBO_A_SAH.pdb"
    p.write_text(PDB_7FBO_SAH)
    return p


@pytest.fixture
def adp_pdb(tmp_path: Path) -> Path:
    """ADP B 501 from an RDKit conformer (offline stand-in for a crystal ADP)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.AddHs(Chem.MolFromSmiles(ADP))
    assert AllChem.EmbedMolecule(m, randomSeed=7) == 0
    m = Chem.RemoveHs(m)
    conf = m.GetConformer()
    lines = []
    for a in m.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        name = f" {a.GetSymbol()}{a.GetIdx()}"
        lines.append(f"HETATM{a.GetIdx() + 1:5d} {name:<4s} ADP B 501    "
                     f"{p.x:8.3f}{p.y:8.3f}{p.z:8.3f}  1.00  0.00          {a.GetSymbol():>2s}")
    path = tmp_path / "adp.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def test_sah_to_sam_natural_sulfonium(sah_pdb: Path, tmp_path: Path):
    out = tmp_path / "sam.pdb"
    rep = build_cofactor_state(sah_pdb, "A", 402, "SAH", SAM, out, "SAM",
                               new_atom_names=["CE"])
    assert rep["mapping_source"] == "mcs" and len(rep["mapping"]) == 26
    assert rep["removed_atoms"] == [] and rep["warnings"] == []
    (ce,) = rep["added_atoms"]
    assert ce["name"] == "CE" and ce["bonded_to"][0]["atom"] == "SD"
    assert ce["bonded_to"][0]["distance_A"] == pytest.approx(1.81, abs=0.05)
    assert ce["closest_protein_heavy"]["atom"] == "GLU A 170 O"
    sd = next(c for c in rep["stereo"]["centres"] if c["atom"] == "SD")
    assert sd["expected"] == sd["observed"] == "S" and rep["stereo"]["ok"]

    # independent of RDKit: same triple-product sign as the CCD SAM
    res = _residue(out, "SAM")
    assert np.sign(_triple(res)) == np.sign(_triple(CCD_SAM_IDEAL)) == 1
    # matched atoms keep their crystal coordinates
    sah = _residue(sah_pdb, "SAH")
    assert all(np.allclose(res[n], xyz) for n, xyz in sah.items())
    lines = [ln for ln in out.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]
    assert not any(ln[17:20] == "SAH" for ln in lines)
    ce_line = [ln for ln in lines if ln[12:16] == " CE "]
    assert len(ce_line) == 1 and int(ce_line[0][6:11]) == 6660 and ce_line[0][76:78] == " C"

    assert check_stereo(out, SAM, "SAM")[0]["ok"]


def test_mirrored_ce_fails_check_stereo(sah_pdb: Path, tmp_path: Path):
    out = tmp_path / "sam.pdb"
    build_cofactor_state(sah_pdb, "A", 402, "SAH", SAM, out, "SAM", new_atom_names=["CE"])
    c = _residue(out, "SAM")
    sd, cg, c5, ce = (c[n] for n in ("SD", "CG", "C5'", "CE"))
    n = np.cross(cg - sd, c5 - sd)
    n /= np.linalg.norm(n)
    wrong = ce - 2.0 * np.dot(ce - sd, n) * n
    text = []
    for ln in out.read_text().splitlines():
        if ln[12:16] == " CE " and ln[17:20] == "SAM":
            ln = f"{ln[:30]}{wrong[0]:8.3f}{wrong[1]:8.3f}{wrong[2]:8.3f}{ln[54:]}"
        text.append(ln)
    bad = tmp_path / "sam_R.pdb"
    bad.write_text("\n".join(text) + "\n")
    assert _triple(_residue(bad, "SAM")) < 0

    res = CliRunner().invoke(cli, ["check-stereo", "--pdb", str(bad), "--resname", "SAM",
                                   "--smiles", SAM])
    assert res.exit_code == 1
    (rep,) = json.loads(res.output)
    sd = next(x for x in rep["centres"] if x["atom"] == "SD")
    assert sd["observed"] == "R" and not sd["ok"]
    assert all(x["ok"] for x in rep["centres"] if x["atom"] != "SD")


def test_cli_cofactor_state(sah_pdb: Path, tmp_path: Path):
    out = tmp_path / "cli_sam.pdb"
    args = ["cofactor-state", "--pdb", str(sah_pdb), "--chain", "A", "--resseq", "402",
            "--resname", "SAH", "--smiles", SAM, "--out-resname", "SAM",
            "--new-atom-names", "CE", "--out", str(out)]
    res = CliRunner().invoke(cli, args)
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["stereo"]["ok"]
    ok = CliRunner().invoke(cli, ["check-stereo", "--pdb", str(out), "--resname", "SAM",
                                  "--smiles", SAM, "--chain", "A", "--resseq", "402"])
    assert ok.exit_code == 0, ok.output
    missing = CliRunner().invoke(cli, args[:4] + ["B"] + args[5:])
    assert missing.exit_code != 0 and "not found" in missing.output


def test_adp_to_atp(adp_pdb: Path, tmp_path: Path):
    out = tmp_path / "atp.pdb"
    rep = build_cofactor_state(adp_pdb, "B", 501, "ADP", ATP, out, "ATP")
    added = rep["added_atoms"]
    assert sorted(a["element"] for a in added) == ["O", "O", "O", "P"]
    pg = next(a for a in added if a["element"] == "P")
    assert len(pg["bonded_to"]) == 4
    assert all(1.4 < b["distance_A"] < 1.75 for b in pg["bonded_to"])
    # the gamma-P sits on one of the three terminal beta-O; the choice is reported
    assert any("crystal-residue symmetry" in w for w in rep["warnings"])
    assert rep["stereo"]["ok"] and sum(c["status"] == "matches" for c in rep["stereo"]["centres"]) == 4
    assert all(a["closest_protein_heavy"] is None for a in added)
    assert check_stereo(out, ATP, "ATP")[0]["ok"]


def test_adp_to_atp_mapping_csv(adp_pdb: Path, tmp_path: Path):
    """The CSV chooses which terminal beta-O of ADP becomes the bridging O3B."""
    from rdkit import Chem

    adp, atp = Chem.MolFromSmiles(ADP), Chem.MolFromSmiles(ATP)
    match = atp.GetSubstructMatch(adp)  # ADP index -> ATP index
    pg = next(a for a in atp.GetAtoms() if a.GetSymbol() == "P" and a.GetIdx() not in match)
    bridge = next(n.GetIdx() for n in pg.GetNeighbors() if n.GetIdx() in match)
    pb = next(n.GetIdx() for n in atp.GetAtomWithIdx(bridge).GetNeighbors()
              if n.GetIdx() != pg.GetIdx())
    adp_bridge = match.index(bridge)
    term = [match.index(n.GetIdx()) for n in atp.GetAtomWithIdx(pb).GetNeighbors()
            if n.GetIdx() != bridge and n.GetIdx() in match
            and n.GetSymbol() == "O" and n.GetDegree() == 1]
    chosen = term[0]
    pairs = dict(enumerate(match))
    pairs[chosen], pairs[adp_bridge] = pairs[adp_bridge], pairs[chosen]
    names = {a.serial - 1: a.name for a in parse_pdb(adp_pdb).atoms}
    map_csv = tmp_path / "map.csv"
    with open(map_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["crystal_atom", "target_index"])
        for i, t in pairs.items():
            w.writerow([names[i], t])

    rep = build_cofactor_state(adp_pdb, "B", 501, "ADP", ATP, tmp_path / "atp.pdb", "ATP",
                               mapping_csv=map_csv)
    assert rep["mapping_source"] == "csv" and rep["warnings"] == []
    new_p = next(a for a in rep["added_atoms"] if a["element"] == "P")
    assert names[chosen] in {b["atom"] for b in new_p["bonded_to"]}
    assert rep["stereo"]["ok"]


def test_mcs_too_small_fails(sah_pdb: Path, tmp_path: Path):
    glucose = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
    with pytest.raises(ValueError, match="MCS covers"):
        build_cofactor_state(sah_pdb, "A", 402, "SAH", glucose, tmp_path / "x.pdb", "GLC")
    res = CliRunner().invoke(cli, ["check-stereo", "--pdb", str(sah_pdb), "--resname", "SAH",
                                   "--smiles", glucose])
    assert res.exit_code != 0 and "MCS covers" in res.output


def test_crystal_stereo_conflict_fails(sah_pdb: Path, tmp_path: Path):
    d_sam = SAM.replace("CC[C@H](N)", "CC[C@@H](N)")
    with pytest.raises(ValueError, match="disagrees with the SMILES stereo at CA"):
        build_cofactor_state(sah_pdb, "A", 402, "SAH", d_sam, tmp_path / "x.pdb", "SAM")


def test_mapping_csv_element_mismatch(sah_pdb: Path, tmp_path: Path):
    map_csv = tmp_path / "map.csv"
    map_csv.write_text("crystal_atom,target_index\nSD,0\n")
    with pytest.raises(ValueError, match="SD is S but target 0 is C"):
        build_cofactor_state(sah_pdb, "A", 402, "SAH", SAM, tmp_path / "x.pdb", "SAM",
                             mapping_csv=map_csv)
