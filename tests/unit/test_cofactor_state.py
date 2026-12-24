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


def _conformer_pdb(smiles, resname, order=None, hydrogens=False, seed=3):
    """A conformer from RDKit as one residue; ``order`` shuffles its atoms."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    mol = mol if hydrogens else Chem.RemoveHs(mol)
    if order is not None:
        mol = Chem.RenumberAtoms(mol, np.random.default_rng(order).permutation(mol.GetNumAtoms()).tolist())
    count, lines = {}, []
    for i, (a, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions()), start=1):
        el = a.GetSymbol()
        count[el] = count.get(el, 0) + 1
        lines.append(f"HETATM{i:5d}  {el + str(count[el]):<3s} {resname} B   1    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                     f"  1.00  0.00          {el:>2s}")
    return "\n".join([*lines, "END"]) + "\n"


# the same nucleotide with the =O and the OH of the diester P exchanged in the SMILES
UDPG = ("O=c1ccn([C@@H]2O[C@H](CO[P@{}](=O)(O)O[P@{}](=O)(O)O[C@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)"
        "[C@@H](O)[C@H]2O)c(=O)[nH]1")


@pytest.mark.parametrize("first, second", [("", ""), ("@", ""), ("", "@"), ("@", "@")])
def test_phosphodiester_oxygens_do_not_decide_the_stereo(tmp_path, first, second):
    """Without hydrogens, the coordinates do not tell which O is written as P=O."""
    pdb = tmp_path / "udpg.pdb"
    pdb.write_text(_conformer_pdb(UDPG.format("", ""), "UPG"))
    smiles = UDPG.format(first, second)
    assert check_stereo(pdb, smiles, "UPG")[0]["ok"]
    inverted = smiles.replace("[C@@H]2O[C@H](CO", "[C@@H]2O[C@@H](CO")
    assert inverted != smiles
    (report,) = check_stereo(pdb, inverted, "UPG")
    assert [c["element"] for c in report["centres"] if not c["ok"]] == ["C"]


def test_phosphorothioate_configuration_is_checked(tmp_path):
    """S and O are different elements, so this P has a real configuration."""
    pdb = tmp_path / "ps.pdb"
    pdb.write_text(_conformer_pdb("CCO[P@](=O)([S-])OC", "PSE"))
    assert check_stereo(pdb, "CCO[P@](=O)([S-])OC", "PSE")[0]["ok"]
    assert not check_stereo(pdb, "CCO[P@@](=O)([S-])OC", "PSE")[0]["ok"]


@pytest.mark.parametrize("hydrogens", [False, True])
@pytest.mark.parametrize("smiles, mirror", [("O=C[C@H](O)CO", "O=C[C@@H](O)CO"), ("C=C[C@H](O)CC", "C=C[C@@H](O)CC")])
def test_arms_with_the_same_skeleton_are_told_apart(tmp_path, smiles, mirror, hydrogens):
    for order in range(6):
        pdb = tmp_path / "arms.pdb"
        pdb.write_text(_conformer_pdb(smiles, "ARM", order, hydrogens))
        assert check_stereo(pdb, smiles, "ARM")[0]["ok"] and not check_stereo(pdb, mirror, "ARM")[0]["ok"]


def test_stereo_that_the_input_leaves_open_stops(tmp_path):
    """Glyceraldehyde with both C-O of the arms at 1.32 A: CHO and CH2OH cannot be told apart."""
    lines = _conformer_pdb("O=C[C@H](O)CO", "ARM").splitlines()
    xyz = {ln[12:16].strip(): np.array([float(ln[k:k + 8]) for k in (30, 38, 46)]) for ln in lines[:-1]}
    ends = {o: min((c for c in xyz if c[0] == "C"), key=lambda c: np.linalg.norm(xyz[c] - xyz[o])) for o in ("O1", "O3")}
    middle = next(c for c in xyz if c[0] == "C" and c not in ends.values())
    new = {}
    for o, c in ends.items():
        new[c] = xyz[middle] + 1.51 * (xyz[c] - xyz[middle]) / np.linalg.norm(xyz[c] - xyz[middle])
        new[o] = new[c] + 1.32 * (xyz[o] - xyz[c]) / np.linalg.norm(xyz[o] - xyz[c])
    pdb = tmp_path / "open.pdb"
    pdb.write_text("\n".join(ln[:30] + "".join(f"{v:8.3f}" for v in new[ln[12:16].strip()]) + ln[54:]
                             if ln[12:16].strip() in new else ln for ln in lines) + "\n")
    result = CliRunner().invoke(cli, ["check-stereo", "--pdb", str(pdb), "--resname", "ARM", "--smiles", "O=C[C@H](O)CO"])
    assert result.exit_code == 1 and "O1" in result.output and "O3" in result.output and "--map" in result.output


def _heavy(path, but=()):
    return [a for a in parse_pdb(path).atoms if a.is_heavy and a.resname not in but]


def _add_atom(path, name, resname, element, xyz, serial=900, resseq=900):
    text = path.read_text().replace("END\n", "")
    path.write_text(text + f"HETATM{serial:5d} {name:<4s} {resname:>3s} C{resseq:4d}    "
                    + "".join(f"{v:8.3f}" for v in xyz) + f"  1.00  0.00          {element:>2s}\nEND\n")


def test_new_atoms_keep_off_metal_and_ligand(adp_pdb: Path, tmp_path: Path):
    """The place that the gamma-P takes in the empty structure is occupied by Mg and by another molecule."""
    free = build_cofactor_state(adp_pdb, "B", 501, "ADP", ATP, tmp_path / "free.pdb", "ATP")
    placed = {a["name"]: np.array(a["xyz"]) for a in free["added_atoms"]}
    p = next(a for a in free["added_atoms"] if a["element"] == "P")
    _add_atom(adp_pdb, " MG", "MG", "MG", placed[p["name"]] + [0.6, 0.6, 0.6])
    _add_atom(adp_pdb, " C1", "LIG", "C", placed[p["name"]] - [1.2, 1.2, 1.2], 901, 901)
    rep = build_cofactor_state(adp_pdb, "B", 501, "ADP", ATP, tmp_path / "atp.pdb", "ATP")
    assert rep["clashes"] == [] and rep["stereo"]["ok"]
    others = _heavy(tmp_path / "atp.pdb", but=("ATP",))
    assert {a.resname for a in others} == {"MG", "LIG"}
    for added in rep["added_atoms"]:
        distance = {a.resname: np.linalg.norm(a.coord - np.array(added["xyz"])) for a in others}
        # P...Mg is 2.7 A or more in Mg-ATP, and O-Mg 2.0 A or more
        assert distance["MG"] > (2.7 if added["element"] == "P" else 1.95) and distance["LIG"] > 2.6
        assert added["closest_protein_heavy"] is None
        assert added["closest_other_heavy"]["distance_A"] == pytest.approx(min(distance.values()), abs=0.002)
    # the crystal atoms do not move
    before, after = _residue(adp_pdb, "ADP"), _residue(tmp_path / "atp.pdb", "ATP")
    assert all(np.allclose(after[n], xyz) for n, xyz in before.items())


@pytest.mark.parametrize("name, resname, element", [(" O", "HOH", "O"), (" ZN", "ZN", "ZN"), (" C1", "LIG", "C")])
def test_occupied_place_of_a_new_atom_is_a_clash(sah_pdb: Path, tmp_path: Path, name, resname, element):
    """The methyl group of SAM has one place. An atom 1.2 A from it cannot be avoided."""
    ce = np.array(build_cofactor_state(sah_pdb, "A", 402, "SAH", SAM, tmp_path / "a.pdb", "SAM")["added_atoms"][0]["xyz"])
    s = _residue(sah_pdb, "SAH")["SD"]
    _add_atom(sah_pdb, name, resname, element, ce + 1.2 * (ce - s) / np.linalg.norm(ce - s), 7000)
    out = tmp_path / "sam.pdb"
    result = CliRunner().invoke(cli, ["cofactor-state", "--pdb", str(sah_pdb), "--resseq", "A:402", "--resname", "SAH",
                                      "--smiles", SAM, "--out-resname", "SAM", "--new-atom-names", "CE", "--out", str(out)])
    assert result.exit_code == 1
    rep = json.loads(result.output)
    assert [c["with"].split()[0] for c in rep["clashes"]] == [resname]
    atoms = {a.resname: a for a in _heavy(out) if a.name == "CE" or a.resname == resname}
    assert rep["clashes"][0]["distance_A"] == pytest.approx(
        np.linalg.norm(atoms["SAM"].coord - atoms[resname].coord), abs=0.002)


# PDB 1HCK (CDK2 with ATP and Mg): the atoms of ATP without its gamma-phosphate, and all other
# atoms, waters excepted, within 4.2 A of the gamma-phosphate.
PDB_1HCK_ATP_SITE = """\
ATOM    102  CA  GLY A  13      95.759  96.332  85.892  1.00 55.93           C
ATOM    103  C   GLY A  13      95.409  95.634  87.184  1.00 57.68           C
ATOM    105  N   THR A  14      95.974  94.446  87.344  1.00 58.42           N
ATOM    106  CA  THR A  14      95.742  93.646  88.531  1.00 61.03           C
ATOM    107  C   THR A  14      96.466  94.300  89.699  1.00 57.87           C
ATOM    109  CB  THR A  14      96.217  92.174  88.325  1.00 64.33           C
ATOM    110  OG1 THR A  14      97.645  92.126  88.233  1.00 65.96           O
ATOM    111  CG2 THR A  14      95.628  91.586  87.028  1.00 66.89           C
ATOM    112  N   TYR A  15      97.610  94.906  89.394  1.00 55.06           N
ATOM    259  NZ  LYS A  33     101.660  97.118  86.349  1.00 52.27           N
ATOM    992  OD2 ASP A 127      99.857  89.093  85.531  1.00 36.96           O
ATOM   1008  CE  LYS A 129      98.569  90.655  82.254  1.00 27.34           C
ATOM   1009  NZ  LYS A 129      97.541  90.508  83.295  1.00 37.43           N
ATOM   1035  CG  ASN A 132     102.254  91.958  81.621  1.00 31.66           C
ATOM   1036  OD1 ASN A 132     101.883  93.062  82.000  1.00 35.55           O
ATOM   1037  ND2 ASN A 132     102.032  90.862  82.310  1.00 37.98           N
ATOM   1129  CB  ASP A 145     104.552  93.573  85.143  1.00 21.91           C
ATOM   1130  CG  ASP A 145     103.785  94.872  85.003  1.00 26.72           C
ATOM   1132  OD2 ASP A 145     102.602  94.802  84.654  1.00 31.89           O
HETATM 2372 MG    MG A 401     101.066  94.686  83.229  0.60 32.40          MG
HETATM 2377  PB  ATP A 400      98.111  94.683  82.367  1.00 53.17           P
HETATM 2378  O1B ATP A 400      97.186  94.435  81.173  1.00 54.96           O
HETATM 2379  O2B ATP A 400      99.585  94.672  81.909  1.00 58.07           O
HETATM 2380  O3B ATP A 400      97.952  93.608  83.759  1.00 53.99           O
HETATM 2381  PA  ATP A 400      99.218  96.994  83.821  1.00 45.52           P
HETATM 2382  O1A ATP A 400     100.480  96.308  83.814  1.00 34.47           O
HETATM 2383  O2A ATP A 400      98.668  97.616  85.038  1.00 42.48           O
HETATM 2384  O3A ATP A 400      98.120  96.209  83.034  1.00 50.69           O
HETATM 2385  O5' ATP A 400      99.391  97.948  82.575  1.00 43.48           O
HETATM 2386  C5' ATP A 400      98.277  98.694  82.134  1.00 39.42           C
HETATM 2387  C4' ATP A 400      98.357  99.230  80.821  1.00 36.99           C
HETATM 2388  O4' ATP A 400      99.434 100.181  80.845  1.00 32.13           O
HETATM 2389  C3' ATP A 400      98.632  98.200  79.659  1.00 39.09           C
HETATM 2390  O3' ATP A 400      98.617  98.925  78.377  1.00 49.35           O
HETATM 2391  C2' ATP A 400     100.160  98.143  79.772  1.00 38.93           C
HETATM 2392  O2' ATP A 400     100.685  97.572  78.585  1.00 41.77           O
HETATM 2393  C1' ATP A 400     100.432  99.749  79.944  1.00 30.56           C
HETATM 2394  N9  ATP A 400     101.694  99.886  80.561  1.00 23.28           N
HETATM 2395  C8  ATP A 400     102.297  99.089  81.550  1.00 19.33           C
HETATM 2396  N7  ATP A 400     103.542  99.421  81.887  1.00 24.44           N
HETATM 2397  C5  ATP A 400     103.915 100.451  80.875  1.00 22.15           C
HETATM 2398  C6  ATP A 400     105.101 101.203  80.581  1.00 20.25           C
HETATM 2399  N6  ATP A 400     106.241 101.076  81.186  1.00 24.16           N
HETATM 2400  N1  ATP A 400     104.937 102.135  79.591  1.00 22.35           N
HETATM 2401  C2  ATP A 400     103.853 102.359  78.899  1.00 24.73           C
HETATM 2402  N3  ATP A 400     102.673 101.843  79.137  1.00 25.23           N
HETATM 2403  C4  ATP A 400     102.719 100.782  80.097  1.00 23.86           C
END
"""
ATP_NAMES = ("N6 C6 N1 C2 N3 C4 C5 N7 C8 N9 C1' O4' C4' C5' O5' PA O1A O2A O3A PB O1B O2B O3B PG O1G O2G O3G "
             "C3' O3' C2' O2'").split()       # in the order of the SMILES
PDB_1HCK_PG = (98.899, 93.299, 85.116)


@pytest.mark.parametrize("smiles", [ATP, "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"])
def test_gamma_phosphate_returns_to_its_place_in_the_crystal(tmp_path, smiles):
    """The mapping names O3B, which carries the group; the cut-out site does not tell it from O1B and O2B."""
    pdb, mapping = tmp_path / "site.pdb", tmp_path / "map.csv"
    pdb.write_text(PDB_1HCK_ATP_SITE)
    mapping.write_text("crystal_atom,target_index\n" + "".join(
        f"{name},{i}\n" for i, name in enumerate(ATP_NAMES) if name not in {"PG", "O1G", "O2G", "O3G"}))
    rep = build_cofactor_state(pdb, "A", 400, "ATP", smiles, tmp_path / "atp.pdb", "ATP", mapping_csv=mapping,
                               new_atom_names=["PG", "O1G", "O2G", "O3G"])
    placed = {a["name"]: np.array(a["xyz"]) for a in rep["added_atoms"]}
    assert np.linalg.norm(placed["PG"] - PDB_1HCK_PG) < 0.5
    assert rep["clashes"] == [] and rep["stereo"]["ok"]
    around = _heavy(tmp_path / "atp.pdb", but=("ATP",))
    assert min(np.linalg.norm(a.coord - p) for a in around for p in placed.values()) > 2.0
    mg = next(a for a in around if a.element == "MG")
    assert np.linalg.norm(mg.coord - placed["PG"]) > 2.7


@pytest.mark.parametrize("alpha", ["[P@]", "[P@@]"])
@pytest.mark.parametrize("beta", ["[P@]", "[P@@]"])
def test_state_change_with_configured_phosphorus(adp_pdb, tmp_path, alpha, beta):
    """The SMILES of the PDB components name a configuration for each diester P, in either way."""
    from pairzyme.validation.structure_check import validate_component

    smiles = ATP.replace("COP(=O)(O)OP(=O)(O)O", f"CO{alpha}(=O)(O)O{beta}(=O)(O)O")
    rep = build_cofactor_state(adp_pdb, "B", 501, "ADP", smiles, tmp_path / "atp.pdb", "ATP")
    assert rep["stereo"]["ok"] and sum(c["element"] == "P" and c["status"] == "matches"
                                       for c in rep["stereo"]["centres"]) == 2
    # the written bonds, charges and hydrogens, read by RDKit, are the molecule of the SMILES
    checked = validate_component(tmp_path / "atp.pdb", smiles, "B:501", linked=True)
    assert checked["ok"], checked["failed"]
