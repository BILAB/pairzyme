"""Donors and acceptors of the receptor PDBQT that gnina reads."""

import shutil

import numpy as np
import pytest

pytest.importorskip("rdkit")

from pairzyme.docking.receptor_hbond import roles_of_molecule, set_hydrogen_bond_roles  # noqa: E402

DONOR, ACCEPTOR, BOTH, NEITHER = "N+H", "acceptor", "both", "N"


def peptide(sequence: str, hydrogens: bool = False) -> str:
    """PDB text of an extended peptide with standard atom names."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSequence(sequence), addResidueInfo=True)
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    block = Chem.MolToPDBBlock(mol if hydrogens else Chem.RemoveHs(mol))
    return "".join(ln + "\n" for ln in block.splitlines() if ln.startswith(("ATOM", "HETATM")))


def as_pdbqt(pdb: str) -> str:
    """What a converter without chemistry writes: every N and O accepts, and hydrogens are polar."""
    kind = {"C": "C", "N": "NA", "O": "OA", "S": "S", "P": "P", "H": "HD", "ZN": "Zn"}
    return "".join(f"{ln[:54]}  0.00  0.00    +0.000 {kind[ln[76:78].strip()]:<2s}\n" for ln in pdb.splitlines())


def roles(pdbqt: str) -> dict[tuple[str, str], str]:
    """The role that gnina gives each N and O: from the type and from an HD within bonding distance."""
    rows = [(ln[17:20].strip(), ln[12:16].strip(), np.array([float(ln[k:k + 8]) for k in (30, 38, 46)]),
             ln[77:79].strip()) for ln in pdbqt.splitlines() if ln.startswith(("ATOM", "HETATM"))]
    hydrogens = [x for *_, x, t in rows if t == "HD"]
    out = {}
    for resname, name, x, kind in rows:
        if kind in ("N", "NA", "O", "OA"):
            donates = any(np.linalg.norm(x - h) < 1.2 for h in hydrogens)
            out[resname, name] = {("A", True): BOTH, ("A", False): ACCEPTOR, ("", True): DONOR,
                                  ("", False): NEITHER}[kind[1:], donates]
    return out


def with_hydrogen(pdbqt: str, resname: str, name: str) -> str:
    """The PDBQT with a polar hydrogen on one atom, as Open Babel puts it on a carboxylate."""
    lines = pdbqt.splitlines()
    xyz = np.array([[float(ln[k:k + 8]) for k in (30, 38, 46)] for ln in lines])
    n = next(k for k, ln in enumerate(lines) if (ln[17:20].strip(), ln[12:16].strip()) == (resname, name))
    others = np.delete(xyz, n, axis=0)
    free = max((xyz[n] + 0.98 * v for v in np.vstack([np.eye(3), -np.eye(3)])),
               key=lambda x: np.linalg.norm(others - x, axis=1).min())
    lines.insert(n + 1, "{} H  {}{:8.3f}{:8.3f}{:8.3f}{}HD".format(lines[n][:12], lines[n][16:30], *free, lines[n][54:77]))
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(("letter", "resname", "expected"), [
    ("D", "ASP", {"OD1": ACCEPTOR, "OD2": ACCEPTOR, "N": DONOR, "O": ACCEPTOR}),
    ("E", "GLU", {"OE1": ACCEPTOR, "OE2": ACCEPTOR}), ("K", "LYS", {"NZ": DONOR}),
    ("R", "ARG", {"NE": DONOR, "NH1": DONOR, "NH2": DONOR}), ("W", "TRP", {"NE1": DONOR}),
    ("N", "ASN", {"OD1": ACCEPTOR, "ND2": DONOR}), ("Q", "GLN", {"OE1": ACCEPTOR, "NE2": DONOR}),
    ("S", "SER", {"OG": BOTH}), ("T", "THR", {"OG1": BOTH}), ("Y", "TYR", {"OH": BOTH}), ("P", "PRO", {"N": NEITHER})])
def test_standard_residues_have_their_state_at_ph_7(letter, resname, expected):
    pdb = peptide(f"G{letter}G")
    text = as_pdbqt(pdb)
    for name in ("OD2", "OE2"):
        text = with_hydrogen(text, resname, name) if name in expected else text
    got = roles(set_hydrogen_bond_roles(pdb, text))
    assert {n: got[resname, n] for n in expected} == expected
    assert got["GLY", "OXT"] == ACCEPTOR


@pytest.mark.parametrize(("name", "expected"), [
    ("ASH", {"OD1": ACCEPTOR, "OD2": BOTH}), ("HID", {"ND1": DONOR, "NE2": ACCEPTOR}),
    ("HIE", {"ND1": ACCEPTOR, "NE2": DONOR}), ("HIP", {"ND1": DONOR, "NE2": DONOR}), ("LYN", {"NZ": BOTH})])
def test_residue_names_set_the_state(name, expected):
    letter = {"ASH": "D", "LYN": "K"}.get(name, "H")
    standard = {"D": "ASP", "K": "LYS", "H": "HIS"}[letter]
    pdb = peptide(f"G{letter}G").replace(standard, name)
    got = roles(set_hydrogen_bond_roles(pdb, as_pdbqt(pdb)))
    assert {n: got[name, n] for n in expected} == expected


def test_histidine_on_a_metal_keeps_the_proton_on_the_other_nitrogen():
    pdb = peptide("GHG")
    atoms = {ln[12:16].strip(): np.array([float(ln[k:k + 8]) for k in (30, 38, 46)])
             for ln in pdb.splitlines() if ln[17:20] == "HIS"}
    away = atoms["NE2"] - (atoms["CG"] + atoms["ND1"]) / 2
    zn = atoms["NE2"] + 2.1 * away / np.linalg.norm(away)
    metal = "HETATM  900 ZN    ZN B   1    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00          ZN\n".format(*zn)
    alone = roles(set_hydrogen_bond_roles(pdb, as_pdbqt(pdb)))
    bound = roles(set_hydrogen_bond_roles(pdb + metal, as_pdbqt(pdb + metal)))
    assert (alone["HIS", "ND1"], alone["HIS", "NE2"]) == (ACCEPTOR, DONOR)
    assert (bound["HIS", "ND1"], bound["HIS", "NE2"]) == (DONOR, ACCEPTOR)


def test_hydrogens_in_the_file_decide():
    acid = peptide("GDG", hydrogens=True)           # RDKit draws a neutral Asp
    got = roles(set_hydrogen_bond_roles(acid, as_pdbqt(acid)))
    assert sorted((got["ASP", "OD1"], got["ASP", "OD2"])) == sorted((ACCEPTOR, BOTH))
    ring = peptide("GHG", hydrogens=True)
    got = roles(set_hydrogen_bond_roles(ring, as_pdbqt(ring)))
    assert sorted((got["HIS", "ND1"], got["HIS", "NE2"])) == sorted((ACCEPTOR, DONOR))


def test_hydrogens_on_the_backbone_leave_the_side_chain_at_its_default():
    lines = peptide("GKG", hydrogens=True).splitlines(keepends=True)
    nitrogen = next(ln for ln in lines if ln[12:20] == " N   LYS")
    x = np.array([float(nitrogen[k:k + 8]) for k in (30, 38, 46)])
    kept = [ln for ln in lines if ln[76:78].strip() != "H"
            or np.linalg.norm(np.array([float(ln[k:k + 8]) for k in (30, 38, 46)]) - x) < 1.2]
    assert sum(ln[76:78].strip() == "H" for ln in kept) == 1
    backbone = "".join(kept)
    got = roles(set_hydrogen_bond_roles(backbone, as_pdbqt(backbone)))
    assert (got["LYS", "N"], got["LYS", "NZ"]) == (DONOR, DONOR)


@pytest.mark.parametrize("shift", [0.0, 0.4])
def test_alternate_locations_are_separate_atoms(shift):
    pdb = peptide("GWG")
    lines = []
    for ln in pdb.splitlines():
        if ln[12:20] == " NE1 TRP":
            lines += [ln[:16] + "A" + ln[17:], f"{ln[:16]}B{ln[17:30]}{float(ln[30:38]) + shift:8.3f}{ln[38:]}"]
        else:
            lines.append(ln)
    text = "\n".join(lines) + "\n"
    out = set_hydrogen_bond_roles(text, as_pdbqt(text))
    kinds = [ln[77:79].strip() for ln in out.splitlines() if ln[12:16].strip() == "NE1"]
    assert kinds == ["N", "N"]
    assert roles(out)["TRP", "NE1"] == DONOR


def test_a_hetero_group_with_the_number_of_a_residue_stays_separate():
    pdb = peptide("GHG")
    his = {ln[12:16].strip(): np.array([float(ln[k:k + 8]) for k in (30, 38, 46)])
           for ln in pdb.splitlines() if ln[17:20] == "HIS"}
    chain, number = next((ln[21], int(ln[22:26])) for ln in pdb.splitlines() if ln[17:20] == "HIS")
    away = his["NE2"] - (his["CG"] + his["ND1"]) / 2
    zn = his["NE2"] + 2.1 * away / np.linalg.norm(away)
    text = pdb + "HETATM  900 ZN    ZN {}{:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00          ZN\n".format(chain, number, *zn)
    got = roles(set_hydrogen_bond_roles(text, as_pdbqt(text)))
    assert (got["HIS", "ND1"], got["HIS", "NE2"]) == (DONOR, ACCEPTOR)


def test_histidine_between_two_metals_has_no_proton():
    pdb = peptide("GHG")
    his = {ln[12:16].strip(): np.array([float(ln[k:k + 8]) for k in (30, 38, 46)])
           for ln in pdb.splitlines() if ln[17:20] == "HIS"}
    centre = np.mean([his[n] for n in ("CG", "ND1", "CD2", "CE1", "NE2")], axis=0)
    text = pdb
    for k, name in enumerate(("ND1", "NE2")):
        away = his[name] - centre
        zn = his[name] + 2.1 * away / np.linalg.norm(away)
        text += "HETATM  90{} ZN    ZN B{:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00          ZN\n".format(k, k + 1, *zn)
    got = roles(set_hydrogen_bond_roles(text, as_pdbqt(text)))
    assert (got["HIS", "ND1"], got["HIS", "NE2"]) == (ACCEPTOR, ACCEPTOR)


def test_the_backbone_of_a_modified_residue_follows_the_same_rule():
    pdb = peptide("SGG").replace("SER", "SEP")
    got = roles(set_hydrogen_bond_roles(pdb, as_pdbqt(pdb)))
    assert (got["SEP", "N"], got["SEP", "O"]) == (DONOR, ACCEPTOR)


def test_phosphate_loses_the_hydrogen_that_the_converter_added():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("OCC(O)COP(=O)([O-])[O-]"))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    heavy = Chem.RemoveHs(mol)
    x = heavy.GetConformer().GetPositions()
    pdb = "".join("HETATM{:5d}  {:<3s} LIG X   1    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00           {}\n".format(
        a.GetIdx() + 1, f"{a.GetSymbol()}{a.GetIdx()}", *x[a.GetIdx()], a.GetSymbol()) for a in heavy.GetAtoms())
    text = as_pdbqt(pdb)
    for name in ("O0", "O8"):                       # a hydroxyl group and a phosphate oxygen
        text = with_hydrogen(text, "LIG", name)
    got = roles(set_hydrogen_bond_roles(pdb, text))
    assert got["LIG", "O0"] == BOTH
    assert [got["LIG", n] for n in ("O7", "O8", "O9")] == [ACCEPTOR] * 3


def test_roles_of_the_caller_take_precedence():
    pdb = peptide("GEG")
    residue = next((ln[21], ln[22:27].strip()) for ln in pdb.splitlines() if ln[17:20] == "GLU")
    got = roles(set_hydrogen_bond_roles(pdb, as_pdbqt(pdb), {(*residue, "OE1"): (True, True)}))
    assert (got["GLU", "OE1"], got["GLU", "OE2"]) == (BOTH, ACCEPTOR)
    with pytest.raises(KeyError):
        set_hydrogen_bond_roles(pdb, as_pdbqt(pdb), {("Z", "9", "OE1"): (True, True)})


def test_a_pdbqt_of_other_atoms_is_refused():
    pdb = peptide("GEG")
    with pytest.raises(ValueError, match="heavy atoms"):
        set_hydrogen_bond_roles(pdb, "".join(as_pdbqt(pdb).splitlines(keepends=True)[1:]))
    moved = as_pdbqt(pdb).splitlines(keepends=True)
    moved[0] = moved[0][:30] + "  99.000" + moved[0][38:]
    with pytest.raises(ValueError, match="not those"):
        set_hydrogen_bond_roles(pdb, "".join(moved))


def test_roles_of_a_cofactor_come_from_its_structure():
    from rdkit import Chem

    mol = Chem.MolFromSmiles("NC(=O)c1ccc[n+](C)c1.OC(=O)CN")
    got = {(a.GetSymbol(), a.GetIdx()): roles_of_molecule(mol)[a.GetIdx()] for a in mol.GetAtoms()
           if a.GetSymbol() in "NO"}
    assert got["N", 0] == (False, True)             # amide
    assert got["O", 2] == (True, False)             # carbonyl
    assert got["N", 7] == (False, False)            # pyridinium
    assert got["O", 10] == got["O", 12] == (True, False)      # carboxylate, drawn as an acid
    assert got["N", 14] == (False, True)            # ammonium, drawn as an amine


@pytest.mark.skipif(shutil.which("obabel") is None, reason="needs Open Babel")
def test_the_whole_conversion_gives_the_same_roles(tmp_path):
    from pairzyme.docking.receptor_prep import receptor_pdb_to_pdbqt

    src = tmp_path / "receptor.pdb"
    expected = {"D": {("ASP", "OD1"): ACCEPTOR, ("ASP", "OD2"): ACCEPTOR}, "E": {("GLU", "OE1"): ACCEPTOR, ("GLU", "OE2"): ACCEPTOR},
                "K": {("LYS", "NZ"): DONOR}, "R": {("ARG", "NE"): DONOR}, "W": {("TRP", "NE1"): DONOR},
                "H": {("HIS", "ND1"): ACCEPTOR, ("HIS", "NE2"): DONOR}}
    for letter, wanted in expected.items():
        src.write_text(peptide(f"G{letter}G") + "END\n")
        got = roles(receptor_pdb_to_pdbqt(src, tmp_path / "receptor.pdbqt", strip=False).read_text())
        assert {k: got[k] for k in wanted} == wanted
