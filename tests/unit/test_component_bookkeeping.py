"""No component, bond or charge may disappear between curation, selection and mdflow input."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.mdflow_input import build_mdflow_input
from pairzyme.pose_select import Pose, smiles_graph, write_complex
from pairzyme.receptor.cofactor_state import build_cofactor_state
from pairzyme.receptor.curator import curate_receptor

DMAPP = "CC(C)=CCOP(=O)([O-])OP(=O)([O-])[O-]"


def _atom(serial, name, resname, chain, resseq, xyz, element, record="ATOM", alt=" ", occ=1.0):
    return (f"{record:<6s}{serial:5d}  {name:<3s}{alt}{resname:>3s} {chain}{resseq:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}  0.00          {element:>2s}")


def _residue(serial, resname, chain, resseq, origin):
    xyz = np.array(origin, float)
    return [_atom(serial + k, name, resname, chain, resseq, xyz + d, el)
            for k, (name, d, el) in enumerate((
                ("N", (0, 0, 0), "N"), ("CA", (1.2, 0.9, 0), "C"),
                ("C", (2.4, 0.2, 0.3), "C"), ("O", (2.6, -1.0, 0.8), "O")))]


def _conects(path):
    pairs = set()
    for line in path.read_text().splitlines():
        if line.startswith("CONECT"):
            s = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5)]
            pairs |= {tuple(sorted((s[0], t))) for t in s[1:]}
    return pairs


@pytest.fixture
def holo(tmp_path):
    """Protein, a cofactor with CONECT records, an ion bound to Asp and an additive."""
    lines = [*_residue(1, "GLY", "A", 1, (0, 0, 0)), *_residue(5, "ASP", "A", 2, (3.8, 0, 0)),
             _atom(9, "OD1", "ASP", "A", 2, (5, 3, 0), "O"),
             _atom(10, "C1", "NAD", "A", 90, (9, 9, 9), "C", "HETATM"),
             _atom(11, "O1", "NAD", "A", 90, (10.4, 9, 9), "O", "HETATM"),
             _atom(12, "MG", "MG", "A", 91, (5, 5, 0), "MG", "HETATM"),
             _atom(13, "C1", "BME", "A", 92, (20, 0, 0), "C", "HETATM"),
             _atom(14, "O1", "BME", "A", 92, (21.4, 0, 0), "O", "HETATM"),
             "CONECT    9   12", "CONECT   10   11", "CONECT   12    9", "CONECT   13   14", "END"]
    path = tmp_path / "holo.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_dropping_a_residue_keeps_the_other_bonds(holo, tmp_path):
    kwargs = dict(source_mode="apo", pocket_center=(0, 0, 0))
    res = curate_receptor(holo, tmp_path / "a", drop_resnames=["BME"], **kwargs)
    assert _conects(res.receptor_pdb) == {(10, 11)}
    assert "BME" not in res.receptor_pdb.read_text()


def test_dropping_an_absent_residue_is_an_error(holo, tmp_path):
    with pytest.raises(ValueError, match="ZZZ"):
        curate_receptor(holo, tmp_path / "a", source_mode="apo", pocket_center=(0, 0, 0), drop_resnames=["ZZZ"])


def test_removed_residues_are_reported(holo, tmp_path):
    """Only residues named by --drop-resname go; all others stay and are named in the output."""
    args = ["curate", "--pdb", str(holo), "--mode", "apo", "--pocket-center", "0,0,0", "--out"]

    def residues(out):
        text = (tmp_path / out / "receptor.pdb").read_text()
        return {ln[17:20].strip() for ln in text.splitlines() if ln.startswith("HETATM")}
    r = CliRunner().invoke(cli, [*args, str(tmp_path / "a")])
    assert r.exit_code == 0, r.output
    pocket = json.loads((tmp_path / "a" / "pocket.json").read_text())
    assert pocket["other_residues_removed"] == {} and pocket["static_entities_kept"] == ["BME", "MG", "NAD"]
    assert residues("a") == {"BME", "MG", "NAD"} and "BME, MG, NAD" in r.output and "--drop-resname" in r.output
    r = CliRunner().invoke(cli, [*args, str(tmp_path / "b"), "--drop-resname", "BME"])
    assert r.exit_code == 0, r.output
    pocket = json.loads((tmp_path / "b" / "pocket.json").read_text())
    assert pocket["other_residues_removed"] == {"BME": 2} and residues("b") == {"MG", "NAD"}


def _with_disulfide(record):
    return [record, *_residue(1, "CYS", "A", 1, (0, 0, 0)), _atom(5, "SG", "CYS", "A", 1, (0, 4, 0), "S"),
            *_residue(6, "CYS", "A", 7, (9, 0, 0)), _atom(10, "SG", "CYS", "A", 7, (2.05, 4, 0), "S")]


SSBOND = "SSBOND   1 CYS A    1    CYS A    7"


def test_disulfide_survives_curation_and_reaches_mdflow(tmp_path):
    src = tmp_path / "ss.pdb"
    src.write_text("\n".join([*_with_disulfide(SSBOND), "CONECT    5   10", "CONECT   10    5", "END"]) + "\n")
    res = curate_receptor(src, tmp_path / "a", source_mode="apo", pocket_center=(0, 0, 0), chain="A")
    text = res.receptor_pdb.read_text()
    assert text.startswith(SSBOND) and _conects(res.receptor_pdb) == {(5, 10)}
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"complex": str(res.receptor_pdb), "protein": {"chains": ["A"]}}))
    m = build_mdflow_input(spec, tmp_path / "md")
    assert m["disulfides"] == [["CYS A:1", "CYS A:7"]]
    first = (tmp_path / "md" / "complex_md.pdb").read_text().splitlines()[0]
    # mdflow reads the columns of the PDB format
    assert (first[:6], first[11:14], first[15], first[17:21], first[25:28], first[29], first[31:35]) == (
        "SSBOND", "CYS", "A", "   1", "CYS", "A", "   7")


def test_undeclared_disulfide_stops_mdflow_input(tmp_path):
    src = tmp_path / "ss.pdb"
    src.write_text("\n".join([*_with_disulfide("REMARK"), "END"]) + "\n")
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"complex": str(src), "protein": {"chains": ["A"]}}))
    with pytest.raises(ValueError, match="bonding distance"):
        build_mdflow_input(spec, tmp_path / "md")


def test_modified_amino_acid_is_not_cut_out_of_the_chain(tmp_path):
    src = tmp_path / "kcx.pdb"
    kcx = [ln.replace("ATOM  ", "HETATM") for ln in _residue(5, "KCX", "A", 2, (3.8, 0, 0))]
    src.write_text("\n".join([*_residue(1, "GLY", "A", 1, (0, 0, 0)), *kcx, "END"]) + "\n")
    with pytest.raises(ValueError, match="KCX.*modified amino acid"):
        curate_receptor(src, tmp_path / "a", source_mode="apo", pocket_center=(0, 0, 0))
    res = curate_receptor(src, tmp_path / "b", source_mode="apo", pocket_center=(0, 0, 0), keep_static=["KCX"])
    assert "KCX" in res.receptor_pdb.read_text()


def test_one_alternate_location_is_kept(tmp_path):
    src = tmp_path / "alt.pdb"
    src.write_text("\n".join([
        *_residue(1, "SER", "A", 1, (0, 0, 0)),
        _atom(5, "OG", "SER", "A", 1, (1, 3, 0), "O", alt="A", occ=0.3),
        _atom(6, "OG", "SER", "A", 1, (1, 0, 3), "O", alt="B", occ=0.7), "END"]) + "\n")
    res = curate_receptor(src, tmp_path / "a", source_mode="apo", pocket_center=(0, 0, 0))
    og = [ln for ln in res.receptor_pdb.read_text().splitlines() if ln[12:16].strip() == "OG"]
    assert len(og) == 1 and og[0][16] == " " and float(og[0][46:54]) == 3.0


@pytest.mark.parametrize("smiles", [
    "CC(C)=CCC/C(C)=C/COP(=O)(O)OP(=O)(O)O",
    "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O",
    "OC(=O)CC(O)(CC(=O)O)C(=O)O", "OS(=O)(=O)c1ccccc1", DMAPP, "[Mg+2]",
])
def test_bonds_and_charges_follow_the_smiles_for_any_conformer(smiles):
    """The conformer is made from the same molecule, so each bond and charge has one right place."""
    for seed in range(1, 11):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        xyz = np.round(mol.GetConformer().GetPositions(), 3)
        bonds, charges = smiles_graph([a.GetSymbol() for a in mol.GetAtoms()], xyz, smiles)
        back, ref = _molecule_of(mol, bonds, charges), Chem.MolFromSmiles(smiles)
        assert Chem.MolToSmiles(back, isomericSmiles=False) == Chem.MolToSmiles(ref, isomericSmiles=False)
        assert back.HasSubstructMatch(ref, useChirality=True)
        order = {b[:2]: b[2] for b in bonds}
        for b in mol.GetBonds():
            pair = tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
            assert order.pop(pair) == b.GetBondTypeAsDouble() or (b.GetIsAromatic() and pair not in order)
        assert not order
        assert charges == {a.GetIdx(): a.GetFormalCharge() for a in mol.GetAtoms() if a.GetFormalCharge()}


def _molecule_of(mol, bonds, charges):
    """The elements and positions of ``mol`` with the given bonds and charges, without hydrogens."""
    back = Chem.RWMol()
    for a in mol.GetAtoms():
        new = Chem.Atom(a.GetAtomicNum())
        new.SetFormalCharge(charges.get(a.GetIdx(), 0))
        new.SetNoImplicit(True)
        back.AddAtom(new)
    for i, j, order in bonds:
        back.AddBond(i, j, Chem.BondType.values[order])
    back = back.GetMol()
    back.AddConformer(Chem.Conformer(mol.GetConformer()))
    Chem.SanitizeMol(back)
    Chem.AssignStereochemistryFrom3D(back)
    return Chem.RemoveHs(back)


@pytest.mark.parametrize("smiles", [
    "OP(=O)(O)OC1C(OP(=O)(O)O)C(OP(=O)(O)O)C(OP(=O)(O)O)C(OP(=O)(O)O)C1OP(=O)(O)O",       # 559872 matches
    "OP(=O)(O)OCC(COP(=O)(O)O)(COP(=O)(O)O)COP(=O)(O)O",      # 31104 matches
])
def test_molecule_with_many_equal_atoms_is_matched_in_any_atom_order(smiles):
    for seed in range(1, 6):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        mol = Chem.RenumberAtoms(mol, np.random.default_rng(seed).permutation(mol.GetNumAtoms()).tolist())
        bonds, charges = smiles_graph([a.GetSymbol() for a in mol.GetAtoms()], mol.GetConformer().GetPositions(), smiles)
        assert set(bonds) == {(*sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())), int(b.GetBondTypeAsDouble()))
                              for b in mol.GetBonds()} and not charges


def _pdb_of(smiles, resname, chain, resseq, first, shift):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    count, out = {}, []
    for k, (a, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions() + shift)):
        el = a.GetSymbol().upper()
        count[el] = count.get(el, 0) + 1
        out.append(_atom(first + k, f"{el}{count[el]}", resname, chain, resseq, p, el, "HETATM"))
    return out


def test_add_ligand_conect_treats_each_copy_and_keeps_other_bonds(tmp_path):
    a = _pdb_of(DMAPP, "DMA", "L", 1, 1, (0, 0, 0))
    b = _pdb_of(DMAPP, "DMA", "M", 1, 1 + len(a), (30, 0, 0))
    n = len(a) + len(b)
    other = [_atom(n + 1, "C1", "NAD", "N", 1, (60, 0, 0), "C", "HETATM"),
             _atom(n + 2, "O1", "NAD", "N", 1, (61.4, 0, 0), "O", "HETATM")]
    src, out = tmp_path / "in.pdb", tmp_path / "out.pdb"
    src.write_text("\n".join([*a, *b, *other, f"CONECT{n + 1:5d}{n + 2:5d}", "END"]) + "\n")
    r = CliRunner().invoke(cli, ["add-ligand-conect", "--pdb-in", str(src), "--pdb-out", str(out),
                                 "--residue", f"DMA:{DMAPP}"])
    assert r.exit_code == 0, r.output
    pairs = _conects(out)
    assert (n + 1, n + 2) in pairs
    assert len(pairs) == 2 * (len(a) - 1) + 1  # an acyclic ligand has n - 1 bonds
    text = [ln for ln in out.read_text().splitlines() if ln.startswith("HETATM")]
    assert [sum(ln[78:80] == "1-" for ln in text if ln[21] == c) for c in "LMN"] == [3, 3, 0]


def test_add_ligand_conect_stops_when_the_smiles_does_not_match(tmp_path):
    src, out = tmp_path / "in.pdb", tmp_path / "out.pdb"
    src.write_text("\n".join([*_pdb_of("CCO", "LIG", "X", 1, 1, (0, 0, 0)), "END"]) + "\n")
    args = ["add-ligand-conect", "--pdb-in", str(src), "--pdb-out", str(out), "--residue", "LIG:CCN"]
    r = CliRunner().invoke(cli, args)
    assert r.exit_code != 0 and not out.exists()
    r = CliRunner().invoke(cli, [*args, "--distance-bonds"])
    assert r.exit_code == 0 and "single bonds only" in r.output


def test_selected_pose_keeps_receptor_bonds_and_unique_serials(tmp_path):
    rec = tmp_path / "rec.pdb"
    # serials with a gap, as after removing a residue
    rec.write_text("\n".join([
        *_residue(1, "GLY", "A", 1, (40, 40, 40)), "TER",
        _atom(900, "C1", "NAD", "B", 1, (50, 0, 0), "C", "HETATM"),
        _atom(901, "O1", "NAD", "B", 1, (51.4, 0, 0), "O", "HETATM"), "CONECT  900  901", "END"]) + "\n")
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    heavy = Chem.RemoveHs(mol)
    pose = Pose("x", 1, 1, -5.0, "CCO", heavy, [0, 1, 2])
    out = tmp_path / "c.pdb"
    write_complex(pose, rec, out)
    serials = [int(ln[6:11]) for ln in out.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]
    assert len(set(serials)) == len(serials)
    assert (900, 901) in _conects(out) and len(_conects(out)) == 1 + 8
    with pytest.raises(ValueError, match="chain 'B'"):
        write_complex(pose, rec, tmp_path / "d.pdb", chain="B")


def _complex(tmp_path, ligands, components, **extra):
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join([*_residue(1, "GLY", "A", 1, (0, 0, 0)), *ligands, "END"]) + "\n")
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"complex": "complex.pdb", "protein": {"chains": ["A"]},
                                    "components": components, **extra}))
    return spec


def test_unlisted_metal_stops_mdflow_input(tmp_path):
    ligands = [*_pdb_of("CCO", "LIG", "X", 1, 10, (9, 9, 9)),
               _atom(80, "MG", "MG", "M", 1, (20, 0, 0), "MG", "HETATM")]
    lig = {"from": {"chain": "X"}, "smiles": "CCO"}
    with pytest.raises(ValueError, match="MG M:1"):
        build_mdflow_input(_complex(tmp_path, ligands, [lig]), tmp_path / "a")
    m = build_mdflow_input(_complex(tmp_path, ligands, [lig], omit=[{"resname": "MG"}]), tmp_path / "b")
    assert m["omitted_residues"] == ["MG M:1"]
    with pytest.raises(ValueError, match="match nothing"):
        build_mdflow_input(_complex(tmp_path, ligands[:-1], [lig], omit=[{"resname": "MG"}]), tmp_path / "c")


def test_two_ions_and_two_copies_of_a_ligand(tmp_path):
    ligands = [*_pdb_of("CCO", "LIG", "X", 1, 10, (9, 9, 9)), *_pdb_of("CCO", "LIG", "X", 2, 30, (19, 9, 9)),
               _atom(80, "MG", "MG", "M", 1, (20, 0, 0), "MG", "HETATM"),
               _atom(81, "MG", "MG", "M", 2, (24, 0, 0), "MG", "HETATM")]
    comps = [{"from": {"chain": "X", "resseq": k}, "smiles": "CCO"} for k in (1, 2)]
    comps += [{"from": {"chain": "M", "resseq": k}, "smiles": "[Mg+2]"} for k in (1, 2)]
    m = build_mdflow_input(_complex(tmp_path, ligands, comps), tmp_path / "a")
    files = {c["pdb"] for c in m["components"]}
    assert len(files) == 4 and all((tmp_path / "a" / f).is_file() for f in files)
    z = {ln[38:46] for f in files if "MG" in f for ln in [(tmp_path / "a" / f).read_text()]}
    assert len({(tmp_path / "a" / f).read_text() for f in files}) == 4 and z
    assert m["net_charge_ligands"] == 4
    comps[1]["smiles"] = "CC[O-]"
    with pytest.raises(ValueError, match="share the residue name LIG"):
        build_mdflow_input(_complex(tmp_path, ligands, comps), tmp_path / "b")


def test_cofactor_state_that_only_removes_atoms(tmp_path):
    """Diphosphate from DMAPP: no atom is added, so nothing is embedded or minimised."""
    path = tmp_path / "in.pdb"
    heavy = [ln for ln in _pdb_of(DMAPP, "DMA", "L", 1, 10, (9, 9, 9)) if ln[76:78].strip() != "H"]
    path.write_text("\n".join([*_residue(1, "GLY", "A", 1, (0, 0, 0)), *heavy, "END"]) + "\n")
    names = [ln[12:16].strip() for ln in heavy][5:]
    table = tmp_path / "map.csv"
    # DMAPP order: O5 P6 (=O7)(O8) O9 P10 (=O11)(O12) O13; target order: O P (=O)(O) O P (=O)(O) O
    table.write_text("crystal_atom,target_index\n" + "".join(f"{n},{i}\n" for i, n in enumerate(names)))
    rep = build_cofactor_state(path, "L", 1, "DMA", "[O-]P(=O)([O-])OP(=O)([O-])[O-]",
                               tmp_path / "out.pdb", "PPI", mapping_csv=table)
    assert rep["added_atoms"] == [] and len(rep["removed_atoms"]) == 5 and rep["stereo"]["ok"]


def test_cofactor_with_amino_acid_atom_names_is_not_part_of_the_chain(tmp_path):
    """SAM and SAH contain N, CA and C; only a peptide bond makes a residue part of the chain."""
    from pairzyme.docking.assembly import load_components, parse_entry
    from pairzyme.validation.qmmm_oracle import chain_residues

    smiles = "NC(C=O)CCSC"
    atoms = _pdb_of(smiles, "SAM", "A", 301, 40, (30, 0, 0))
    names = {0: "N  ", 1: "CA ", 2: "C  "}
    atoms = [ln[:13] + names.get(k, ln[13:16]) + ln[16:] for k, ln in enumerate(atoms)]
    protein = [*_residue(1, "GLY", "A", 1, (0, 0, 0)), *_residue(5, "ASP", "A", 2, (3.8, 0, 0))]
    assert chain_residues([*protein, *atoms]) == {"GLY A   1 ", "ASP A   2 "}
    mapped = "[NH2:1][CH:2]([CH:3]=[O:4])[CH2:5][CH2:6][S:7][CH3:8]"
    (comp,) = load_components("R", [parse_entry("receptor:A:301")], mapped, "\n".join([*protein, *atoms]), seed_state=True)
    assert not comp.linked and comp.names[0] == "N"
    # it is a component for mdflow, and curation keeps or reports it like any other cofactor
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join([*protein, *atoms, "END"]) + "\n")
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"complex": "complex.pdb", "protein": {"chains": ["A"]}, "components": [
        {"from": {"chain": "A", "resseq": 301}, "smiles": smiles}]}))
    assert build_mdflow_input(spec, tmp_path / "a")["components"][0]["resname"] == "SAM"
    res = curate_receptor(path, tmp_path / "b", source_mode="apo", pocket_center=(0, 0, 0), keep_static=["MG"])
    pocket = json.loads((tmp_path / "b" / "pocket.json").read_text())
    assert pocket["static_entities_kept"] == ["SAM"] and pocket["other_residues_removed"] == {}
    assert [ln for ln in res.receptor_pdb.read_text().splitlines() if ln[17:20] == "SAM"] == atoms


def test_water_of_the_reaction_uses_the_water_model(tmp_path):
    water = _pdb_of("O", "HOH", "Y", 1, 60, (12, 0, 0))
    ligands = [*_pdb_of("CCO", "LIG", "X", 1, 10, (9, 9, 9)), *water]
    comps = [{"from": {"chain": "X"}, "smiles": "CCO"}, {"from": {"chain": "Y"}, "smiles": "O", "resname": "HOH"}]
    m = build_mdflow_input(_complex(tmp_path, ligands, comps, restraints=[
        {"atoms": ["X:1@O1", "Y:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}]), tmp_path / "a")
    assert m["components"][1]["parameters"] == {"force_field_water": True}
    lines = [ln for ln in (tmp_path / "a" / "complex_md.pdb").read_text().splitlines() if ln[17:20] == "WAT"]
    assert len(lines) == 1 and lines[0][12:16].strip() == lines[0][76:78].strip() == "O"
    request = json.loads((tmp_path / "a" / "restraints.request.json").read_text())
    assert request[0]["atoms"][1]["selector"] == "Y:1@O"
    assert not any("WAT" in step for step in m["next"])
