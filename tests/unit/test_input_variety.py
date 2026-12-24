"""Inputs that differ from the usual single-chain, single-copy, hand-prepared PDB."""
from __future__ import annotations

import json
import time

import gemmi
import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.aam.minimal_change import map_minimal_change
from pairzyme.docking import assembly as asm
from pairzyme.docking.assembly import AssemblySpec, parse_entry, run_assembly
from pairzyme.docking.cofactor_inject import extract_cofactor_to_sdf
from pairzyme.docking.reactive_distance import compute_reactive_distance
from pairzyme.handoff import prepare_handoff
from pairzyme.ligand_conect import add_ligand_conect
from pairzyme.mdflow_input import _restore_names, build_mdflow_input
from pairzyme.receptor.curator import curate_receptor
from pairzyme.validation.structure_check import validate_complex, validate_component


def atom(i, name, res, chain, n, xyz, el, record="HETATM", icode=" ", alt=" ", occ=1.0, q=""):
    field = f"{name:<4s}" if len(el) == 2 else f" {name:<3s}"
    return (f"{record:<6s}{i:5d} {field}{alt}{res:>3s} {chain}{n:4d}{icode}   "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}  0.00          {el:>2s}{q}\n")


PROTEIN = atom(1, "CA", "ALA", "A", 1, (25, 25, 25), "C", record="ATOM")


def methanol(chain="Q", number=7, icode=" ", first=2, at=(0, 0, 0)):
    return (atom(first, "C1", "MOH", chain, number, at, "C", icode=icode)
            + atom(first + 1, "O1", "MOH", chain, number, (at[0] + 1.4, *at[1:]), "O", icode=icode))


def water(chain="W", number=8, i=9, at=(6, 0, 0)):
    return atom(i, "O", "HOH", chain, number, at, "O")


def put(path, text):
    path.write_text(text)
    return path


def sdf(path, *smiles):
    with Chem.SDWriter(str(path)) as w:
        for smi in smiles:
            mol = Chem.AddHs(Chem.MolFromSmiles(smi))
            AllChem.EmbedMolecule(mol, randomSeed=42)
            w.write(mol)
    return path


SAME = {"R": "[CH3:1][OH:2].[OH2:3]", "P": "[CH3:1][OH:2].[OH2:3]"}


def spec(tmp_path, receptor, states, mapped=SAME, out="out", **kwargs):
    receptors = receptor if isinstance(receptor, dict) else {"R": receptor, "P": receptor}
    return AssemblySpec(states={s: [parse_entry(e) for e in v] for s, v in states.items()}, mapped_smiles=mapped,
                        receptors=receptors, out_dir=tmp_path / out, pocket_center=(0, 0, 0),
                        pocket_size=(20, 20, 20), n_seeds=1, n_conformers=3, **kwargs)


# ---------------------------------------------------------------- atom mapping


def test_mapping_is_one_to_one_when_rings_and_branches_have_the_same_edges():
    res = map_minimal_change("CC12CCC1C2>>C12C3C1C23.CC")
    r, p = (Chem.MolFromSmiles(x) for x in res.mapped_rxn.split(">>"))
    numbers = [sorted(a.GetAtomMapNum() for a in m.GetAtoms()) for m in (r, p)]
    assert numbers[0] == numbers[1] == [1, 2, 3, 4, 5, 6]
    assert res.n_bonds_changed == 4         # the optimum over all 720 pairings


def test_isotope_label_is_followed():
    res = map_minimal_change("CC[18OH].O>>CCO.[18OH2]")
    r, p = (Chem.MolFromSmiles(x) for x in res.mapped_rxn.split(">>"))
    (a,), (b,) = ([x.GetAtomMapNum() for x in m.GetAtoms() if x.GetIsotope() == 18] for m in (r, p))
    assert a == b and res.n_bonds_changed == 2


def test_phosphoryl_transfer_between_nucleotides_is_mapped_in_time():
    """ATP + CMP: a search without a lower limit does not end within a minute."""
    ribose = "OC[C@H]1O[C@@H](%s)[C@H](O)[C@@H]1O"
    a, c = ribose % "n2cnc3c(N)ncnc32", ribose % "n2ccc(N)nc2=O"

    def chain(n):
        return "[O-]P(=O)([O-])" + "OP(=O)([O-])" * (n - 1)
    start = time.monotonic()
    res = map_minimal_change(f"{chain(3)}{a}.{chain(1)}{c}>>{chain(2)}{a}.{chain(2)}{c}")
    assert time.monotonic() - start < 20
    assert res.n_bonds_changed == 2 and res.n_unmapped == 0


# ---------------------------------------------------------------- assembly


def test_conditions_hold_for_molecules_that_are_all_in_the_receptor(tmp_path):
    text = PROTEIN + atom(2, "C1", "CLM", "Q", 7, (0, 0, 0), "C") + atom(3, "CL1", "CLM", "Q", 7, (1.78, 0, 0), "CL")
    mapped = {"R": "[CH3:1][Cl:2].[OH-:3]", "P": "[CH3:1][OH:3].[Cl-:2]"}
    states = {"R": ["receptor:Q:7", "receptor:W:8"],
              "P": [{"sdf": sdf(tmp_path / "m.sdf", "CO"), "resname": "MOH"},
                    {"sdf": sdf(tmp_path / "c.sdf", "[Cl-]"), "resname": "CLI"}]}
    far = put(tmp_path / "far.pdb", text + water(at=(-9, 0, 0)) + "END\n")
    with pytest.raises(RuntimeError, match="9.00 A apart"):
        run_assembly(spec(tmp_path, far, states, mapped, "a"))
    near = put(tmp_path / "near.pdb", text + water(at=(-3, 0, 0)) + "END\n")
    assert run_assembly(spec(tmp_path, near, states, mapped, "b", angles=((3, 1, 2, 150.0),)))["status"] == "success"
    side = put(tmp_path / "side.pdb", text + water(at=(0, 3, 0)) + "END\n")
    with pytest.raises(RuntimeError, match="angle 3-1-2 is 90 degrees"):
        run_assembly(spec(tmp_path, side, states, mapped, "c", angles=((3, 1, 2, 150.0),)))


def test_receptors_of_two_states(tmp_path):
    seed = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    states = {"R": ["receptor:Q:7", "receptor:W:8"],
              "P": [{"residue": "X:1", "resname": "MOH", "sdf": sdf(tmp_path / "m.sdf", "CO")},
                    {"residue": "Y:1", "resname": "WTR", "sdf": sdf(tmp_path / "w.sdf", "O")}]}
    moved = put(tmp_path / "moved.pdb", PROTEIN.replace("  25.000  25.000", " 100.000  25.000") + "END\n")
    with pytest.raises(ValueError, match="not superposed"):
        run_assembly(spec(tmp_path, {"R": seed, "P": moved}, states, out="a"))
    renamed = put(tmp_path / "renamed.pdb", moved.read_text().replace("ALA A   1", "ALA C 301"))
    with pytest.raises(ValueError, match="not superposed"):         # whatever its chain and numbers
        run_assembly(spec(tmp_path, {"R": seed, "P": renamed}, states, out="a"))
    # an ion that has the number of a seed molecule is not that molecule
    ion = put(tmp_path / "ion.pdb", PROTEIN + atom(5, "ZN", "ZN", "Q", 7, (12, 12, 12), "ZN") + "END\n")
    s = run_assembly(spec(tmp_path, {"R": seed, "P": ion}, states, out="b"))
    assert " ZN " in open(s["final_candidate"]["complex_pdb_by_state"]["P"]).read()
    # and no molecule is written over it
    states["P"][0]["residue"] = "Q:7"
    with pytest.raises(ValueError, match="Q:7 is ZN in the receptor"):
        run_assembly(spec(tmp_path, {"R": seed, "P": ion}, states, out="c"))
    both = put(tmp_path / "both.pdb", seed.read_text().replace("END\n", "") + atom(12, "ZN", "ZN", "Z", 1, (12, 12, 12), "ZN"))
    states["P"][0]["residue"] = "Z:1"
    with pytest.raises(ValueError, match="Z:1 is ZN in the receptor"):
        run_assembly(spec(tmp_path, both, states, out="d"))


def test_residues_of_the_other_receptor_may_have_other_numbers(tmp_path):
    seed = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    other = put(tmp_path / "p.pdb", PROTEIN + methanol("L", 19) + water("N", 20) + "END\n")
    s = run_assembly(spec(tmp_path, {"R": seed, "P": other}, {
        "R": ["receptor:Q:7", "receptor:W:8"], "P": ["receptor:N:20", "receptor:L:19"]}))
    assert [c["resname"] for c in s["final_candidate"]["components_by_state"]["P"]] == ["HOH", "MOH"]


@pytest.mark.parametrize("swap", [False, True])
def test_equivalent_atoms_are_tried_for_an_angle(tmp_path, swap):
    """The order of two equal carbons in the receptor does not decide whether an angle is met."""
    carbons = [("C1", (0, 0, 0)), ("C2", (1.54, 0, 0))]
    text = PROTEIN + "".join(atom(2 + i, n, "ETH", "Q", 7, p, "C") for i, (n, p) in enumerate(carbons[::-1 if swap else 1]))
    receptor = put(tmp_path / "r.pdb", text + water(at=(-3, 0, 0)) + "END\n")
    mapped = {s: "[CH3:1][CH3:2].[OH2:3]" for s in "RP"}
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}, mapped, angles=((3, 1, 2, 150.0),)))
    assert s["status"] == "success"


def test_other_state_recognises_residues_without_sdf(tmp_path):
    receptor = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    assert [c["residue"] for c in s["final_candidate"]["components_by_state"]["P"]] == ["Q:7", "W:8"]


def test_change_of_the_recorded_state_is_reported(tmp_path):
    text = PROTEIN + atom(2, "C1", "MOH", "Q", 7, (0, 0, 0), "C") + atom(3, "O1", "MOH", "Q", 7, (1.4, 0, 0), "O", q="1-")
    receptor = put(tmp_path / "r.pdb", text + water() + "END\n")
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    assert s["search"]["receptor_state_changes"] == [
        {"residue": "Q:7", "formal_charge": {"receptor": -1, "smiles": 0}}]


@pytest.mark.parametrize("selector, icode, number, chain", [
    ("receptor: :-7", " ", -7, " "), ("receptor::-7", " ", -7, " "), ("receptor:Q:7A", "A", 7, "Q")])
def test_blank_chain_negative_number_and_insertion_code(tmp_path, selector, icode, number, chain):
    text = PROTEIN + methanol(chain, number, icode) + water()
    if icode != " ":
        text += methanol(chain, number, " ", 20, (0, 9, 0))         # the same number without the code
    receptor = put(tmp_path / "r.pdb", text + "END\n")
    entries = [selector, "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    assert s["status"] == "success"
    for state in "RP":
        final = s["final_candidate"]
        assert final["components_by_state"][state][0]["residue"] == f"{chain.strip()}:{number}{icode.strip()}"
        lines = [ln for ln in open(final["complex_pdb_by_state"][state]) if ln[17:20] == "MOH"]
        # the molecule of the build, near y = 0, is the one that gets hydrogens; the other stays as it was
        built = [ln for ln in lines if ln[76:78].strip() == "H"]
        assert len(built) == 4 and {ln[21:27] for ln in built} == {f"{chain}{number:4d}{icode}"}
        assert max(abs(float(ln[38:46])) for ln in lines if ln[21:27] == built[0][21:27]) < 2.0
        others = [ln for ln in lines if ln[21:27] != built[0][21:27]]
        assert [float(ln[38:46]) for ln in others] == ([] if icode == " " else [9.0, 9.0])
    with pytest.raises(ValueError, match="CHAIN:RESSEQ"):
        parse_entry("receptor:Q")


def _l_residue(path, name, side_chain):
    """An L residue with real bond lengths and no hydrogens, as in a crystal structure."""
    mol = Chem.AddHs(Chem.MolFromSmiles(f"N[C@@H]({side_chain})C(=O)NC"))
    AllChem.EmbedMolecule(mol, randomSeed=5)
    AllChem.MMFFOptimizeMolecule(mol)
    names = {0: "N", 1: "CA"}
    c = mol.GetSubstructMatch(Chem.MolFromSmarts("[NX3][CX4]C(=O)NC"))
    names.update({c[2]: "C", c[3]: "O"})
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1 and a.GetIdx() not in c[4:]]
    side = iter(["CB", "OG", "CG2"] if name != "CYS" else ["CB", "SG"])
    xyz = mol.GetConformer().GetPositions()
    return put(path, PROTEIN + "".join(
        atom(2 + n, names.get(i) or next(side), name, "Q", 7, xyz[i], mol.GetAtomWithIdx(i).GetSymbol(), record="ATOM")
        for n, i in enumerate(keep)) + "END\n").read_text()


@pytest.mark.parametrize("name, side", [("SER", "CO"), ("THR", "[C@@H](C)O")])
@pytest.mark.parametrize("named", [True, False])
def test_side_chain_hydroxyl_is_not_taken_for_the_carbonyl(tmp_path, name, side, named):
    """CB-OG and C=O have the same skeleton: a mix-up turns L-serine into D-serine."""
    text = _l_residue(tmp_path / "r.pdb", name, side)
    if not named:
        text = text.replace(" CA  " + name, " CX  " + name)       # then only the bond lengths tell
    smiles = f"[NH2:1][C@@H:2]({side.replace('CO', '[CH2:3][OH:4]')})[CH:5]=[O:6]"
    got = asm.load_components("R", [parse_entry({"residue": "Q:7", "resname": "XRE"})], smiles, text, seed_state=True)[0]
    assert got.names[got.maps[6]] == "O"


def test_copies_follow_the_map_numbers_of_their_sdf(tmp_path):
    a, b = sdf(tmp_path / "a.sdf", "[CH3:10][OH:11]"), sdf(tmp_path / "b.sdf", "[CH3:1][OH:2]")
    states = [parse_entry({"sdf": a, "resname": "MOA"}), parse_entry({"sdf": b, "resname": "MOB"})]
    got = asm.load_components("R", states, "[CH3:1][OH:2].[CH3:10][OH:11]", PROTEIN, seed_state=True)
    assert [sorted(c.maps) for c in got] == [[10, 11], [1, 2]]
    sdf(tmp_path / "a.sdf", "[CH3:10]O"), sdf(tmp_path / "b.sdf", "[CH3:1]O")       # numbers on some atoms only
    got = asm.load_components("R", states, "[CH3:1][OH:2].[CH3:10][OH:11]", PROTEIN, seed_state=True)
    assert [sorted(c.maps) for c in got] == [[10, 11], [1, 2]]


def test_sdf_with_two_records_is_refused(tmp_path):
    from pairzyme.docking.coupled import _read_sdf_explicit_h

    path = sdf(tmp_path / "two.sdf", "CO", "O")
    for read in (asm._read_sdf, _read_sdf_explicit_h):
        with pytest.raises(ValueError, match="several molecules"):
            read(path)


# ---------------------------------------------------------------- curation


def test_metal_and_disulfide_named_only_by_conect(tmp_path):
    text = (PROTEIN + methanol() + atom(4, "MG", "MG", "M", 1, (1.4, 2.1, 0), "MG")
            + atom(5, "SG", "CYS", "A", 2, (0, 9, 0), "S", record="ATOM")
            + atom(6, "SG", "CYS", "B", 3, (2.04, 9, 0), "S", record="ATOM")
            + "CONECT    2    3\nCONECT    4    3\nCONECT    5    6\nEND\n")
    res = curate_receptor(put(tmp_path / "a.pdb", text), tmp_path / "c", source_mode="product", ligand_resnames=["MOH"])
    lines = res.receptor_pdb.read_text().splitlines()
    (link,), (bridge,) = ([ln for ln in lines if ln.startswith(x)] for x in ("LINK", "SSBOND"))
    assert (link[12:16].strip(), link[17:20].strip(), link[42:46].strip(), link[47:50].strip()) == ("MG", "MG", "O1", "MOH")
    assert (bridge[15], bridge[17:21].strip(), bridge[29], bridge[31:35].strip()) == ("A", "2", "B", "3")
    parsed = gemmi.read_pdb_string("\n".join(lines) + "\n")
    assert sorted(c.type.name for c in parsed.connections) == ["Disulf", "MetalC"]


def test_metal_held_by_two_atoms_of_a_residue_keeps_both_contacts(tmp_path):
    text = (PROTEIN + atom(2, "C1", "GOL", "Q", 7, (0, 0, 0), "C") + atom(3, "O1", "GOL", "Q", 7, (1.4, 0, 0), "O")
            + atom(4, "O2", "GOL", "Q", 7, (-1.4, 0, 0), "O") + atom(5, "MG", "MG", "M", 1, (0, 1.6, 0), "MG")
            + "LINK        MG    MG M   1                 O1  GOL Q   7     1555   1555  2.13\n"
            + "CONECT    2    3    4\nCONECT    5    3    4\nEND\n")
    res = curate_receptor(put(tmp_path / "a.pdb", text), tmp_path / "c", source_mode="product", ligand_resnames=["GOL"])
    links = [ln for ln in res.receptor_pdb.read_text().splitlines() if ln.startswith("LINK")]
    assert sorted(ln[42:46].strip() for ln in links) == ["O1", "O2"]


@pytest.mark.parametrize("complete_b, chosen", [(True, "B"), (False, "A")])
def test_alternate_location_is_complete_first_and_then_the_most_occupied(tmp_path, complete_b, chosen):
    text = PROTEIN + atom(2, "C1", "MOH", "Q", 7, (0, 0, 0), "C", alt="A", occ=0.6)
    if not complete_b:
        text += atom(5, "O1", "MOH", "Q", 7, (-1.4, 0, 0), "O", alt="A", occ=0.6)
    text += (atom(3, "C1", "MOH", "Q", 7, (2.8, 0, 0), "C", alt="B", occ=0.4)
             + atom(4, "O1", "MOH", "Q", 7, (1.4, 0, 0), "O", alt="B", occ=0.4) + "END\n")
    res = curate_receptor(put(tmp_path / "a.pdb", text), tmp_path / "c", source_mode="product", ligand_resnames=["MOH"])
    assert json.loads((tmp_path / "c/pocket.json").read_text())["altloc_residues_resolved"] == [f"MOH Q   7 ({chosen})"]
    assert sum(ln[17:20] == "MOH" for ln in res.receptor_pdb.read_text().splitlines()) == 2


@pytest.mark.parametrize("chain", [None, "A"])
def test_several_models_are_refused(tmp_path, chain):
    path = put(tmp_path / "nmr.pdb", f"MODEL        1\n{PROTEIN}ENDMDL\nMODEL        2\n{PROTEIN}ENDMDL\nEND\n")
    with pytest.raises(ValueError, match="holds 2 models"):
        curate_receptor(path, tmp_path / "c", source_mode="apo", pocket_center=(0, 0, 0), chain=chain)


def test_mmcif_chains_with_long_names_stay_apart_and_can_be_selected(tmp_path):
    st = gemmi.read_pdb_string(PROTEIN + "TER\n" + PROTEIN.replace("ALA A", "ALA B").replace("25.000", "35.000") + "END\n")
    st[0][0].name, st[0][1].name = "AA", "BA"
    st.setup_entities()
    path = tmp_path / "long.cif"
    st.make_mmcif_document().write_file(str(path))
    text = curate_receptor(path, tmp_path / "c", source_mode="apo", pocket_center=(0, 0, 0)).receptor_pdb.read_text()
    chains = [ln[20:22] for ln in text.splitlines() if ln.startswith("ATOM")]
    assert len(set(chains)) == 2 and all(c[0] == " " for c in chains)
    for k, (name, x) in enumerate([("AA", 25.0), ("BA", 35.0), (chains[1].strip(), 35.0)]):     # in the file, or written
        one = curate_receptor(path, tmp_path / f"d{k}", source_mode="apo", pocket_center=(0, 0, 0), chain=name).receptor_pdb.read_text()
        assert [float(ln[30:38]) for ln in one.splitlines() if ln.startswith("ATOM")] == [x]


def _chain(names, record=None, start=1, x=0.0):
    """Residues of N, CA, C joined by peptide bonds, 3.8 A apart; `record` overrides ATOM for some names."""
    out, serial = "", start
    for k, name in enumerate(names):
        for atom_name, dx, el in (("N", 0.0, "N"), ("CA", 1.45, "C"), ("C", 2.5, "C")):
            out += atom(serial, atom_name, name, "A", k + 1, (x + 3.8 * k + dx, 20, 20), el, record=(record or {}).get(name, "ATOM"))
            serial += 1
    return out


def test_peptide_bonds_of_a_modified_residue_are_no_obstacle(tmp_path):
    """Deposited files name the bonds of a modified residue in LINK and CONECT."""
    text = _chain(["ALA", "SEP", "GLY"], {"SEP": "HETATM"})
    records = ("LINK         C   ALA A   1                 N   SEP A   2     1555   1555  1.33\n"
               "LINK         C   SEP A   2                 N   GLY A   3     1555   1555  1.33\n")
    path = put(tmp_path / "a.pdb", records + text + "CONECT    3    4\nCONECT    6    7\nEND\n")
    res = curate_receptor(path, tmp_path / "c", source_mode="apo", pocket_center=(0, 0, 0), keep_static=["SEP"])
    assert "SEP" in res.receptor_pdb.read_text() and "LINK" not in res.receptor_pdb.read_text()
    cyclic = put(tmp_path / "b.pdb", text + "CONECT    9    1\nEND\n")
    with pytest.raises(ValueError, match="GLY A:3 C - ALA A:1 N"):
        curate_receptor(cyclic, tmp_path / "d", source_mode="apo", pocket_center=(0, 0, 0), keep_static=["SEP"])


def test_bond_to_a_removed_residue_is_reported(tmp_path):
    text = (_chain(["ALA", "ASN"]) + atom(20, "ND2", "ASN", "A", 2, (5, 22, 20), "N", record="ATOM")
            + atom(21, "C1", "NAG", "B", 1, (5, 23.4, 20), "C") + "CONECT   20   21\nEND\n")
    path = put(tmp_path / "a.pdb", text)
    apo = dict(source_mode="apo", pocket_center=(0, 0, 0))
    res = curate_receptor(path, tmp_path / "c", drop_resnames=["NAG"], **apo)
    assert "NAG" not in res.receptor_pdb.read_text()
    pocket = json.loads((tmp_path / "c/pocket.json").read_text())
    assert pocket["bonds_to_removed_residues"] == ["ASN A:2 ND2 - NAG B:1 C1"]
    assert pocket["other_residues_removed"] == {"NAG": 1}
    # it is not removed without a word, whether it is named as part of the enzyme or not
    for named in ({}, {"keep_static": ["NAG"]}):
        with pytest.raises(ValueError, match="ASN A:2 ND2 - NAG B:1 C1.*--drop-resname"):
            curate_receptor(path, tmp_path / "d", **apo, **named)
        assert not (tmp_path / "d/receptor.pdb").exists()


def test_selenomethionine_becomes_methionine(tmp_path):
    text = _chain(["ALA", "MSE", "GLY"], {"MSE": "HETATM"}) + atom(20, "SE", "MSE", "A", 2, (5.2, 22, 20), "SE")
    res = curate_receptor(put(tmp_path / "a.pdb", text + "CONECT    3    4\nEND\n"), tmp_path / "c", source_mode="apo", pocket_center=(0, 0, 0))
    lines = [ln for ln in res.receptor_pdb.read_text().splitlines() if ln[17:20] == "MET"]
    assert [(ln[:6].strip(), ln[12:16], ln[76:78]) for ln in lines][-1] == ("ATOM", " SD ", " S") and len(lines) == 4
    kept = curate_receptor(tmp_path / "a.pdb", tmp_path / "d", source_mode="apo", pocket_center=(0, 0, 0), keep_static=["MSE"])
    assert "MSE" in kept.receptor_pdb.read_text()


def test_pocket_is_one_copy_of_the_ligand(tmp_path):
    def ligand(chain, x, first):
        return (atom(first, "C1", "LIG", chain, 1, (x, 0, 0), "C")
                + atom(first + 1, "C2", "LIG", chain, 1, (x + 1.5, 0, 0), "C"))
    text = PROTEIN + ligand("X", 0, 10) + ligand("Y", 60, 20) + atom(30, "C1", "COS", "Z", 1, (62, 3, 0), "C")
    path = put(tmp_path / "a.pdb", text + "END\n")

    def pocket(out, **kwargs):
        curate_receptor(path, tmp_path / out, source_mode="analogue", **kwargs)
        d = json.loads((tmp_path / out / "pocket.json").read_text())
        return round(d["pocket_center"][0], 2), round(d["pocket_size"][0], 2), d["other_copies_of_ligand"]
    assert pocket("a", ligand_resnames=["LIG"]) == (0.75, 13.5, ["Y:1"])
    assert pocket("b", ligand_resnames=["LIG"], ligand_residue="Y:1") == (60.75, 13.5, ["X:1"])
    # a second ligand that touches the site belongs to it
    center, size, others = pocket("c", ligand_resnames=["LIG", "COS"], ligand_residue="Y:1")
    assert (center, size, others) == (61.17, 14.0, ["X:1"])
    with pytest.raises(ValueError, match="not one of the ligand residues: X:1, Y:1"):
        pocket("d", ligand_resnames=["LIG"], ligand_residue="Y:2")


def test_the_ligand_that_is_found_is_no_modified_residue_or_additive(tmp_path):
    glycerol = "".join(atom(40 + i, f"C{i}", "GOL", "G", 1, (9 + i, 9, 9), "C") for i in range(9))
    text = _chain(["ALA", "SEP", "GLY"], {"SEP": "HETATM"}) + methanol(first=20) + glycerol + "END\n"
    path = put(tmp_path / "a.pdb", text)
    analogue = dict(source_mode="analogue", keep_static=["SEP"])
    # methanol or glycerol: only the user knows which one is the additive
    with pytest.raises(ValueError, match="MOH Q:7.*GOL G:1.*--ligand"):
        curate_receptor(path, tmp_path / "c", **analogue)
    assert not (tmp_path / "c/receptor.pdb").exists()
    named = curate_receptor(path, tmp_path / "d", ligand_resnames=["MOH"], **analogue)
    kept = named.receptor_pdb.read_text()
    assert named.static_entities_kept == ["GOL", "SEP"] and kept.count(" GOL ") == 9 and "MOH" not in kept
    for out, rest in (("e", {"drop_resnames": ["GOL"]}), ("f", {"keep_static": ["SEP", "GOL"]})):
        res = curate_receptor(path, tmp_path / out, **{**analogue, **rest})
        assert res.ligand_resname == "MOH" and res.pocket_center == named.pocket_center


@pytest.mark.parametrize("cofactor", ["NAD", "NAP", "XYZ", "SAM"])
def test_the_name_of_a_molecule_decides_nothing(tmp_path, cofactor):
    """The same structure with its cofactor under several names: a large cofactor, a smaller substrate and an ion."""
    big = "".join(atom(40 + i, f"C{i}", cofactor, "B", 1, (30 + i, 9, 9), "C") for i in range(12))
    small = "".join(atom(60 + i, f"C{i}", "SUB", "C", 1, (i, 30, 9), "C") for i in range(5))
    ion = atom(70, "CD", "CD", "D", 1, (5, 5, 5), "CD")
    path = put(tmp_path / "a.pdb", _chain(["ALA", "GLY"]) + big + small + ion + "END\n")
    with pytest.raises(ValueError, match=f"{cofactor} B:1 \\(12 heavy atoms\\), SUB C:1 \\(5 heavy atoms\\).*--ligand"):
        curate_receptor(path, tmp_path / "a", source_mode="af3")
    res = curate_receptor(path, tmp_path / "b", source_mode="af3", ligand_resnames=["SUB"])
    assert res.pocket_center == pytest.approx((2, 30, 9))
    assert res.static_entities_kept == sorted(["CD", cofactor])
    counts = {name: sum(ln[17:20].strip() == name for ln in res.receptor_pdb.read_text().splitlines())
              for name in (cofactor, "SUB", "CD")}
    assert counts == {cofactor: 12, "SUB": 0, "CD": 1}


@pytest.mark.parametrize("name, bonded", [("GOL", False), ("SAM", False), ("LIG", True)])
def test_a_lone_additive_cofactor_or_bonded_molecule_is_not_taken(tmp_path, name, bonded):
    text = (_chain(["ALA", "ASN"]) + atom(20, "ND2", "ASN", "A", 2, (5, 22, 20), "N", record="ATOM")
            + atom(21, "C1", name, "B", 1, (5, 23.4, 20), "C") + atom(22, "C2", name, "B", 1, (5, 24.9, 20), "C")
            + ("CONECT   20   21\n" if bonded else "") + "CONECT   21   22\nEND\n")
    path = put(tmp_path / "a.pdb", text)
    with pytest.raises(ValueError, match=f"the only molecule is {name} B:1.*--ligand"):
        curate_receptor(path, tmp_path / "a", source_mode="analogue")
    res = curate_receptor(path, tmp_path / "b", source_mode="analogue", ligand_resnames=[name])
    assert res.pocket_center == pytest.approx((5, 24.15, 20))


# ---------------------------------------------------------------- superposition and cofactors


@pytest.fixture
def dimer(tmp_path):
    rng = np.random.default_rng(3)
    xyz = np.cumsum(rng.normal(0, 2.2, (40, 3)), axis=0)
    names = ["ALA", "GLY", "SER", "LEU", "ASP", "LYS", "PHE", "TRP"]
    text = "".join(atom(1 + i + 40 * k, "CA", names[(i * 5) % 8], c, i + 1, p + [50.0 * k, 0, 0], "C", record="ATOM")
                   for k, c in enumerate("AB") for i, p in enumerate(xyz))
    site = xyz[20] + [54.0, 0, 0]
    ligand = (atom(101, "C1", "COF", "B", 90, site, "C") + atom(102, "O1", "COF", "B", 90, site + [1.22, 0, 0], "O"))
    return put(tmp_path / "dimer.pdb", text + "END\n"), put(
        tmp_path / "holo.pdb", text + ligand + "CONECT  101  102  102\nEND\n"), site


@pytest.mark.parametrize("cif", [False, True])
def test_cofactor_stays_with_its_subunit_and_keeps_bond_orders(tmp_path, dimer, cif):
    receptor, holo, site = dimer
    if cif:
        gemmi.read_structure(str(holo)).make_mmcif_document().write_file(str(tmp_path / "holo.cif"))
        holo = tmp_path / "holo.cif"
    extract_cofactor_to_sdf(holo, "COF", receptor, tmp_path / "a.sdf", smiles="C=O" if cif else None)
    mol = Chem.SDMolSupplier(str(tmp_path / "a.sdf"))[0]
    assert np.linalg.norm(mol.GetConformer().GetPositions()[0] - site) < 0.01
    assert [b.GetBondTypeAsDouble() for b in mol.GetBonds()] == [2.0]


def test_cofactor_with_some_recorded_bonds_keeps_the_others(tmp_path, dimer):
    receptor, _, site = dimer
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    names = ["C1", "O1", "H1", "H2", "H3", "H4"]
    ligand = "".join(atom(101 + i, names[i], "COF", "B", 90, site + p, a.GetSymbol())
                     for i, (a, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions())))
    holo = put(tmp_path / "part.pdb", receptor.read_text().replace("END\n", "") + ligand + "CONECT  101  102\nEND\n")
    extract_cofactor_to_sdf(holo, "COF", receptor, tmp_path / "a.sdf")
    got = Chem.SDMolSupplier(str(tmp_path / "a.sdf"), removeHs=False)[0]
    assert got.GetNumBonds() == 5 and min(a.GetDegree() for a in got.GetAtoms()) == 1


def test_symmetric_dimer_with_its_chains_named_the_other_way_is_in_the_same_frame(tmp_path):
    from pairzyme.docking.receptor_align import frame_shift
    xyz = np.cumsum(np.random.default_rng(4).normal(0, 2.2, (33, 3)), axis=0) + [20, 0, 0]
    names = ["ALA", "GLY", "SER", "LEU", "ASP", "LYS", "PHE", "TRP"]

    def write(path, order):
        text = "".join(atom(1 + i + 40 * k, "CA", names[(i * 5) % 8], c, i + 1, p * ([1, 1, 1], [-1, -1, 1])[k], "C", record="ATOM")
                       for k, c in enumerate(order) for i, p in enumerate(xyz))
        return put(tmp_path / path, text + "END\n")
    assert frame_shift(write("a.pdb", "AB"), write("b.pdb", "BA")) < 0.01
    assert frame_shift(write("a.pdb", "AB"), put(tmp_path / "none.pdb", water() + "END\n")) is None


# ---------------------------------------------------------------- bonds, checks, handoff


def test_bond_between_two_named_residues_survives(tmp_path):
    text = PROTEIN + atom(2, "C1", "ONE", " ", -1, (0, 0, 0), "C") + atom(3, "C1", "TWO", "X", 2, (1.5, 0, 0), "C")
    src = put(tmp_path / "a.pdb", text + "CONECT    2    3\nEND\n")
    add_ligand_conect(src, tmp_path / "b.pdb", ["ONE:C", "TWO:C"])
    assert "CONECT    2    3" in (tmp_path / "b.pdb").read_text()
    src = put(tmp_path / "c.pdb", text + "END\n")
    add_ligand_conect(src, tmp_path / "d.pdb", [], [":-1:C1-X:2:C1"])
    assert "CONECT    2    3" in (tmp_path / "d.pdb").read_text()


def test_hydrogen_without_a_bond_fails_validation(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    names = ["C1", "O1", "H1", "H2", "H3", "H4"]
    lines = "".join(atom(2 + i, names[i], "MOH", "X", 1, p, a.GetSymbol())
                    for i, (a, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions())))
    bonds = "".join(f"CONECT{2 + b.GetBeginAtomIdx():5d}{2 + b.GetEndAtomIdx():5d}\n" for b in mol.GetBonds())
    assert validate_complex(put(tmp_path / "a.pdb", PROTEIN + lines + bonds + "END\n"), "CO").overall_ok
    stray = lines + atom(20, "H9", "MOH", "X", 1, (9, 9, 9), "H")
    assert not validate_complex(put(tmp_path / "b.pdb", PROTEIN + stray + bonds + "END\n"), "CO").overall_ok


def test_chain_residue_needs_recorded_bonds(tmp_path):
    gly = "".join(atom(10 + i, n, "GLY", "A", 6, p, el, record="ATOM") for i, (n, p, el) in enumerate((
        ("N", (-1.4, 0, 0), "N"), ("CA", (0, 0, 0), "C"), ("C", (1.5, 0, 0), "C"), ("O", (1.7, 1.2, 0), "O"))))
    bonds = "CONECT   10   11\nCONECT   11   12\nCONECT   12   13   13\n"
    for protein in (PROTEIN, PROTEIN.replace("A   1", "A   5")):        # with and without atoms to compare
        bare = put(tmp_path / "a.pdb", protein + gly + "END\n")
        assert "valence" in validate_component(bare, "NCC=O", "A:6", linked=True)["failed"]
        full = put(tmp_path / "b.pdb", protein + gly + bonds + "END\n")
        assert validate_component(full, "NCC=O", "A:6", linked=True)["ok"]
        far = put(tmp_path / "c.pdb", protein + gly.replace("   1.700   1.200", "   1.500  20.000") + bonds + "END\n")
        assert "bond_length" in validate_component(far, "NCC=O", "A:6", linked=True)["failed"]


@pytest.mark.parametrize("first, second", [("O1", "O2"), ("O2", "O1")])
def test_reactive_distance_uses_recorded_charges(tmp_path, first, second):
    text = (atom(1, "C1", "ACT", "X", 1, (-1.5, 0, 0), "C") + atom(2, "C2", "ACT", "X", 1, (0, 0, 0), "C")
            + "".join(sorted((atom(3, first, "ACT", "X", 1, (0.61, 1.0566, 0), "O"),
                              atom(4, second, "ACT", "X", 1, (0.67, -1.1605, 0), "O", q="1-")), key=lambda ln: ln[12:16])))
    pdb = put(tmp_path / "a.pdb", text + "CONECT    1    2\nCONECT    2    3    3    4\nEND\n")
    put(tmp_path / "m.json", json.dumps({"mapped_smiles": {"R": "[CH3:1][C:2](=[O:3])[O-:4]", "P": "[CH3:1][CH:2]=[O:3].[OH-:4]"},
                                         "bond_changes": [{"map_i": 2, "map_j": 4, "kind": "breaking"}]}))
    assert compute_reactive_distance(pdb, tmp_path / "m.json", "R")["mean"] == pytest.approx(1.34, abs=2e-3)


def test_molecule_with_only_a_b_location_is_read(tmp_path):
    text = (atom(1, "C1", "MOH", "X", 1, (0, 0, 0), "C", alt="B", occ=0.5)
            + atom(2, "O1", "MOH", "X", 1, (1.4, 0, 0), "O", alt="B", occ=0.5) + "CONECT    1    2\nEND\n")
    put(tmp_path / "m.json", json.dumps({"mapped_smiles": {"R": "[CH3:1][OH:2]", "P": "[CH4:1].[OH2:2]"},
                                         "bond_changes": [{"map_i": 1, "map_j": 2, "kind": "breaking"}]}))
    assert compute_reactive_distance(put(tmp_path / "a.pdb", text), tmp_path / "m.json", "R")["mean"] == pytest.approx(1.4, abs=2e-3)


def test_handoff_checks_the_atom_table(tmp_path):
    receptor = put(tmp_path / "r.pdb", PROTEIN + methanol() + water() + "END\n")
    entries = ["receptor:Q:7", "receptor:W:8"]
    s = run_assembly(spec(tmp_path, receptor, {"R": entries, "P": entries}))
    table = s["final_candidate"]["components_by_state"]["R"]
    pdb = tmp_path / "out/final_candidate_R_complex.pdb"
    assert prepare_handoff(pdb, None, tmp_path / "ok", components=table)["status"] == "candidate_for_review"
    table[0]["atoms"][0]["name"] = "ABSENT"
    assert prepare_handoff(pdb, None, tmp_path / "bad", components=table)["status"] == "rejected"


# ---------------------------------------------------------------- mdflow input


def _md(tmp_path, text, components, chains=("A",), out="md"):
    put(tmp_path / "c.pdb", text)
    path = put(tmp_path / "s.yaml", yaml.safe_dump({"complex": "c.pdb", "protein": {"chains": list(chains)},
                                                    "components": components}))
    return build_mdflow_input(path, tmp_path / out)


def test_part_of_a_residue_cannot_be_a_component(tmp_path):
    with pytest.raises(ValueError, match="takes 1 of the 2 atoms"):
        _md(tmp_path, PROTEIN + methanol() + "END\n", [{"from": {"chain": "Q", "resseq": 7, "name": "O1"}, "smiles": "O"}])


def test_insertion_codes_reach_mdflow(tmp_path):
    """Residues 7 and 7A are two molecules, and both keep their names."""
    waters = [{"from": "Q:7", "smiles": "O"}, {"from": "Q:7A", "smiles": "O"}]
    text = PROTEIN + atom(2, "O", "HOH", "Q", 7, (0, 0, 0), "O") + atom(3, "O", "HOH", "Q", 7, (5, 0, 0), "O", icode="A")
    assert _md(tmp_path, text + "END\n", waters)["status"] == "ready_for_mdflow_prepare"
    lines = [ln for ln in (tmp_path / "md/complex_md.pdb").read_text().splitlines() if ln[17:20] == "WAT"]
    assert [(ln[21:27], float(ln[30:38])) for ln in lines] == [("Q   7 ", 0.0), ("Q   7A", 5.0)]
    only = PROTEIN + atom(3, "O", "HOH", "Q", 7, (5, 0, 0), "O", icode="A") + "END\n"
    plain = [{"from": {"chain": "Q", "resseq": 7}, "smiles": "O"}]
    _md(tmp_path, only, plain, out="md2")
    with pytest.raises(ValueError, match="matches 2 residues"):
        _md(tmp_path, text + "END\n", plain, out="ambiguous")
    assert "WAT Q   7A" in (tmp_path / "md2/complex_md.pdb").read_text()


def test_disulfide_named_only_by_conect_reaches_mdflow(tmp_path):
    text = (atom(2, "SG", "CYS", "A", 2, (0, 0, 0), "S", record="ATOM") + atom(3, "SG", "CYS", "B", 3, (2.04, 0, 0), "S", record="ATOM"))
    m = _md(tmp_path, text + "CONECT    2    3\nEND\n", [], chains=("A", "B"))
    assert m["disulfides"] == [["CYS A:2", "CYS B:3"]]


def test_parameters_take_the_atom_names_of_the_structure(tmp_path):
    """antechamber writes CL1 as Cl1, and tleap tells the case."""
    pdb = put(tmp_path / "D.pdb", atom(1, "CL1", "DCE", "X", 1, (0, 0, 0), "CL") + atom(2, "C1", "DCE", "X", 1, (1.8, 0, 0), "C"))
    row = "   {0}  {1:<4s}  {2}    M    3   2   1     1.540   111.208  -180.000 -0.258000\n"
    prep = put(tmp_path / "D.prep", row.format(4, "Cl1", "cl") + row.format(5, "C1", "c3") + "\nIMPROPER\n Cl1  C1  C1  C1\n")
    _restore_names(prep, pdb)
    assert "CL1   cl" in prep.read_text() and " CL1  C1" in prep.read_text() and "Cl1" not in prep.read_text()
    put(prep, row.format(4, "Br1", "br"))
    with pytest.raises(ValueError, match="not atoms of"):
        _restore_names(prep, pdb)


ZINC = atom(20, "ZN", "ZN", "Z", 1, (1.4, 2.1, 0.0), "ZN")


@pytest.mark.parametrize("record", ["LINK", "CONECT"])
def test_metal_coordination_of_a_listed_molecule_is_kept(tmp_path, record):
    """The oxygen on the zinc is in the LINK records of both states, under its name and residue there."""
    link = "LINK         O1  MOH Q   7                ZN    ZN Z   1     1555   1555  2.10  \n"
    text = (link if record == "LINK" else "") + PROTEIN + methanol() + water(at=(5, 0, 0)) + ZINC
    text += ("CONECT    3   20\n" if record == "CONECT" else "") + "END\n"
    receptor = put(tmp_path / "r.pdb", text)
    spec = AssemblySpec(
        states={"R": [parse_entry("receptor:Q:7"), parse_entry("receptor:W:8")],
                "P": [parse_entry({"residue": "Q:7", "resname": "MOP"}), parse_entry("receptor:W:8")]},
        mapped_smiles=SAME, out_dir=tmp_path / "out", receptors={"R": receptor, "P": receptor},
        pocket_center=(0, 0, 0), pocket_size=(20, 20, 20))
    summary = run_assembly(spec)
    for state, name in (("R", "MOH"), ("P", "MOP")):
        lines = open(summary["candidates"][0]["complex_pdb_by_state"][state]).read().splitlines()
        (got,) = [ln for ln in lines if ln.startswith("LINK")]
        assert got[12:26] == f" O1  {name} Q   7" and got[42:56] == "ZN    ZN Z   1", got
        ends = [next(asm._line_xyz(ln) for ln in lines if ln.startswith("HETATM") and ln[12:16].strip() == n
                     and ln[21] == c) for n, c in (("O1", "Q"), ("ZN", "Z"))]
        assert float(got[73:78]) == pytest.approx(np.linalg.norm(ends[0] - ends[1]), abs=0.01)
        assert lines.index(got) < next(i for i, ln in enumerate(lines) if ln.startswith("ATOM"))


def test_small_molecule_in_the_pocket_is_not_docked_again(tmp_path):
    """Methanol in the box is refused; a copy outside it (another subunit) and water are not."""
    entries = [parse_entry({"sdf": sdf(tmp_path / "m.sdf", "CO"), "resname": "MEO"})]
    box = ((0, 0, 0), (20, 20, 20))
    with pytest.raises(ValueError, match="already in the receptor as residue Q:7"):
        asm.load_components("R", entries, "[CH3:1][OH:2]", PROTEIN + methanol(), seed_state=True, box=box)
    asm.load_components("R", entries, "[CH3:1][OH:2]", PROTEIN + methanol(at=(40, 0, 0)), seed_state=True, box=box)
    entries = [parse_entry({"sdf": sdf(tmp_path / "w.sdf", "O"), "resname": "WTR"})]
    asm.load_components("R", entries, "[OH2:3]", PROTEIN + water(), seed_state=True, box=box)
