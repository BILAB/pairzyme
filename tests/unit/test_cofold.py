"""Co-folding of the reactant complex: definition, checks, inputs and the order of the stages."""
import json
import pickle
import subprocess
import sys
import types
from pathlib import Path

import gemmi
import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.cofold import launch
from pairzyme.cofold.inputs import boltz_input, restraints
from pairzyme.cofold.reaction import DefinitionError, Reaction, boltz_atom_names, read_model
from pairzyme.cofold.run import choose, cofold, predict, summary

SEQUENCE = "GASH"
ALA, MECL = "[NH3+:1][C@@H:2]([CH3:3])[C:4](=[O:5])[O-:6]", "[CH3:11][Cl:12]"


@pytest.fixture
def cache(tmp_path):
    """A dictionary of Boltz-2 that holds the zinc ion only."""
    mols = tmp_path / "boltz" / "mols"
    mols.mkdir(parents=True)
    zinc = Chem.MolFromSmiles("[Zn+2]")
    zinc.GetAtomWithIdx(0).SetProp("name", "ZN")
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    (mols / "ZN.pkl").write_bytes(pickle.dumps(zinc))
    return mols.parent


def definition(**changes):
    """N of alanine attacks methyl chloride in line."""
    data = {"case": "sn2", "substrate": "S",
            "proteins": [{"key": "A", "sequence": SEQUENCE, "first_residue": 101, "msa": "empty"}],
            "ligands": [{"key": "S", "smiles": ALA}, {"key": "D", "smiles": MECL}],
            "contacts": [{"type": "form", "a": "S@1", "b": "D@11"}],
            "angles": [{"type": "inline", "a": "S@1", "b": "D@11", "c": "D@12"}]}
    data.update(changes)
    return data


def model(rx, path, distance=3.2, bend=180.0, mirror=False, shift=0.0, confidence=0.5, bond=1.78, step=30.0):
    """An mmCIF file as Boltz-2 writes it: the acceptor at ``distance`` and ``bend`` from the nucleophile."""
    lig = rx.ligands["S"]
    m = Chem.AddHs(lig.state)
    AllChem.EmbedMolecule(m, randomSeed=3)
    xyz = m.GetConformer().GetPositions()[:lig.state.GetNumAtoms()]
    xyz = xyz - xyz[0]                                  # N at the origin, the rest on the side of -x
    axis = -xyz.mean(0) / np.linalg.norm(xyz.mean(0))
    turn = np.linalg.svd(np.vstack([axis, np.zeros((2, 3))]))[2]
    turn[0] *= np.sign(turn[0] @ axis)
    turn[2] *= np.sign(np.linalg.det(turn))
    xyz = xyz @ turn.T
    if mirror:
        xyz = xyz * [1, 1, -1]
    carbon = np.array([distance, 0, 0])
    t = np.radians(180 - bend)
    chlorine = carbon + bond * np.array([np.cos(t), np.sin(t), 0])
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))

    def add(chain, resname, number, atoms):
        if chain not in [c.name for c in st[0]]:
            st[0].add_chain(gemmi.Chain(chain))
        r = gemmi.Residue()
        r.name, r.seqid = resname, gemmi.SeqId(number, " ")
        for name, element, x in atoms:
            a = gemmi.Atom()
            a.name, a.element, a.pos = name, gemmi.Element(element), gemmi.Position(*x)
            r.add_atom(a)
        st[0][chain].add_residue(r)

    for k, (key, p) in enumerate(rx.proteins.items()):
        for i, one in enumerate(p["sequence"], 1):
            o = np.array([4.0 * i - 1.0, 12.0 + shift + step * k, 2.0 * ((i - 1) % 2)])
            add(rx.protein_chain[key], gemmi.expand_one_letter(one, gemmi.ResidueKind.AA), i,
                [("N", "N", o), ("CA", "C", o + [1.45, 0, 0]), ("C", "C", o + [2.0, 1.4, 0]), ("O", "O", o + [1.3, 2.4, 0])])
    add(rx.ligand_chain["S"], "LIG1", 1,
        [(n, a.GetSymbol(), x) for n, a, x in zip(lig.state_names, lig.state.GetAtoms(), xyz)])
    d = rx.ligands["D"]
    add(rx.ligand_chain["D"], "LIG2", 1, [(d.name("11"), "C", carbon), (d.name("12"), "Cl", chlorine)])
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    path.with_name(f"confidence_{path.stem}.json").write_text(json.dumps({"confidence_score": confidence}))
    return path


def checked(rx, tmp_path, **kwargs):
    return rx.check(read_model(model(rx, tmp_path / "m_model_0.cif", **kwargs)))


# ---- definition


def test_names_follow_the_rank_until_they_are_too_long():
    assert boltz_atom_names(["C", "Cl"], [1, 0]) == ["C2", "CL1"]
    names = boltz_atom_names(["Cl"] + ["C"] * 120, list(range(120, -1, -1)))
    assert names[0] == "CL1" and names[-1] == "C1" and len(set(names)) == 121


@pytest.mark.parametrize("changes, text", [
    ({"contacts": [{"type": "form", "a": "S@99", "b": "D@11"}]}, "no atom 99"),
    ({"contacts": [{"type": "form", "a": "A:H101@N", "b": "D@11"}]}, "the sequence has G there"),
    ({"contacts": [{"type": "near", "a": "S@1", "b": "D@11"}]}, "one of the types"),
    ({"contacts": [{"type": "form", "a": "S@1", "b": "D@11", "any_of": ["S@1"]}]}, "unknown key.*any_of"),
    ({"angles": [{"type": "inline", "a": "S@1", "b": "D@11", "c": "D@12", "min": 150}]}, "unknown key.*min"),
    ({"contacts": []}, "needs contacts"),
    ({"substrate": "Q"}, "not one of the ligands"),
    ({"contact": []}, "unknown key"),
    ({"ligands": [{"key": "S", "smiles": ALA}, {"key": "D", "ccd": "NOPE"}]}, "give its SMILES"),
])
def test_a_wrong_definition_is_refused(cache, changes, text):
    with pytest.raises(DefinitionError, match=text):
        Reaction(definition(**changes), cache / "mols")


def test_what_takes_the_hydrogen_sets_the_limit(cache):
    rx = Reaction(definition(proteins=[{"key": "A", "sequence": "CYKG", "first_residue": 1, "msa": "empty"}]), cache / "mols")
    kinds = {b: rx.contact_kind({"type": "hat", "a": "S@2", "b": b}) for b in ("A:C1@SG", "A:Y2@OH", "A:K3@NZ", "A:G4@CA", "D@11")}
    assert kinds == {"A:C1@SG": "hat_radical", "A:Y2@OH": "hat_radical", "A:K3@NZ": "hat_metal", "A:G4@CA": "hat_radical",
                     "D@11": "hat_radical"}


def test_residues_use_the_numbers_of_the_author(cache):
    rx = Reaction(definition(), cache / "mols")
    assert rx.atom("A:H104@NE2") == ("A", 4, "NE2")
    assert rx.author_number("A", 4) == 104
    gap = definition(proteins=[{"key": "A", "sequence": SEQUENCE, "numbering_offsets": [[1, 10], [3, 50]]}])
    rx = Reaction(gap, cache / "mols")
    assert [rx.author_number("A", i) for i in (1, 2, 3, 4)] == [10, 11, 50, 51]
    assert rx.index("A", 51) == 4
    for author in (9, 12, 49, 52):
        with pytest.raises(DefinitionError, match="no residue"):
            rx.index("A", author)


def named(smiles, names):
    mol = Chem.MolFromSmiles(smiles)
    for a, n in zip(mol.GetAtoms(), names):
        a.SetProp("name", n)
    return pickle.dumps(mol)


def test_a_partial_atom_map_decides_between_equal_atoms(cache):
    (cache / "mols" / "ACT.pkl").write_bytes(named("CC(=O)[O-]", ["CH3", "C", "O1", "O2"]))
    acetate = {"key": "Q", "ccd": "ACT", "smiles": "[CH3:21][C:22](=[O:23])[O-:24]"}

    def names(**given):
        ligands = [*definition()["ligands"], {**acetate, **given}]
        return Reaction(definition(ligands=ligands), cache / "mols").ligands["Q"]
    for oxygen, other in (("O2", "O1"), ("O1", "O2")):
        lig = names(ccd_atom_map={23: oxygen})
        assert lig.numbers["23"] == oxygen and lig.numbers["24"] == other and lig.state_names == ["CH3", "C", oxygen, other]
    for wrong in ({23: "O9"}, {99: "O1"}, {23: "O1", 24: "O1"}, {23: "CH3"}):
        with pytest.raises(DefinitionError, match="ccd_atom_map does not fit"):
            names(ccd_atom_map=wrong)


def test_the_example_of_the_docs_is_valid(cache):
    """Also the keys that the table explains by example."""
    text = (Path(__file__).parents[2] / "docs" / "solo.md").read_text()
    data = yaml.safe_load(text.split("```yaml")[1].split("```")[0])
    data["proteins"][0]["sequence"] = SEQUENCE
    (cache / "mols" / "SAM.pkl").write_bytes(named("C[S+](C)C", ["CE", "SD", "CG", "C5'"]))
    rx = Reaction({**data, "equivalent_together": [[["S@6", "S@8"], ["S@5", "S@3"]]]}, cache / "mols")
    assert rx.atom("S@7")[0] == "B" and rx.atom("D@CE")[2] == "CE" and len(rx.readings()) == 2
    assert "[[[S@1, S@2], [S@3, S@4]]]" in text
    with pytest.raises(DefinitionError, match="list of groups"):
        Reaction({**data, "equivalent_together": [["S@6", "S@8"], ["S@5", "S@3"]]}, cache / "mols")


# ---- check of a model


def test_the_limits_decide(cache, tmp_path):
    rx = Reaction(definition(), cache / "mols")
    good = checked(rx, tmp_path)
    assert good["ok"] and good["geometry"] == "form 3.20; inline 180"
    assert checked(rx, tmp_path, distance=4.1)["missed"] == 1
    assert checked(rx, tmp_path, bend=134)["missed"] == 1
    assert checked(rx, tmp_path, bend=136)["ok"]
    close = checked(rx, tmp_path, distance=2.2)
    assert close["missed"] == 0 and close["clashes"] and close["substrate_clashes"] and not close["ok"]


def test_non_substrate_clash_is_separated_from_substrate(cache, tmp_path):
    data = definition(ligands=[{"key": "S", "smiles": ALA}, {"key": "D", "smiles": MECL}, {"key": "W", "smiles": "O"}])
    rx = Reaction(data, cache / "mols")
    atoms = read_model(model(rx, tmp_path / "m_model_0.cif"))
    prot_n = atoms[rx.protein_chain["A"]][0][1]["N"]
    w_chain, w_atom = rx.ligand_chain["W"], rx.ligands["W"].names[0]
    # Non-substrate ligand 2.0 A from protein N (away from C/O at +y): warn, do not reject
    atoms[w_chain] = [("HOH", {w_atom: prot_n + np.array([0.0, -2.0, 0.0])}, {w_atom: "O"})]
    mild = rx.check(atoms)
    assert mild["ok"] and mild["clashes"] == 0 and mild["substrate_clashes"] == 0
    assert mild["receptor_clashes"] > 0 and mild["receptor_severe_clashes"] == 0
    assert mild["receptor_closest_A"] == pytest.approx(2.0, abs=0.02)
    # Non-substrate ligand 1.3 A from protein (< 1.5 A): severe interpenetration, reject
    atoms[w_chain] = [("HOH", {w_atom: prot_n + np.array([0.0, -1.3, 0.0])}, {w_atom: "O"})]
    severe = rx.check(atoms)
    assert not severe["ok"] and severe["clashes"] > 0 and severe["receptor_severe_clashes"] > 0
    assert severe["substrate_clashes"] == 0


def test_the_mirror_image_is_refused(cache, tmp_path):
    rx = Reaction(definition(), cache / "mols")
    r = checked(rx, tmp_path, mirror=True)
    assert r["missed"] == 0 and r["clashes"] == 0 and not r["ok"]
    assert r["wrong_stereo"] == [f"S@{rx.ligands['S'].name('2')}"]


def test_equivalent_atoms_are_read_the_better_way(cache, tmp_path):
    data = definition(contacts=[{"type": "form", "a": "S@5", "b": "D@11"}], angles=[])
    path = model(Reaction(data, cache / "mols"), tmp_path / "m_model_0.cif", distance=2.6)
    atoms = read_model(path)

    def measured(**kwargs):
        return float(Reaction({**data, **kwargs}, cache / "mols").check(atoms)["geometry"].split()[1])
    one = measured()
    other = measured(contacts=[{"type": "form", "a": "S@6", "b": "D@11"}])
    assert one != other
    assert measured(equivalent_atoms=[["S@5", "S@6"]]) == min(one, other)
    assert measured(contacts=[{"type": "form", "a": "S@5", "a_any_of": ["S@5", "S@6"], "b": "D@11"}]) == min(one, other)


def test_equal_chains_may_change_places(cache, tmp_path):
    two = [{"key": k, "sequence": SEQUENCE, "msa": "empty"} for k in "AB"]
    rx = Reaction(definition(proteins=two, contacts=[{"type": "proton", "a": "S@1", "b": "A:G1@N"}], angles=[]), cache / "mols")
    r = rx.check(read_model(model(rx, tmp_path / "m_model_0.cif", shift=-42.0)))
    assert r["missed"] == 0 and r["chains"] == {"A": "B", "B": "A"}
    bonded = definition(proteins=two, contacts=rx.contacts, angles=[], bonds=[["D@11", "A:G1@CA"]])
    r = Reaction(bonded, cache / "mols").check(read_model(tmp_path / "m_model_0.cif"))
    assert r["missed"] == 1 and r["chains"] == {"A": "A", "B": "B"}


def test_overlapping_protein_chains_are_counted(cache, tmp_path):
    two = [{"key": k, "sequence": SEQUENCE, "msa": "empty"} for k in "AB"]
    rx = Reaction(definition(proteins=two), cache / "mols")
    assert rx.chain_contacts(read_model(model(rx, tmp_path / "far_model_0.cif"))) == 0
    assert rx.chain_contacts(read_model(model(rx, tmp_path / "near_model_0.cif", step=1.0))) >= 16


def test_a_methyl_donor_needs_the_hydride_angle(cache):
    data = {"case": "h", "substrate": "S", "proteins": definition()["proteins"],
            "ligands": [{"key": "S", "smiles": "[CH3:1][OH:2]"}, {"key": "D", "smiles": "[CH2:11]=[O:12]"}],
            "contacts": [{"type": "hydride", "a": "S@1", "b": "D@11"}]}
    rx = Reaction(data, cache / "mols")
    s, d = rx.ligands["S"], rx.ligands["D"]

    def check(acceptor):
        acceptor = np.array(acceptor, float)
        return rx.check({
            "A": [("GLY", {"CA": np.array([50.0, 0, 0])}, {"CA": "C"})],
            "B": [("L", {s.name("1"): np.zeros(3), s.name("2"): np.array([1.43, 0, 0])}, {s.name("1"): "C", s.name("2"): "O"})],
            "C": [("L", {d.name("11"): acceptor, d.name("12"): acceptor + [0, 0, 1.2]}, {d.name("11"): "C", d.name("12"): "O"})]})
    along = 3.5 * np.array([np.cos(np.radians(109.5)), np.sin(np.radians(109.5)), 0])
    good, behind = check(along), check([3.95, 0, 0])
    assert good["ok"] and good["geometry"].endswith("CHC 180")
    assert behind["missed"] == 1 and float(behind["geometry"].split()[-1]) < 60
    with pytest.raises(DefinitionError, match="gives the hydride"):
        Reaction({**data, "contacts": [{"type": "hydride", "a": "A:G101@CA", "b": "D@11"}]}, cache / "mols")


def test_carbon_centres_of_a_metal_complex_are_checked(cache, tmp_path):
    ligands = [{"key": "S", "smiles": ALA + ".[Zn+2:7]"}, definition()["ligands"][1]]
    zinc = "[Zn:7]<-[NH2:1][C@@H:2]([CH3:3])[C:4](=[O:5])[O-:6]"
    ligands[0]["smiles"] = zinc
    rx = Reaction(definition(ligands=ligands), cache / "mols")
    lig = rx.ligands["S"]
    m = Chem.AddHs(lig.state)
    assert AllChem.EmbedMolecule(m, randomSeed=5) == 0
    xyz = m.GetConformer().GetPositions()
    for sign in (1, -1):
        residue = {n: xyz[i] * [1, 1, sign] for i, n in enumerate(lig.state_names)}
        other = {n: np.array([20.0 + i, 0, 0]) for i, n in enumerate(rx.ligands["D"].names)}
        found = rx.wrong_stereo({"B": [("L", residue, {})], "C": [("L", other, {})]})
        assert found == ([] if sign == 1 else [f"S@{lig.name('2')}"])


def test_names_that_do_not_fit_the_bonds_stop_the_run(cache, tmp_path):
    rx = Reaction(definition(), cache / "mols")
    atoms = read_model(model(rx, tmp_path / "m_model_0.cif"))
    good = read_model(tmp_path / "m_model_0.cif")
    assert rx.fit_names([atoms]) == [True]
    residue = atoms[rx.ligand_chain["S"]][0][1]
    names = list(residue)
    residue.update(dict(zip(names, [residue[n] for n in names[3:] + names[:3]])))
    for n in names[:3]:
        residue[n] = residue[n] + 5.0 * names.index(n)
    with pytest.raises(RuntimeError, match="same RDKit version"):
        rx.fit_names([atoms, atoms])
    assert rx.fit_names([good, atoms]) == [True, False]          # the names fit in one model, so the other is distorted


# ---- inputs


def test_the_free_input_has_no_restraints(cache):
    rx = Reaction(definition(ligands=[*definition()["ligands"], {"key": "Z", "ccd": "ZN"}]), cache / "mols")
    free, held = boltz_input(rx, restrained=False), boltz_input(rx, restrained=True)
    assert "restraints_config" not in free and not any("conformer_restraints" in s.get("ligand", {}) for s in free["sequences"])
    assert [s["ligand"].get("conformer_restraints") for s in held["sequences"][1:]] == [True, None, None]
    assert held["sequences"][3]["ligand"] == {"id": "D", "ccd": "ZN"}
    r = held["restraints_config"]
    n, c, cl = rx.ligands["S"].name("1"), rx.ligands["D"].name("11"), rx.ligands["D"].name("12")
    assert r["distance_restraints_config"][0] == {
        "atom_selection1": f"chain B and name {n}", "atom_selection2": f"chain C and name {c}",
        "flat-bottomed": {"target_distance1": 2.8, "target_distance2": 3.6}}
    # The 2-heavy-atom ligand D (MeCl) gets an internal C-Cl bond restraint instead of conformer_restraints
    assert len(r["distance_restraints_config"]) == 2
    bond_r = r["distance_restraints_config"][1]
    assert {bond_r["atom_selection1"], bond_r["atom_selection2"]} == {
        f"chain C and name {c}", f"chain C and name {cl}"}
    assert 1.65 < bond_r["flat-bottomed"]["target_distance1"] < 1.78 < bond_r["flat-bottomed"]["target_distance2"] < 1.90
    assert r["angle_restraints_config"][0]["flat-bottomed1"] == {"target_angle1": 160.0}


def test_two_atom_ligand_gets_bond_length_restraint(cache):
    """Diatomic heavy-atom ligands like formaldehyde get a bond-order-aware distance restraint."""
    data = definition(
        ligands=[{"key": "S", "smiles": ALA}, {"key": "F", "smiles": "[CH2:11]=[O:12]"}, {"key": "Z", "ccd": "ZN"}],
        contacts=[{"type": "form", "a": "S@1", "b": "F@11"}], angles=[])
    rx = Reaction(data, cache / "mols")
    dists = restraints(rx)["distance_restraints_config"]
    assert len(dists) == 2
    co = dists[1]
    assert 1.14 < co["flat-bottomed"]["target_distance1"] < 1.22 < co["flat-bottomed"]["target_distance2"] < 1.30


def test_collapsed_two_atom_ligand_is_marked_distorted(cache, tmp_path):
    """A 2-heavy-atom ligand collapsed to <0.7 A by unrestrained minimization is rejected as distorted."""
    data = definition(
        ligands=[{"key": "S", "smiles": ALA}, {"key": "D", "smiles": "[CH2:11]=[O:12]"}],
        contacts=[{"type": "form", "a": "S@1", "b": "D@11"}], angles=[])
    rx = Reaction(data, cache / "mols")
    good = read_model(model(rx, tmp_path / "good_model_0.cif", bond=1.22))
    collapsed = read_model(model(rx, tmp_path / "bad_model_0.cif", bond=0.42))
    assert rx.fit_names([good, collapsed]) == [True, False]


def test_chain_order_tiebreak_uses_numeric_distance(cache, tmp_path):
    """Numeric distance (2.5 < 10.0) breaks ties between equal chains instead of lexicographic string order."""
    two = [{"key": k, "sequence": SEQUENCE, "msa": "empty"} for k in "AB"]
    rx = Reaction(definition(proteins=two, contacts=[{"type": "form", "a": "S@1", "b": "A:G1@N"}], angles=[]), cache / "mols")
    # Place chain A at y=10.5 (d=10.5 A, missed=1) and chain B at y=6.5 (d=6.5 A, missed=1) — lexicographically "10.50" < "6.50"
    m = read_model(model(rx, tmp_path / "m_model_0.cif"))
    m["A"] = [(rn, {k: x + np.array([0.0, -1.5, 0.0]) for k, x in xyz.items()}, el) for rn, xyz, el in m["A"]]
    m["B"] = [(rn, {k: x + np.array([0.0, -35.5, 0.0]) for k, x in xyz.items()}, el) for rn, xyz, el in m["B"]]
    res = rx.check(m)
    assert res["missed"] == 1 and res["chains"] == {"A": "B", "B": "A"}


def test_the_closest_of_several_atoms_is_restrained(cache):
    contacts = [{"type": "metal", "a": "S@5", "a_any_of": ["S@5", "S@6"], "b": "Z@ZN"}]
    rx = Reaction(definition(ligands=[{"key": "S", "smiles": ALA}, {"key": "Z", "ccd": "ZN"}], contacts=contacts, angles=[]),
                  cache / "mols")
    r = restraints(rx)
    assert "distance_restraints_config" not in r
    assert r["custom_restraints_config"][0]["energy"].endswith("**(-1/12),1.9,2.4)")
    assert set(r["custom_restraints_config"][0]["selections"]) == {"A0", "A1", "B"}


def test_a_missing_alignment_is_not_sent_to_a_server_unasked(cache):
    data = definition(proteins=[{"key": "A", "sequence": SEQUENCE}])
    rx = Reaction(data, cache / "mols")
    with pytest.raises(DefinitionError, match="use-msa-server"):
        boltz_input(rx, restrained=False)
    assert "msa" not in boltz_input(rx, restrained=False, msa_server=True)["sequences"][0]["protein"]


def test_the_face_follows_the_product(cache, tmp_path):
    """Addition to one face of acetaldehyde: the restraint has the sign of the product, and the other face fails."""
    signs = []
    for tag in ("@", "@@"):
        data = {"case": "add", "substrate": "S", "proteins": definition()["proteins"],
                "ligands": [{"key": "S", "smiles": "[CH3:1][CH:2]=[O:3]"}, {"key": "D", "smiles": "[CH3:11][SH:12]"}],
                "contacts": [{"type": "form", "a": "S@2", "b": "D@12"}],
                "stereo": {"product_smiles": f"[CH3:1][C{tag}H:2]([OH:3])[S:12][CH3:11]"}}
        rx = Reaction(data, cache / "mols")
        assert len(rx.faces()) == 1 and not rx.face_undecided
        signs.append(rx.faces()[0][4])
        assert restraints(rx)["custom_restraints_config"][0]["name"] == "face0"
    assert signs[0] == -signs[1] != 0


def test_the_face_of_a_hydride_transfer_to_the_substrate(cache):
    signs = []
    for tag in ("@", "@@"):
        data = {"case": "red", "substrate": "S", "proteins": definition()["proteins"],
                "ligands": [{"key": "S", "smiles": "[CH3:1][CH:2]=[O:3]"}, {"key": "D", "smiles": "[CH3:11][NH2:12]"}],
                "contacts": [{"type": "hydride", "a": "D@11", "b": "S@2"}],
                "stereo": {"product_smiles": f"[CH3:1][C{tag}:2]([OH:3])([H])[2H]"}}
        rx = Reaction(data, cache / "mols")
        assert [f[:4] for f in rx.faces()] == [("S@2", "D@11", "S@1", "S@3")]
        signs.append(rx.faces()[0][4])
    assert signs[0] == -signs[1] != 0


def test_equal_ends_of_a_substrate_keep_their_faces(cache):
    """Addition to either aldehyde of glutaraldehyde: the map numbers name the end."""
    for end in (2, 6):
        near, far = (3, 5) if end == 2 else (5, 3)
        oxygen, other, last = (1, 7, 6) if end == 2 else (7, 1, 2)
        data = {"case": "add", "substrate": "S", "proteins": definition()["proteins"],
                "ligands": [{"key": "S", "smiles": "[O:1]=[CH:2][CH2:3][CH2:4][CH2:5][CH:6]=[O:7]"},
                            {"key": "D", "smiles": "[CH3:11][SH:12]"}],
                "contacts": [{"type": "form", "a": f"S@{end}", "b": "D@12"}],
                "stereo": {"product_smiles": f"[OH:{oxygen}][C@H:{end}]([S:12][CH3:11])[CH2:{near}][CH2:4][CH2:{far}]"
                                             f"[CH:{last}]=[O:{other}]"}}
        rx = Reaction(data, cache / "mols")
        assert len(rx.faces()) == 1 and rx.faces()[0][0] == f"S@{end}"


# ---- stages


def stages(tmp_path, cache, free, held, **kwargs):
    """Run with models made from the given settings; returns the result and the stages that ran."""
    tmp_path.mkdir(exist_ok=True)
    config = tmp_path / "reaction.yaml"
    config.write_text(yaml.safe_dump(definition()))
    rx, ran = Reaction(definition(), cache / "mols"), []

    def fake(document, folder, seed, samples, *, restrained, **_):
        ran.append(folder.parent.name)
        return [model(rx, folder / f"sn2_model_{i}.cif", **s) for i, s in enumerate(held if restrained else free)]
    return cofold(config, tmp_path / "out", python=Path(sys.executable), cache=cache, seeds=(0,), predict_fn=fake, **kwargs), ran


def test_a_good_free_model_ends_the_search(cache, tmp_path):
    r, ran = stages(tmp_path, cache, [{"confidence": 0.9, "bend": 100}, {"confidence": 0.6}, {"confidence": 0.7}], [])
    assert ran == ["free"] and r["status"] == "accepted" and r["stage"] == "free"
    assert r["chosen"]["confidence"] == 0.7
    assert all(c["ok"] for c in r["complex"]["checks"])
    table = json.loads((tmp_path / "out" / "components.json").read_text())["R"]
    assert {a["map"] for c in table for a in c["atoms"]} == {1, 2, 3, 4, 5, 6, 11, 12}
    text = Path(r["complex"]["pdb"]).read_text()
    assert " A 101 " in text and " A 104 " in text and "HETATM" in text
    assert json.loads((tmp_path / "out" / "result.json").read_text())["stage"] == "free"


def test_restraints_follow_if_no_free_model_fits(cache, tmp_path):
    r, ran = stages(tmp_path, cache, [{"bend": 100}, {"bend": 100}, {"mirror": True}], [{}])
    assert ran == ["free", "restrained"] and r["stage"] == "restrained" and r["status"] == "accepted"
    assert r["stages"]["free"]["fit"] == 0


@pytest.mark.parametrize("free, held", [([{"confidence": 0.9}, {"shift": 3.0}, {"shift": 3.0}], []),
                                        ([{"bend": 100, "shift": 3.0}, {"bend": 100, "shift": 3.0}], [{}])])
def test_a_place_that_the_free_models_do_not_share_is_not_accepted(cache, tmp_path, free, held):
    r, _ = stages(tmp_path, cache, free, held)
    assert r["status"] == "uncertain" and r["chosen"]["spread_A"] == pytest.approx(3.0, abs=0.05)
    out = tmp_path / "out"
    assert Path(r["complex"]["pdb"]) == out / "uncertain" / "complex_R.pdb" and (out / "uncertain" / "components.json").exists()
    assert not (out / "complex_R.pdb").exists() and "NOT accepted" in summary(r)


def test_an_accepted_model_leaves_no_uncertain_one(cache, tmp_path):
    r, _ = stages(tmp_path, cache, [{}, {}], [])
    out = tmp_path / "out"
    assert r["status"] == "accepted" and Path(r["complex"]["components_json"]) == out / "components.json"
    assert (out / "pocket.json").exists() and not (out / "uncertain").exists()
    assert any("compared in 2 free model(s)" in w for w in r["warnings"])


def test_files_of_an_earlier_run_do_not_stay(cache, tmp_path):
    stages(tmp_path, cache, [{}, {}], [])
    out = tmp_path / "out"
    assert (out / "complex_R.pdb").exists()
    cofold(tmp_path / "reaction.yaml", out, cache=cache, seeds=(0,), prepare_only=True)
    assert not (out / "complex_R.pdb").exists() and json.loads((out / "result.json").read_text())["status"] == "prepared"


def test_phosphates_and_bonded_atoms_in_the_placement(cache, tmp_path):
    six = Chem.MolFromSmiles("OC1C(O)C(O)C(O)C(O)C1O")
    six = Chem.ReplaceSubstructs(six, Chem.MolFromSmarts("[OX2H]"), Chem.MolFromSmiles("OP(=O)([O-])[O-]"), replaceAll=True)[0]
    rx = Reaction(definition(substrate="P", ligands=[{"key": "S", "smiles": ALA}, {"key": "D", "smiles": MECL},
                                                     {"key": "P", "smiles": Chem.MolToSmiles(six)}]), cache / "mols")
    exchanges, groups = rx._substrate_symmetry()
    assert len(exchanges) <= 12 and [len(g) for g in groups] == [3] * 6
    two = {"key": "S", "smiles": "[SH:1][CH2:2][CH2:3][SH:4]"}
    free = Reaction(definition(ligands=[two, {"key": "D", "smiles": MECL}], angles=[]), cache / "mols")
    held = Reaction(definition(ligands=[two, {"key": "D", "smiles": MECL}], angles=[], bonds=[["S@1", "A:S103@OG"]]), cache / "mols")
    assert len(free._substrate_symmetry()[0]) == 2 and len(held._substrate_symmetry()[0]) == 1


def test_chains_with_other_modifications_do_not_change_places(cache):
    def chains(**more):
        two = [{"key": "A", "sequence": SEQUENCE, "msa": "empty"}, {"key": "B", "sequence": SEQUENCE, "msa": "empty", **more}]
        return len(Reaction(definition(proteins=two), cache / "mols")._same_chains())
    assert chains() == 2 and chains(modifications=[{"index": 3, "ccd": "SEP"}]) == 1


def test_a_missing_atom_of_the_protein_does_not_stop_the_comparison(cache, tmp_path):
    rx = Reaction(definition(), cache / "mols")
    a, b = (read_model(model(rx, tmp_path / f"{i}_model_0.cif")) for i in "ab")
    b[rx.protein_chain["A"]][0][1].pop("CA")
    assert rx.placement_distances(a, [b])[0] == pytest.approx(0, abs=0.01)


def test_one_free_model_agrees_with_nothing(cache, tmp_path):
    r, _ = stages(tmp_path, cache, [{}], [])
    assert r["status"] == "uncertain" and r["chosen"]["spread_A"] is None


def test_placement_ignores_equal_atoms_and_the_frame(cache, tmp_path):
    rx = Reaction(definition(), cache / "mols")
    exchanges, groups = rx._substrate_symmetry()
    assert len(exchanges) == 1 and [len(g) for g in groups] == [2]           # the oxygens of the carboxylate
    a = read_model(model(rx, tmp_path / "a_model_0.cif"))
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = {c: [(n, {k: x @ turn.T + 7 for k, x in atoms.items()}, *rest) for n, atoms, *rest in rs] for c, rs in a.items()}
    s, lig = rx.ligand_chain["S"], rx.ligands["S"]
    atoms, o1, o2 = moved[s][0][1], lig.name("5"), lig.name("6")
    atoms[o1], atoms[o2] = atoms[o2], atoms[o1]
    assert rx.placement_distances(a, [moved])[0] == pytest.approx(0, abs=0.01)


def test_no_model_is_better_than_a_wrong_one(cache, tmp_path):
    r, ran = stages(tmp_path, cache, [{"bend": 100}], [{"distance": 5.0}])
    assert ran == ["free", "restrained"] and r["status"] == "no_model"
    assert not (tmp_path / "out" / "complex_R.pdb").exists()


def test_the_accepted_complex_passes_the_handoff(cache, tmp_path):
    r, _ = stages(tmp_path, cache, [{}, {}], [])
    done = CliRunner().invoke(cli, ["handoff", "--complex-pdb", r["complex"]["pdb"], "--components",
                                    r["complex"]["components_json"], "--state", "R", "--source",
                                    str(tmp_path / "out" / "result.json"), "--out", str(tmp_path / "handoff")])
    assert done.exit_code == 0, done.output


def test_an_output_directory_belongs_to_one_definition(cache, tmp_path):
    config = tmp_path / "reaction.yaml"
    config.write_text(yaml.safe_dump(definition()))
    assert cofold(config, tmp_path / "out", cache=cache, prepare_only=True)["status"] == "prepared"
    assert cofold(config, tmp_path / "out", cache=cache, prepare_only=True)["status"] == "prepared"
    config.write_text(yaml.safe_dump(definition(contacts=[{"type": "proton", "a": "S@1", "b": "D@11"}])))
    with pytest.raises(ValueError, match="another definition"):
        cofold(config, tmp_path / "out", cache=cache, prepare_only=True)
    config.write_text(yaml.safe_dump(definition(case="other")))
    with pytest.raises(ValueError, match="other settings"):
        cofold(config, tmp_path / "out", cache=cache, prepare_only=True)


def test_models_of_other_settings_are_not_reused(cache, tmp_path):
    stages(tmp_path, cache, [{}], [])
    stages(tmp_path, cache, [{}], [])
    with pytest.raises(ValueError, match="other settings"):
        stages(tmp_path, cache, [{}], [], samples=2)
    with pytest.raises(ValueError, match="other settings"):
        stages(tmp_path, cache, [{}], [], extra=("--recycling_steps", "10"))


def test_the_next_model_is_taken_if_the_best_one_is_not_the_molecule():
    rows = [{"ok": False, "confidence": 1.0}, {"ok": True, "confidence": 0.9}, {"ok": True, "confidence": 0.7}]

    def write(row):
        failed = {"valence": {}} if row["confidence"] == 0.9 else {"clash": {}}     # a clash is a metal ion here
        return {"checks": [{"residue": "S:1", "failed": failed}]}
    row, _ = choose(rows, write)
    assert row["confidence"] == 0.7 and rows[1]["ok"] is False and rows[1]["wrong_molecules"] == {"S:1": ["valence"]}
    assert choose(rows[:2], write) is None


def test_a_stretched_bond_leads_to_the_restrained_stage(cache, tmp_path):
    r, ran = stages(tmp_path, cache, [{"bond": 2.7}], [{}])
    assert ran == ["free", "restrained"] and r["stage"] == "restrained"
    r, _ = stages(tmp_path / "2", cache, [{"bond": 2.7}], [{"bond": 2.7}])
    assert r["status"] == "no_model" and not (tmp_path / "2" / "out" / "complex_R.pdb").exists()


def test_missing_models_stop_the_run_and_finished_seeds_stay(tmp_path):
    """Boltz-2 ends with exit code 0 after running out of GPU memory."""
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\necho 'ran out of memory, skipping batch'\n")
    python.chmod(0o755)
    args = dict(python=python, cache=tmp_path, restrained=True)
    with pytest.raises(RuntimeError, match="0 of 2 models for seed 0 .the GPU memory is too small"):
        predict(tmp_path / "x.yaml", tmp_path / "seed0", 0, 2, **args)
    other = tmp_path / "seed1" / "boltz_results_old" / "predictions" / "old"
    other.mkdir(parents=True)
    for i in (0, 1):                     # another case is not taken for this one
        (other / f"old_model_{i}.cif").write_text("")
    with pytest.raises(RuntimeError, match="0 of 2 models"):
        predict(tmp_path / "x.yaml", tmp_path / "seed1", 1, 2, **args)
    folder = tmp_path / "seed1" / "boltz_results_x" / "predictions" / "x"
    folder.mkdir(parents=True)
    for i in (0, 1):
        (folder / f"x_model_{i}.cif").write_text("")
    assert len(predict(tmp_path / "x.yaml", tmp_path / "seed1", 1, 2, **args)) == 2


def test_cli_reports_and_sets_the_exit_code(cache, tmp_path, monkeypatch):
    config = tmp_path / "reaction.yaml"
    config.write_text(yaml.safe_dump(definition()))
    base = ["solo", "--config", str(config), "--out", str(tmp_path / "out"), "--cache", str(cache)]
    done = CliRunner().invoke(cli, [*base, "--prepare-only"])
    assert done.exit_code == 0 and "inputs written" in done.output
    bad = CliRunner().invoke(cli, [*base, "--seeds", "a"])
    assert bad.exit_code == 2
    monkeypatch.setenv("PATH", str(tmp_path))
    missing = CliRunner().invoke(cli, base)
    assert missing.exit_code == 1 and "--boltz-python" in missing.output


# ---- radii of metal ions


def test_metal_ions_get_ionic_radii(monkeypatch):
    chemistry, featurizer = types.ModuleType("rgi_toolkit._vdw_chemistry"), types.ModuleType("rgi_toolkit.featurizer")
    for m in (chemistry, featurizer):
        m.Chem = Chem
    exec("def elemental_type(z):\n    import types\n"
         "    return types.SimpleNamespace(radius=float(Chem.GetPeriodicTable().GetRvdw(z)))", chemistry.__dict__)
    exec("def _vdw_radius(z):\n    return float(Chem.GetPeriodicTable().GetRvdw(z))", featurizer.__dict__)
    for name, m in (("rgi_toolkit", types.ModuleType("rgi_toolkit")), ("rgi_toolkit._vdw_chemistry", chemistry),
                    ("rgi_toolkit.featurizer", featurizer)):
        monkeypatch.setitem(sys.modules, name, m)
    launch.set_radii({30: 0.74})
    assert chemistry.elemental_type(30).radius == 0.74 and featurizer._vdw_radius(30) == 0.74
    assert featurizer._vdw_radius(6) == Chem.GetPeriodicTable().GetRvdw(6)
    assert featurizer.Chem.MolFromSmiles("CO") is not None
    exec("def _vdw_radius(z):\n    return 2.0", featurizer.__dict__)
    with pytest.raises(SystemExit, match="v1.0.0"):
        launch.set_radii({30: 0.74})


def test_a_bond_to_the_protein_is_held_and_not_repelled(cache, tmp_path, monkeypatch):
    """The overlap term of RGI-toolkit takes the bonds of a model from its arguments; the launcher adds this one."""
    ligands = [{"key": "S", "smiles": "[CH3:1][C:2]=[O:3]"}]
    rx = Reaction(definition(ligands=ligands, contacts=[], angles=[], bonds=[["A:S103@OG", "S@2"]]), cache / "mols")
    assert rx.bonds == [["S@2", "A:S103@OG"]]
    held = restraints(rx)["distance_restraints_config"][0]
    assert held["atom_selection2"] == "chain A and resid 3 and name OG"
    assert 1.3 < held["flat-bottomed"]["target_distance1"] < held["flat-bottomed"]["target_distance2"] < 1.6
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(boltz_input(rx, restrained=True)))
    bonds = launch.bonds_of(tmp_path / "in.yaml")
    name = rx.ligands["S"].numbers["2"]
    assert bonds == [(("B", 1, name), ("A", 3, "OG"))]
    chemistry = types.ModuleType("rgi_toolkit._vdw_chemistry")
    chemistry.build_chemistry = lambda ligands, elements, records, config, uids, bonds, planes: bonds
    monkeypatch.setitem(sys.modules, "rgi_toolkit._vdw_chemistry", chemistry)
    launch.join(bonds)
    atoms = [types.SimpleNamespace(chain=c, resid=i, name=n, index=k, mol_type=t) for k, (c, i, n, t) in enumerate(
        [("A", 2, "OG", "protein"), ("A", 3, "OG", "protein"), ("B", 1, "X", "ligand"), ("B", 2, name, "ligand")])]
    assert chemistry.build_chemistry([], None, atoms, {}, None, bonds=[(0, 1)]) == [(0, 1), (3, 1)]     # one position per ligand atom
    with pytest.raises(SystemExit, match="0 atoms for the bonded atom"):
        chemistry.build_chemistry([], None, atoms[:2])


def test_launcher_needs_nothing_from_pairzyme():
    code = "import sys; sys.path.insert(0, sys.argv[1]); import launch; assert 'pairzyme' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, str(Path(launch.__file__).parent)], check=True)


def test_polar_hydrogens_avoid_metal_and_water_clash(cache, tmp_path):
    """write_model rotates terminal -OH and water hydrogens away from Mg2+ and H-H clashes without moving heavy atoms."""
    from pairzyme.cofold.run import _orient_hydrogens

    # Methanol O at (0,0,0), C at (-1.42,0,0); Mg2+ placed directly where vacuum AddHs puts the -OH hydrogen!
    alc_mol = Chem.MolFromSmiles("CO")
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (-1.42, 0.0, 0.0))
    conf.SetAtomPosition(1, (0.0, 0.0, 0.0))
    alc_mol.AddConformer(conf, assignId=True)
    alc_h = Chem.AddHs(alc_mol, addCoords=True)
    pos_alc = np.array(alc_h.GetConformer().GetPositions(), float)
    oh_h_idx = [n.GetIdx() for n in alc_h.GetAtomWithIdx(1).GetNeighbors() if n.GetAtomicNum() == 1][0]
    vac_h = pos_alc[oh_h_idx].copy()

    # Place Mg2+ at coordination distance 2.00 A along the vacuum O-H vector (so initial d(H, Mg) ~ 1.01 A, as in COMT P)
    mg_mol = Chem.MolFromSmiles("[Mg+2]")
    mg_pos = (vac_h * (2.00 / float(np.linalg.norm(vac_h)))).reshape(1, 3)
    mg_c = Chem.Conformer(1)
    mg_c.SetAtomPosition(0, tuple(float(v) for v in mg_pos[0]))
    mg_mol.AddConformer(mg_c, assignId=True)
    assert float(np.linalg.norm(vac_h - mg_pos[0])) < 1.10

    wat_mol = Chem.MolFromSmiles("O")
    wat_c = Chem.Conformer(1)
    wat_c.SetAtomPosition(0, (0.0, 2.75, 0.0))
    wat_mol.AddConformer(wat_c, assignId=True)
    wat_h = Chem.AddHs(wat_mol, addCoords=True)
    pos_wat = np.array(wat_h.GetConformer().GetPositions(), float)
    # Force one water H to clash toward the alcohol O/H before orientation
    heavy_before = (pos_alc[:2].copy(), mg_pos.copy(), pos_wat[:1].copy())

    _orient_hydrogens([(alc_h, pos_alc), (mg_mol, mg_pos), (wat_h, pos_wat)], protein_env=[(np.array([0.8, -2.5, 0.0]), "O")])

    assert np.array_equal(pos_alc[:2], heavy_before[0])
    assert np.array_equal(mg_pos, heavy_before[1])
    assert np.array_equal(pos_wat[:1], heavy_before[2])
    assert float(np.linalg.norm(pos_alc[oh_h_idx] - mg_pos[0])) > 2.3
    for hi in [a.GetIdx() for a in alc_h.GetAtoms() if a.GetAtomicNum() == 1]:
        for hj in [a.GetIdx() for a in wat_h.GetAtoms() if a.GetAtomicNum() == 1]:
            assert float(np.linalg.norm(pos_alc[hi] - pos_wat[hj])) > 1.85


def test_near_conformers_suppresses_uff_charge_stderr(capsys):
    """Sulfonium [S+] triggers RDKit UFFTYPER messages unless BlockLogs is active."""
    from pairzyme.docking.pull import near_conformers

    mol = Chem.MolFromSmiles("C[S+](C)CCCCN")
    confs = near_conformers(mol, [(0, 6)], count=2)
    captured = capsys.readouterr()
    assert len(confs) >= 1
    assert "UFFTYPER" not in captured.err
