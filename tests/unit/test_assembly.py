"""States with several molecules (docking/assembly.py), with a stand-in for gnina."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from enzyrxpair.cli import cli
from enzyrxpair.docking import assembly as asm
from enzyrxpair.docking.assembly import AssemblySpec, parse_entry, run_assembly

# methyl transfer: trimethylsulfonium + phenolate -> dimethyl sulfide + anisole
R = "[CH3:1][S+:2]([CH3:3])[CH3:4].[O-:5][c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1"
P = "[S:2]([CH3:3])[CH3:4].[CH3:1][O:5][c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1"


def _plain(smiles):
    mol = Chem.MolFromSmiles(smiles)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def _embedded(smiles, seed=3):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    return mol


def _sdf(path, smiles):
    with Chem.SDWriter(str(path)) as w:
        w.write(_embedded(smiles))
    return path


def _line(serial, name, resname, chain, resseq, p, el, record="HETATM"):
    return (f"{record:<6s}{serial:5d}  {name:<3s} {resname:>3s} {chain}{resseq:4d}    "
            f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {el:>2s}")


def _residue(resname, chain, resseq, origin, first, extra=()):
    atoms = [("N", (0, 0, 0), "N"), ("CA", (1.45, 0, 0), "C"), ("C", (2.0, 1.42, 0), "C"),
             ("O", (1.25, 2.4, 0), "O"), *extra]
    return [_line(first + k, n, resname, chain, resseq, np.array(origin) + np.array(d), el, "ATOM")
            for k, (n, d, el) in enumerate(atoms)]


ASP = [("CB", (2.0, -0.77, -1.21), "C"), ("CG", (1.53, -2.21, -1.21), "C"),
       ("OD1", (0.33, -2.45, -1.2), "O"), ("OD2", (2.4, -3.12, -1.22), "O")]   # L-Asp


@pytest.fixture
def system(tmp_path):
    """A receptor with one distant residue, the sulfonium as residue B:7 and a second ligand's SDF."""
    lines = _residue("ALA", "A", 1, (25, 25, 25), 1)
    sulfonium = Chem.RemoveHs(_embedded("C[S+](C)C"))
    for k, (a, p) in enumerate(zip(sulfonium.GetAtoms(), sulfonium.GetConformer().GetPositions())):
        lines.append(_line(10 + k, f"{a.GetSymbol()}{k}", "TMS", "B", 7, p, a.GetSymbol()))
    lines += ["CONECT   10   11", "CONECT   11   12   13", "END"]
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("\n".join(lines) + "\n")
    _sdf(tmp_path / "phn.sdf", "[O-]c1ccccc1")
    _sdf(tmp_path / "sulfide.sdf", "CSC")
    _sdf(tmp_path / "anisole.sdf", "COc1ccccc1")
    return tmp_path


def _spec(d, out="out", states=None, mapped=None, **kwargs):
    states = states or {"R": ["receptor:B:7", d / "phn.sdf"],
                        "P": [{"sdf": d / "sulfide.sdf", "residue": "B:7", "resname": "DMS"}, d / "anisole.sdf"]}
    return AssemblySpec(states={s: [parse_entry(e) for e in v] for s, v in states.items()},
                        mapped_smiles=mapped or {"R": R, "P": P}, out_dir=d / out,
                        receptors={"R": d / "receptor.pdb", "P": d / "receptor.pdb"},
                        pocket_center=(0, 0, 0), pocket_size=(20, 20, 20), n_seeds=1, **kwargs)


def _poses(monkeypatch, *places):
    """Replace docking: each place is (reactive map number, position, direction, affinity)."""
    calls = []

    def dock(comp, receptor_pdb, spec, work, run_gnina_fn):
        calls.append((comp.resname, receptor_pdb.read_text()))
        mol = _embedded(comp.smiles)
        order = mol.GetSubstructMatch(comp.mol) or range(mol.GetNumAtoms())
        xyz = np.array(mol.GetConformer().GetPositions())[list(order)]
        out = []
        for number, position, direction, affinity in places:
            row = comp.maps[number]
            axis = xyz[comp.heavy].mean(0) - xyz[row]
            rot = _rotation(axis / np.linalg.norm(axis), np.array(direction, float) / np.linalg.norm(direction))
            out.append((affinity, (xyz - xyz[row]) @ rot.T + np.array(position, float)))
        return out
    monkeypatch.setattr(asm, "_dock", dock)
    return calls


def _rotation(a, b):
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c) if c > -0.999 else -np.eye(3)


def _methyl(system):
    """Positions of the sulfur and one methyl carbon, and the direction S -> C."""
    xyz = {ln[12:16].strip(): asm._line_xyz(ln) for ln in (system / "receptor.pdb").read_text().splitlines()
           if ln[17:20] == "TMS"}
    u = xyz["C0"] - xyz["S1"]
    return xyz["S1"], xyz["C0"], u / np.linalg.norm(u)


def test_transfer_between_two_molecules(system, monkeypatch):
    _, c, u = _methyl(system)
    calls = _poses(monkeypatch, (5, c + 3.0 * u, u, -5.0), (5, c + 9.0 * u, u, -9.0))
    s = run_assembly(_spec(system))
    assert s["status"] == "success" and s["bond_changes"] == {"forming": [(1, 5)], "breaking": [(1, 2)]}
    assert [name for name, _ in calls] == ["PHN"]
    assert "TMS" in calls[0][1]                       # docked against the molecule that stays
    (cand,) = s["candidates"]                         # the better-scored pose is too far to react
    assert cand["seed_geometry"]["distances"][0]["distance_A"] == pytest.approx(3.0, abs=0.01)
    assert cand["seed_geometry"]["angles"][0]["angle_deg"] == pytest.approx(180, abs=1)
    assert cand["other_geometry"]["distances"][0]["distance_A"] == pytest.approx(1.41, abs=0.06)
    text = (system / "out" / "final_candidate_P_complex.pdb").read_text()
    assert "DMS B   7" in text and "TMS" not in text  # the residue keeps its place under the new name
    components = json.loads((system / "out" / "components.json").read_text())
    assert {a["map"] for c_ in components["P"] for a in c_["atoms"]} == set(range(1, 12))
    # the atoms of the residue keep their names, so both states can be followed atom by atom
    names = {s_: {a["map"]: a["name"] for a in components[s_][0]["atoms"]} for s_ in "RP"}
    assert names["P"].items() <= names["R"].items()


def test_amino_acid_name_from_a_file_name_is_refused(system):
    _sdf(system / "phenolate.sdf", "[O-]c1ccccc1")
    states = {**_spec(system).states, "R": ["receptor:B:7", system / "phenolate.sdf"]}
    with pytest.raises(ValueError, match="PHE of phenolate.sdf is an amino acid"):
        run_assembly(_spec(system, states=states))


def test_reaction_out_of_reach_is_reported(system, monkeypatch):
    _, c, u = _methyl(system)
    _poses(monkeypatch, (5, c + 8.0 * u, u, -9.0))
    with pytest.raises(RuntimeError, match="within 5.0 A .closest 8.00 A"):
        run_assembly(_spec(system))


def test_minimum_angle(system, monkeypatch):
    s, c, u = _methyl(system)
    side = np.cross(u, [0.3, 0.5, 0.8])
    side /= np.linalg.norm(side)
    _poses(monkeypatch, (5, c + 3.2 * side, side, -9.0), (5, c + 3.2 * u, u, -5.0))
    free = run_assembly(_spec(system, "free"))
    assert free["candidates"][0]["seed_geometry"]["angles"][0]["angle_deg"] < 100
    kept = run_assembly(_spec(system, "kept", angles=((5, 1, 2, 150.0),)))
    assert len(kept["candidates"]) == 1
    assert kept["candidates"][0]["seed_geometry"]["angles"][0]["angle_deg"] > 150


@pytest.mark.parametrize("states, message", [
    ({"R": ["receptor:B:7"], "P": None}, "has 2 molecules .* lists 1"),
    ({"R": ["receptor:B:9", "phn.sdf"], "P": None}, "no residue B:9"),
    ({"R": ["receptor:A:1", "phn.sdf"], "P": None}, "not the molecule of the mapped SMILES"),
    ({"R": ["receptor:B:7", "anisole.sdf"], "P": None}, "not a molecule of the mapped SMILES"),
])
def test_every_molecule_is_accounted_for(system, states, message):
    full = _spec(system).states
    given = {s: [parse_entry(e, system) for e in v] if v else full[s] for s, v in states.items()}
    with pytest.raises(ValueError, match=message):
        run_assembly(_spec(system, states=given))


def test_molecule_already_in_the_receptor_is_not_docked_again(system):
    _sdf(system / "tms.sdf", "C[S+](C)C")
    states = {**_spec(system).states, "R": [system / "tms.sdf", system / "phn.sdf"]}
    with pytest.raises(ValueError, match="already in the receptor as residue B:7"):
        run_assembly(_spec(system, states=states))


def test_unbalanced_reaction_is_refused(system):
    states = {"R": _spec(system).states["R"], "P": [system / "anisole.sdf"]}
    with pytest.raises(ValueError, match="not balanced: map numbers on one side only"):
        run_assembly(_spec(system, states=states, mapped={"R": R, "P": P.split(".")[1]}))


def test_protein_residue_attacks_with_either_oxygen(tmp_path, monkeypatch):
    """Asp + 1,2-dichloroethane -> ester + chloride; the mapped oxygen may be OD1 or OD2."""
    lines = [*_residue("GLY", "A", 1, (-3.2, -1.5, 0), 1), *_residue("ASP", "A", 2, (0, 0, 0), 5, ASP),
             *_residue("GLY", "A", 3, (3.3, 1.6, 0), 20), "END"]
    (tmp_path / "receptor.pdb").write_text("\n".join(lines) + "\n")
    _sdf(tmp_path / "dce.sdf", "ClCCCl")
    mapped = {"R": "[Cl:1][CH2:2][CH2:3][Cl:4].[NH2:5][C@@H:6]([CH2:7][C:8](=[O:9])[O-:10])[CH:11]=[O:12]",
              "P": "[Cl-:1].[NH2:5][C@@H:6]([CH2:7][C:8](=[O:9])[O:10][CH2:2][CH2:3][Cl:4])[CH:11]=[O:12]"}
    states = {"R": [tmp_path / "dce.sdf", "receptor:A:2"],
              "P": [{"sdf": _sdf(tmp_path / "chloride.sdf", "[Cl-]"), "resname": "CLI"},
                    {"residue": "A:2", "resname": "DCX"}]}
    for name, u in (("OD1", (-1, -0.4, 0)), ("OD2", (0.6, -0.8, 0))):
        o = np.array(dict((a, p) for a, p, _ in ASP)[name])
        u = np.array(u) / np.linalg.norm(u)
        _poses(monkeypatch, (2, o + 3.0 * u, u, -3.0))
        s = run_assembly(_spec(tmp_path, name, states=states, mapped=mapped))
        assert s["search"]["readings_of_receptor_atoms"] == 2
        best = s["final_candidate"]
        assert best["seed_geometry"]["distances"][0]["distance_A"] == pytest.approx(3.0, abs=0.01)
        atoms = {a["map"]: a["name"] for a in best["components_by_state"]["R"][1]["atoms"]}
        assert atoms[10] == name
        assert best["other_geometry"]["distances"][0]["distance_A"] < 1.6
        # the residue stays between its neighbours, in both states
        for state, resname in (("R", "ASP"), ("P", "DCX")):
            order = []
            for ln in open(best["complex_pdb_by_state"][state]):
                if ln.startswith(("ATOM", "HETATM")) and ln[21] == "A" and (ln[17:20], int(ln[22:26])) not in order:
                    order.append((ln[17:20], int(ln[22:26])))
            assert order == [("GLY", 1), (resname, 2), ("GLY", 3)]
        end = {ln[12:16].strip(): asm._line_xyz(ln) for ln in open(best["complex_pdb_by_state"]["P"])
               if ln[17:20] == "DCX"}
        assert np.linalg.norm(end["N"]) < 0.05 and np.linalg.norm(end["CA"] - [1.45, 0, 0]) < 0.05


def test_overlapping_cofactor_is_moved_before_docking(system, monkeypatch):
    text = (system / "receptor.pdb").read_text()
    s, c, u = _methyl(system)
    text = text.replace("END\n", _line(90, "NZ", "LYS", "A", 5, s - 1.6 * u, "N", "ATOM") + "\nEND\n")
    (system / "receptor.pdb").write_text(text)
    calls = _poses(monkeypatch, (5, c + 3.2 * u, u, -5.0))
    out = run_assembly(_spec(system))
    before, after = out["search"]["receptor_contact_relief"]["closest_contact_A"]["receptor residue B:7"]
    assert before <= 1.61 and after > 2.0 and out["status"] == "success"
    moved = [asm._line_xyz(ln) for ln in calls[0][1].splitlines() if ln[17:20] == "TMS" and ln[76:78].strip() == "S"]
    assert np.linalg.norm(moved[0] - s) > 0.1       # docking sees the moved cofactor


def test_build_command_takes_a_list_of_molecules(system, monkeypatch):
    _, c, u = _methyl(system)
    _poses(monkeypatch, (5, c + 3.0 * u, u, -5.0))
    (system / "map.json").write_text(json.dumps({"mapped_smiles": {"R": R, "P": P}}))
    config = {"case": "transfer", "receptor": "receptor.pdb", "pocket_center": [0, 0, 0], "pocket_size": [20, 20, 20],
              "states": {"R": ["receptor:B:7", "phn.sdf"],
                         "P": [{"sdf": "sulfide.sdf", "residue": "B:7", "resname": "DMS"}, "anisole.sdf"]},
              "maps": [{"sides": ["R", "P"], "path": "map.json"}],
              "coupled": {"assembly": {"n_seeds": 1, "keep": 1}}}
    (system / "build.yaml").write_text(yaml.safe_dump(config))
    r = CliRunner().invoke(cli, ["build", "--config", str(system / "build.yaml"), "--out", str(system / "b")])
    assert r.exit_code == 0, r.output
    for state in "RP":
        out = system / f"handoff_{state}"
        h = CliRunner().invoke(cli, ["handoff", "--complex-pdb", str(system / f"b/final_candidate_{state}_complex.pdb"),
                                     "--components", str(system / "b/components.json"), "--state", state,
                                     "--out", str(out)])
        assert h.exit_code == 0, h.output
        manifest = json.loads((out / "handoff.json").read_text())
        assert len(manifest["mdflow_components"]) == 2
        # what handoff lists is accepted by mdflow-input as it stands
        spec = system / f"spec_{state}.yaml"
        spec.write_text(yaml.safe_dump({"complex": str(out / "candidate.pdb"), "protein": {"chains": ["A"]},
                                        "components": manifest["mdflow_components"]}))
        m = CliRunner().invoke(cli, ["mdflow-input", "--spec", str(spec), "--out", str(system / f"md_{state}")])
        assert m.exit_code == 0, m.output
        assert json.loads(m.output)["net_charge_ligands"] == 0
    config["coupled"]["multipass"] = {"enabled": True}
    (system / "build.yaml").write_text(yaml.safe_dump(config))
    r = CliRunner().invoke(cli, ["build", "--config", str(system / "build.yaml"), "--out", str(system / "c")])
    assert r.exit_code != 0 and "do not use multipass" in r.output


def test_residue_of_the_other_hand_is_refused(tmp_path, monkeypatch):
    mirrored = [(n, (x, y, -z), el) for n, (x, y, z), el in ASP]
    (tmp_path / "receptor.pdb").write_text("\n".join([*_residue("ASP", "A", 2, (0, 0, 0), 5, mirrored), "END"]) + "\n")
    mapped = "[NH2:5][C@@H:6]([CH2:7][C:8](=[O:9])[O-:10])[CH:11]=[O:12]"
    states = {"R": ["receptor:A:2"], "P": ["receptor:A:2"]}
    with pytest.raises(ValueError, match="another stereochemistry"):
        run_assembly(_spec(tmp_path, states=states, mapped={"R": mapped, "P": mapped}))
