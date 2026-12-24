"""Offline tests for `pairzyme mdflow-input` / `mdflow-restraints`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.mdflow_input import (
    Atom,
    _fix_prepi_charge,
    build_mdflow_input,
    pdb_line,
    read_pdb,
    resolve_restraints,
)


def _protein(n_res: int = 6, offset: np.ndarray | None = None) -> list[Atom]:
    """A crude straight backbone (N, CA, C, O) along x; enough for a local fit."""
    atoms = []
    for i in range(n_res):
        base = np.array([3.8 * i, 0.0, 0.0])
        for name, d, el in (("N", (0, 0, 0), "N"), ("CA", (1.2, 0.9, 0.0), "C"),
                            ("C", (2.4, 0.2, 0.3), "C"), ("O", (2.6, -1.0, 0.8), "O")):
            atoms.append(Atom("ATOM", name, "GLY", "A", 10 + i, "", "", base + np.array(d, float), el))
    if offset is not None:
        for a in atoms:
            a.xyz = a.xyz + offset
    return atoms


def _ligand_atoms(smiles: str, resname: str, chain: str, resseq: int, shift=(8.0, 9.0, 0.0),
                  seed: int = 7) -> list[Atom]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    conf = mol.GetConformer()
    counts: dict[str, int] = {}
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue  # docked poses often lack H; the tool rebuilds them
        el = atom.GetSymbol()
        counts[el] = counts.get(el, 0) + 1
        p = conf.GetAtomPosition(atom.GetIdx())
        out.append(Atom("HETATM", f"{el}{counts[el]}", resname, chain, resseq, "", "",
                        np.array([p.x, p.y, p.z]) + np.array(shift), el))
    return out


def _write(path: Path, atoms: list[Atom]) -> Path:
    path.write_text("".join(pdb_line(i + 1, a) for i, a in enumerate(atoms)) + "END\n")
    return path


def _spec(tmp_path: Path, complex_atoms, components, **extra) -> Path:
    _write(tmp_path / "complex.pdb", complex_atoms)
    spec = {"complex": "complex.pdb", "protein": {"chains": ["A"]}, "components": components, **extra}
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_charge_state_and_hydrogens(tmp_path):
    lig = _ligand_atoms("CC(=O)O", "ACT", "X", 1)  # docked as neutral acid
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CC(=O)[O-]", "charge": -1}])
    m = build_mdflow_input(spec, tmp_path / "out")
    comp = m["components"][0]
    assert m["status"] == "ready_for_mdflow_prepare"
    assert comp["net_charge"] == -1 and comp["n_h_added"] == 3
    written = read_pdb(tmp_path / "out" / "complex_md.pdb")
    names = [a.name for a in written if a.resname == "ACT"]
    assert len(names) == len(set(names)) == 7
    assert sum(a.record == "ATOM" for a in written) == 24
    cfg = yaml.safe_load((tmp_path / "out" / "system.yaml").read_text())
    assert cfg["input"]["pdb"] == "complex_md.pdb" and "md" not in cfg


def test_spec_charge_must_match_smiles(tmp_path):
    lig = _ligand_atoms("CC(=O)O", "ACT", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CC(=O)O", "charge": -1}])
    with pytest.raises(ValueError, match="spec charge"):
        build_mdflow_input(spec, tmp_path / "out")


def test_double_bond_mismatch_is_reported(tmp_path):
    lig = _ligand_atoms("C/C=C/CO", "BUT", "X", 1)  # E in the structure
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C/C=C\\CO"}])
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["status"] == "stereo_mismatch"
    (bond,) = m["components"][0]["stereo"]
    assert (bond["smiles"], bond["structure"], bond["ok"]) == ("Z", "E", False)


def test_chirality_checked(tmp_path):
    lig = _ligand_atoms("C[C@H](N)C(=O)O", "ALA", "X", 1)
    ok = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C[C@H]([NH3+])C(=O)[O-]"}])
    assert build_mdflow_input(ok, tmp_path / "ok")["status"] == "ready_for_mdflow_prepare"
    bad = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C[C@@H]([NH3+])C(=O)[O-]"}])
    assert build_mdflow_input(bad, tmp_path / "bad")["status"] == "stereo_mismatch"


def test_graph_mismatch_fails(tmp_path):
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCCO"}])
    with pytest.raises(ValueError, match="heavy atoms"):
        build_mdflow_input(spec, tmp_path / "out")


def test_refuses_populated_output(tmp_path):
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}])
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="populated"):
        build_mdflow_input(spec, tmp_path / "out")


def _rotation(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def _source_with_ion(tmp_path: Path, ion_xyz: np.ndarray) -> Path:
    """The same backbone, renumbered (+16), without chain IDs, rotated and moved, plus an MG."""
    R, t = _rotation(40), np.array([5.0, -3.0, 2.0])
    src = []
    for a in _protein():
        src.append(Atom("ATOM", a.name, a.resname, "", a.resseq + 16, "", "", R @ a.xyz + t, a.element))
    src.append(Atom("HETATM", "MG", "MG", "", 500, "", "", R @ ion_xyz + t, "Mg"))
    return _write(tmp_path / "model.pdb", src)


def test_placed_atom_follows_local_fit(tmp_path):
    ion = np.array([9.0, 4.0, 1.0])
    _source_with_ion(tmp_path, ion)
    lig = _ligand_atoms("CCO", "ETH", "X", 1, shift=(30.0, 30.0, 0.0))
    placed = {"source": "model.pdb", "citation": "test model", "resseq_offset": 16, "fit_radius": 30.0,
              "atoms": [{"select": {"resname": "MG"}, "chain": "M"}]}
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["placement"]["fit_rmsd_A"] < 1e-3
    mg = [a for a in read_pdb(tmp_path / "out" / "complex_md.pdb") if a.resname == "MG"][0]
    assert np.linalg.norm(mg.xyz - ion) < 0.01


def test_placed_atom_adjusted_to_donor(tmp_path):
    ion = np.array([9.0, 4.0, 1.0])
    _source_with_ion(tmp_path, ion)
    placed = {"source": "model.pdb", "citation": "test model", "resseq_offset": 16, "fit_radius": 30.0,
              "atoms": [{"select": {"resname": "MG"}, "chain": "M",
                         "adjust": {"donors": ["A:12@O"], "target": 2.1, "min_other": 1.5}}]}
    lig = _ligand_atoms("CCO", "ETH", "X", 1, shift=(30.0, 30.0, 0.0))
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    m = build_mdflow_input(spec, tmp_path / "out")
    (rep,) = m["placement"]["atoms"]
    d = {x["atom"]: x["distance_A"] for x in rep["nearest_heavy_atoms"]}
    assert abs(d["A:12@O"] - 2.1) < 0.05


def test_unlisted_donor_of_a_placed_metal_is_reported(tmp_path):
    ion = np.array([8.4 + 2.6, 2.0, 0.8])                   # 2.1-3 A from the backbone oxygens around residue 12
    prot = _protein()
    near = [f"A:{a.resseq}@{a.name}" for a in prot if a.element in "NO" and np.linalg.norm(a.xyz - ion) <= 2.6]
    assert near
    _source_with_ion(tmp_path, ion)
    placed = {"source": "model.pdb", "citation": "test model", "resseq_offset": 16, "fit_radius": 30.0,
              "atoms": [{"select": {"resname": "MG"}, "chain": "M", "adjust": {"donors": ["A:10@O"]}}]}
    lig = _ligand_atoms("CCO", "ETH", "X", 1, shift=(30.0, 30.0, 0.0))
    spec = _spec(tmp_path, prot + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    with pytest.raises(ValueError, match="also coordinates the metal"):
        build_mdflow_input(spec, tmp_path / "out")


def test_placement_needs_citation(tmp_path):
    _source_with_ion(tmp_path, np.array([9.0, 4.0, 1.0]))
    placed = {"source": "model.pdb", "resseq_offset": 16, "atoms": [{"select": {"resname": "MG"}}]}
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}], placed=placed)
    with pytest.raises(ValueError, match="citation"):
        build_mdflow_input(spec, tmp_path / "out")


@pytest.mark.parametrize("held", [None, True, False])
def test_restrained_stages(tmp_path, held):
    """The stages that hold and release the restraints run unless the spec leaves them out."""
    extra = {} if held is None else {"restrained_production": held}
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "ETH", "X", 1),
                 [{"from": {"chain": "X"}, "smiles": "CCO"}],
                 restraints=[{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}], **extra)
    build_mdflow_input(spec, tmp_path / "out")
    md = yaml.safe_load((tmp_path / "out" / "system.yaml").read_text()).get("md", {})
    off = {"rest_pr": {"enabled": False}, "pre_pr": {"enabled": False}}
    assert md == (off if held is False else {})


def test_restraints_resolved_after_prepare(tmp_path):
    """mdflow moves the system, puts ions before waters and may print hybrid-36 residue numbers."""
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    wat = Atom("HETATM", "O", "WAT", "W", 1, "", "", np.array([8.0, 6.0, 3.0]), "O")
    placed = {"source": "water.pdb", "citation": "test", "fit_radius": 50.0,
              "atoms": [{"select": {"resname": "WAT"}, "chain": "W"}]}
    # the water comes from a model in the same frame as the complex
    _write(tmp_path / "water.pdb", _protein() + [wat])
    restraints = [{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0},
                  {"atoms": ["X:1@O1", "W:1@O"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}]
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}],
                 placed=placed, restraints=restraints)
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["restraints"] == 2
    out = tmp_path / "out"
    cfg = yaml.safe_load((out / "system.yaml").read_text())
    assert "md" not in cfg  # mdflow's restrained stages stay on
    # fake prepared PDB: shifted, solute, 2 ions, 9998 waters with the target water last (hybrid-36)
    shift = np.array([-11.0, 4.0, 7.5])
    written = read_pdb(out / "complex_md.pdb")
    solute = [a for a in written if a.resname != "WAT"]
    target = [a for a in written if a.resname == "WAT"][0]
    lines, serial = [], 0
    for a in solute:
        serial += 1
        lines.append(pdb_line(serial, Atom(a.record, a.name, a.resname, "", a.resseq, "", "", a.xyz + shift,
                                           a.element)))
    for k in range(2):
        serial += 1
        lines.append(pdb_line(serial, Atom("HETATM", "Na+", "Na+", "", 900 + k, "", "",
                                           np.array([50.0 + k, 0, 0]), "Na")))
    for k in range(9998):
        serial += 1
        lines.append(pdb_line(serial, Atom("HETATM", "O", "WAT", "", (1000 + k) % 10000, "", "",
                                           np.array([-50.0, k * 0.01, 60.0]), "O")))
    last = pdb_line(serial + 1, Atom("HETATM", "O", "WAT", "", 0, "", "", target.xyz + shift, "O"))
    lines.append(last[:22] + "A000" + last[26:])
    (tmp_path / "prepared.pdb").write_text("".join(lines) + "END\n")
    res = resolve_restraints(out, tmp_path / "prepared.pdb")
    n_solute_res = 6 + 1
    water_res = n_solute_res + 2 + 9998 + 1
    assert res["restraints"][0]["to"] == ["3@O", f"{n_solute_res}@O1"]
    assert res["restraints"][1]["to"] == [f"{n_solute_res}@O1", f"{water_res}@O"]
    cfg = yaml.safe_load((out / "system.yaml").read_text())
    assert cfg["restraints"]["distance"][1]["atoms"] == [f"{n_solute_res}@O1", f"{water_res}@O"]
    assert cfg["restraints"]["distance"][0]["k"] == 10.0


def test_prepi_rounding_moved_to_largest_charge(tmp_path):
    prep = tmp_path / "LIG.prep"
    prep.write_text(
        "    0    0    2\n\nThis is a remark line\nmolecule.res\nLIG   INT  0\nCORRECT     OMIT DU   BEG\n"
        "  0.0000\n"
        "   1  DUMM  DU    M    0  -1  -2     0.000      .0        .0      .00000\n"
        "   4  C1    c3    M    3   2   1     1.540   111.208   180.000 -0.100000\n"
        "   5  O1    o     E    4   3   2     1.430   109.500   180.000 -0.899000\n\n\nDONE\nSTOP\n")
    residual = _fix_prepi_charge(prep, -1)
    assert abs(residual + 0.001) < 1e-9
    assert "-0.900000" in prep.read_text()


def test_cli_exit_codes(tmp_path):
    lig = _ligand_atoms("C/C=C/CO", "BUT", "X", 1)
    good = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C/C=C/CO"}])
    r = CliRunner().invoke(cli, ["mdflow-input", "--spec", str(good), "--out", str(tmp_path / "a")])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["status"] == "ready_for_mdflow_prepare"
    bad = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "C/C=C\\CO"}])
    r = CliRunner().invoke(cli, ["mdflow-input", "--spec", str(bad), "--out", str(tmp_path / "b")])
    assert r.exit_code == 1


def test_protonation_state_renames_residue(tmp_path):
    prot = _protein()
    for a in prot:
        if a.resseq == 12:
            a.resname = "LYS"
    lig = _ligand_atoms("CCO", "ETH", "X", 1)
    spec = _spec(tmp_path, prot + lig, [{"from": {"chain": "X"}, "smiles": "CCO"}])
    data = yaml.safe_load(spec.read_text())
    data["protein"]["protonation"] = {"A:12": "LYN"}
    spec.write_text(yaml.safe_dump(data))
    m = build_mdflow_input(spec, tmp_path / "out")
    assert m["protonation"] == [{"residue": "A:12", "from": "LYS", "to": "LYN"}]
    written = read_pdb(tmp_path / "out" / "complex_md.pdb")
    assert {a.resname for a in written if a.resseq == 12 and a.chain == "A"} == {"LYN"}
    data["protein"]["protonation"] = {"A:12": "ASH"}  # not a state of LYS
    spec.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="allowed states"):
        build_mdflow_input(spec, tmp_path / "bad")


def test_restraint_atom_by_smarts(tmp_path):
    """Ligand atom names come from docking; a SMARTS picks the atom instead."""
    lig = _ligand_atoms("OCCN", "ETA", "X", 1)
    restraints = [{"atoms": ["A:12@O", "X:1@smarts:[OX2H1]CCN"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}]
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "OCCN"}],
                 restraints=restraints)
    build_mdflow_input(spec, tmp_path / "out")
    req = json.loads((tmp_path / "out" / "restraints.request.json").read_text())
    atom = req[0]["atoms"][1]
    assert atom["selector"] == "X:1@O1" and atom["given"] == "X:1@smarts:[OX2H1]CCN"
    restraints[0]["atoms"][1] = "X:1@smarts:[#6]"  # two carbons
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "OCCN"}],
                 restraints=restraints)
    with pytest.raises(ValueError, match="matches 2 atoms"):
        build_mdflow_input(spec, tmp_path / "bad")


def test_charge_calculation_that_does_not_converge_is_explained(tmp_path):
    tool = tmp_path / "antechamber"
    tool.write_text('#!/bin/sh\necho "QMMM: No convergence in SCF after   1000 steps." > sqm.out\nexit 1\n')
    tool.chmod(0o755)
    lig = _ligand_atoms("CC(=O)O", "ACT", "X", 1)
    spec = _spec(tmp_path, _protein() + lig, [{"from": {"chain": "X"}, "smiles": "CC(=O)[O-]"}])
    with pytest.raises(ValueError, match="did not converge.*Give prep and frcmod"):
        build_mdflow_input(spec, tmp_path / "out", parameterize_components=True, amber_bin=tmp_path)
# ---------------------------------------------------------------- ions


def _ion(name, resname, element, chain="M", xyz=(30.0, 30.0, 30.0)):
    return Atom("HETATM", name, resname, chain, 1, "", "", np.array(xyz), element)


# ---------------------------------------------------------------- system.yaml


def test_lists_of_the_user_join_the_generated_ones(tmp_path):
    for f in ("LIG.lib", "frcmod.LIG"):
        (tmp_path / f).write_text("x\n")
    mine = {"atoms": ["3@CA", "5@CA"], "r2": 1.0, "r3": 9.0, "r4": 12.0, "k": 5.0}
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "LIG", "X", 1),
                 [{"from": "X:1", "smiles": "CCO", "prep": "LIG.lib", "frcmod": "frcmod.LIG"}],
                 restraints=[{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}],
                 mdflow={"forcefield": {"custom_frcmod": ["mine.frcmod"], "custom_prep": ["mine.prep"]},
                         "restraints": {"distance": [mine]}})
    out = tmp_path / "out"
    build_mdflow_input(spec, out)
    ff = yaml.safe_load((out / "system.yaml").read_text())["forcefield"]
    assert ff == {"custom_prep": ["components/supplied_LIG.lib", "mine.prep"],
                  "custom_frcmod": ["components/supplied_frcmod.LIG", "mine.frcmod"]}
    prepared = _write(tmp_path / "prepared.pdb", read_pdb(out / "complex_md.pdb"))
    for _ in range(2):                                 # a second run writes its own entry anew
        resolve_restraints(out, prepared)
        rows = yaml.safe_load((out / "system.yaml").read_text())["restraints"]["distance"]
        assert rows[0] == mine and [r["atoms"] for r in rows] == [["3@CA", "5@CA"], ["3@O", "7@O1"]]


def test_replicas_are_left_to_mdflow(tmp_path):
    lig = _ligand_atoms("CCO", "LIG", "X", 1)
    comps = [{"from": "X:1", "smiles": "CCO"}]
    build_mdflow_input(_spec(tmp_path, _protein() + lig, comps), tmp_path / "a")
    assert "replicas" not in yaml.safe_load((tmp_path / "a/system.yaml").read_text())
    build_mdflow_input(_spec(tmp_path, _protein() + lig, comps, mdflow={"replicas": 5}), tmp_path / "b")
    assert yaml.safe_load((tmp_path / "b/system.yaml").read_text())["replicas"] == 5


def _fake_ambertools(root: Path) -> Path:
    """antechamber and parmchk2 that record their arguments and write files of the right form."""
    root.mkdir()
    (root / "antechamber").write_text(
        '#!/bin/sh\necho "$@" >> args.txt\n'
        'awk \'BEGIN{print "x"} /^HETATM/{n++; printf "%4d  %s  c3  M  3  2  1  1.5  109.5  180.0  %s\\n", '
        'n+3, substr($0,13,4), (n==1)?Q:"0.0"}\' Q=0.0 "$2" > "$6"\n')
    (root / "parmchk2").write_text('#!/bin/sh\necho "$@" >> args.txt\necho remark > "$6"\n')
    for f in root.iterdir():
        f.chmod(0o755)
    return root


@pytest.mark.parametrize("method, field", [("bcc", "gaff"), ("abcg2", "gaff2"), (None, "gaff2")])
def test_charge_method_and_force_field_belong_together(tmp_path, method, field):
    amber = _fake_ambertools(tmp_path / "bin")
    comp = {"from": "X:1", "smiles": "CCO", **({"charge_method": method} if method else {})}
    lig = _ligand_atoms("CCO", "LIG", "X", 1)
    build_mdflow_input(_spec(tmp_path, _protein() + lig, [comp]), tmp_path / "out", parameterize_components=True,
                       amber_bin=amber)
    ante, chk = (tmp_path / "out/components/args.txt").read_text().splitlines()
    assert ante.split()[ante.split().index("-at") + 1] == field and chk.split()[chk.split().index("-s") + 1] == field
    ff = yaml.safe_load((tmp_path / "out/system.yaml").read_text())["forcefield"]
    assert ff.get("general", "gaff2") == field                   # mdflow's default is gaff2
    other = {"gaff": "gaff2", "gaff2": "gaff"}[field]
    with pytest.raises(ValueError, match=f"needs mdflow.forcefield.general: {field}"):
        build_mdflow_input(_spec(tmp_path, _protein() + lig, [comp], mdflow={"forcefield": {"general": other}}),
                           tmp_path / "clash", parameterize_components=True, amber_bin=amber)


def test_two_charge_methods_of_different_force_fields_stop(tmp_path):
    ligands = _ligand_atoms("CCO", "LIG", "X", 1) + _ligand_atoms("CCN", "AMN", "Y", 1, shift=(8.0, 30.0, 0.0))
    comps = [{"from": "X:1", "smiles": "CCO", "charge_method": "bcc"}, {"from": "Y:1", "smiles": "CCN"}]
    with pytest.raises(ValueError, match="AMN.*use bcc .gaff. or abcg2 .gaff2. for every component"):
        build_mdflow_input(_spec(tmp_path, _protein() + ligands, comps), tmp_path / "out", parameterize_components=True,
                           amber_bin=_fake_ambertools(tmp_path / "bin"))


@pytest.mark.parametrize("change, message", [
    ({"restraint": []}, "restraint in the spec; did you mean restraints"),
    ({"protein": {"chains": ["A"], "protonations": {}}}, "protein.protonations in the spec; did you mean protonation"),
    ({"components": [{"from": "X:1", "smiles": "CCO", "charges": 0}]}, "components\\[0\\].charges .* charge"),
    ({"components": [{"from": {"chain": "X", "resnum": 1}, "smiles": "CCO"}]}, "components\\[0\\].from.resnum"),
    ({"omit": [{"resi": "SO4"}]}, "omit\\[0\\].resi"),
    ({"placed": {"source": "x", "citation": "y", "atoms": [{"select": {}, "adjust": {"donor": []}}]}},
     "placed.atoms\\[0\\].adjust.donor in the spec; did you mean donors"),
    ({"restrained-production": False}, "restrained-production in the spec; did you mean restrained_production")])
def test_unknown_key_of_the_spec_stops(tmp_path, change, message):
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "LIG", "X", 1), [{"from": "X:1", "smiles": "CCO"}])
    spec.write_text(yaml.safe_dump({**yaml.safe_load(spec.read_text()), **change}))
    with pytest.raises(ValueError, match=f"unknown key {message}"):
        build_mdflow_input(spec, tmp_path / "out")


def test_restraint_stays_on_its_copy_when_the_prepared_pdb_has_another_order(tmp_path):
    """Two identical chains: the names match twice, the coordinates once."""
    a = _protein()
    b = [Atom(x.record, x.name, x.resname, "B", x.resseq, "", "", x.xyz + [0, 20, 0], x.element) for x in a]
    spec = _spec(tmp_path, a + b, [], protein={"chains": ["A", "B"]}, restraints=[
        {"atoms": ["A:12@CA", "B:12@CA"], "r2": 2.5, "r3": 30.0, "r4": 35.0, "k": 10.0}])
    shift = np.array([-3.0, 7.0, 2.0])

    def prepared(*chains):
        moved = [Atom(x.record, x.name, x.resname, "", x.resseq + 100 * k, "", "", x.xyz + shift, x.element)
                 for k, chain in enumerate(chains) for x in chain]
        return _write(tmp_path / "prepared.pdb", moved)
    for name, chains, to in (("same", (a, b), ["3@CA", "9@CA"]), ("other", (b, a), ["9@CA", "3@CA"])):
        build_mdflow_input(spec, tmp_path / name)
        res = resolve_restraints(tmp_path / name, prepared(*chains))
        assert res["restraints"][0]["to"] == to and np.allclose(res["translation_A"], shift, atol=2e-3)
    build_mdflow_input(spec, tmp_path / "half")
    with pytest.raises(ValueError, match="0 translations put all 48 heavy solute atoms"):
        resolve_restraints(tmp_path / "half", prepared(b))


def test_ligand_of_mmpbsa_is_written_or_asked_for(tmp_path):
    """Without a mask mdflow takes the second chain, here protein, as the ligand."""
    a = _protein()
    b = [Atom(x.record, x.name, x.resname, "B", x.resseq, "", "", x.xyz + [0, 40, 0], x.element) for x in a]
    lig, second = _ligand_atoms("CCO", "LIG", "X", 1), _ligand_atoms("CCN", "AMN", "Y", 1, shift=(8.0, 25.0, 0.0))
    zinc, chains = _ion("ZN", "ZN", "Zn"), {"chains": ["A", "B"]}
    comps = [{"from": "M:1", "smiles": "[Zn+2]"}, {"from": "X:1", "smiles": "CCO"}]

    def build(out, atoms, comps, **extra):
        m = build_mdflow_input(_spec(tmp_path, a + b + atoms, comps, protein=chains, **extra), tmp_path / out)
        text = (tmp_path / out / "system.yaml").read_text()
        return (yaml.safe_load(text).get("mmpbsa") or {}), text, " ".join(m["next"])
    cfg, _, steps = build("one", [zinc] + lig, comps)
    assert cfg == {"ligand_mask": ":LIG"} and "ligand_mask" not in steps
    two = comps + [{"from": "Y:1", "smiles": "CCN"}]
    cfg, text, steps = build("two", [zinc] + lig + second, two)
    assert cfg == {} and all("set mmpbsa.ligand_mask" in t and ":AMN, :LIG" in t for t in (text, steps))
    cfg, _, steps = build("given", [zinc] + lig + second, two, mdflow={"mmpbsa": {"ligand_mask": ":AMN"}})
    assert cfg == {"ligand_mask": ":AMN"} and "ligand_mask" not in steps
    cfg, _, _ = build("chains", [zinc] + lig, comps, mdflow={"mmpbsa": {"ligand_chains": ["X"]}})
    assert cfg == {"ligand_chains": ["X"]}                       # mdflow refuses a mask together with chains
    named = [Atom(x.record, x.name, "017", x.chain, x.resseq, "", "", x.xyz, x.element) for x in lig]
    cfg, _, steps = build("digits", named, [{"from": "X:1", "smiles": "CCO"}])
    assert cfg == {} and "set mmpbsa.ligand_mask" in steps       # :017 is residue 17 for AMBER


@pytest.mark.parametrize("held", [True, False])
def test_output_says_which_stages_the_restraints_act_in(tmp_path, held):
    spec = _spec(tmp_path, _protein() + _ligand_atoms("CCO", "LIG", "X", 1), [{"from": "X:1", "smiles": "CCO"}],
                 restraints=[{"atoms": ["A:12@O", "X:1@O1"], "r2": 2.5, "r3": 3.0, "r4": 5.0, "k": 10.0}],
                 restrained_production=held)
    m = build_mdflow_input(spec, tmp_path / "out")
    for text in (m["restraint_stages"], (tmp_path / "out/system.yaml").read_text()):
        assert "The production run is not restrained" in text and ("equilibrate only" in text) is not held
