"""Release-review controls for endpoint coverage and CLI interchange."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem

from pairzyme.cli import cli
from pairzyme.docking import aam_projection as ap
from pairzyme.validation.reaction_success import evaluate_level1


def atom(serial, name, res, chain, resid, xyz, elem="C"):
    x, y, z = xyz
    return (f"HETATM{serial:5d} {name:^4} {res:>3} {chain}{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2}")


def helper(name):
    path = Path(__file__).parents[2] / "skills/pairzyme-stage3-curated" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("candidate_side,missing", [(None, None), ("ca", 2), ("cb", 2), ("ca", 4), ("cb", 4)])
def test_oracle_requires_complete_block_in_both_endpoints(tmp_path, candidate_side, missing):
    rxyz = [(0, 0, 0), (4, 0, 0), (10, 0, 0), (14, 0, 0), (30, 1, 0)]
    pxyz = [(0, 0, 0), (1.5, 0, 0), (10, 0, 0), (11.5, 0, 0), (30, 1, 0)]
    paths = []
    for label, coords in [("oa", rxyz), ("ob", pxyz), ("ca", rxyz), ("cb", pxyz)]:
        path = tmp_path / f"{label}.pdb"
        path.write_text("\n".join(atom(i+1, f"C{i+1}", "LIG", "X", 1, xyz)
                                  for i, xyz in enumerate(coords)
                                  if not (label == candidate_side and i == missing)) + "\nEND\n")
        paths.append(path)
    result = evaluate_level1(paths[2], paths[3], paths[0], paths[1])
    if missing is None:
        assert result.success and result.status == "scored"
    else:
        assert not result.success
        assert result.status == "matching_gap"
        assert result.rmsd_pass is None


@pytest.mark.parametrize("reaction", [
    "[CH3:1][OH:2]>>[OH:1][CH3:2]",
    "[CH3:1][OH:1]>>[CH3:1][OH:1]",
    "[CH3:1]O>>[CH3:1]O",
    "[13CH3:1][OH:2]>>[CH3:1][OH:2]",
])
def test_curated_rejects_nonbijective_mapping(reaction):
    assert not helper("build_curated_rxn.py").mode_validate(reaction)


def test_curated_accepts_complete_element_preserving_mapping():
    assert helper("build_curated_rxn.py").mode_validate(
        "[CH3:1][OH:2]>>[CH2:1]=[O:2]")


def test_cif_extraction_multiatom_round_trip(tmp_path):
    mod = helper("extract_lig_from_cif.py")
    atoms = [(el, ["HETATM", str(i+1), el, "?", "?", "LIG_B", "B", "1", "?", "?",
                   str(x), str(y), str(z)])
             for i, (el, x, y, z) in enumerate([("C", 1, 2, 3), ("O", 2, 3, 4)])]
    lines = mod.atoms_to_pdb_lines(atoms, "COF")
    standalone = tmp_path / "cof.pdb"
    standalone.write_text("\n".join(lines) + "\nEND\n")
    mol = Chem.MolFromPDBFile(str(standalone), removeHs=False, proximityBonding=False)
    assert mol is not None and mol.GetNumAtoms() == 2
    assert [a.GetSymbol() for a in mol.GetAtoms()] == ["C", "O"]
    assert np.allclose(mol.GetConformer().GetPositions(), [[1, 2, 3], [2, 3, 4]])
    original = tmp_path / "orig.pdb"
    original.write_text(atom(300, "N1", "LIG", "X", 1, (10, 0, 0), "N") + "\nEND\n")
    out = tmp_path / "injected.pdb"
    assert mod.inject_into_pdb(original, lines, out) == 2
    assert [int(ln[6:11]) for ln in out.read_text().splitlines() if ln.startswith("HETATM")] == [300, 301, 302]
    parsed = Chem.MolFromPDBFile(str(out), removeHs=False, proximityBonding=False)
    assert parsed is not None and parsed.GetNumAtoms() == 3
    with pytest.raises(ValueError, match="serial"):
        mod.atoms_to_pdb_lines(atoms, "COF", start_serial=99999)


@pytest.mark.parametrize("operation", ["drop", "break"])
def test_curated_projection_has_no_obsolete_connectivity(tmp_path, operation):
    path, out = tmp_path / "r.pdb", tmp_path / "p.pdb"
    path.write_text(atom(1, "C1", "LIG", "X", 1, (0, 0, 0)) + "\n" +
                    atom(2, "C2", "LIG", "X", 1, (1.5, 0, 0)) +
                    "\nCONECT    1    2\nCONECT    2    1\nEND\n")
    kwargs = {"drop_atoms": [("LIG", "C2")]} if operation == "drop" else {
        "break_bonds": [("LIG", "C1", "LIG", "C2")]}
    result = ap.project_curated(path, out, **kwargs)
    assert "CONECT" not in out.read_text()
    assert result["chemical_validation"] == "unassessed"


@pytest.mark.parametrize("ambiguous", [False, True])
def test_curated_rejects_ring_closure_or_ambiguous_atoms(tmp_path, ambiguous):
    path, out = tmp_path / "r.pdb", tmp_path / "p.pdb"
    rows = [atom(1, "C1", "LIG", "X", 1, (0, 0, 0)),
            atom(2, "C2", "LIG", "X", 1, (4, 0, 0))]
    if ambiguous:
        rows += [atom(3, "C1", "LIG", "Y", 2, (10, 0, 0)),
                 atom(4, "C3", "COF", "Z", 3, (20, 0, 0))]
    path.write_text("\n".join(rows) + "\nEND\n")
    pair = ("LIG", "C1", "COF", "C3", 1.5) if ambiguous else ("LIG", "C1", "LIG", "C2", 1.5)
    with pytest.raises(ValueError, match="intramolecular|ambiguous"):
        ap.project_curated(path, out, form_bonds=[pair])
    assert not out.exists()


def test_curated_moves_only_selected_residue_and_checks_final_distances(tmp_path):
    path, out = tmp_path / "r.pdb", tmp_path / "p.pdb"
    path.write_text("\n".join([
        atom(1, "C1", "LIG", "X", 1, (0, 0, 0)),
        atom(2, "C9", "LIG", "Y", 2, (20, 0, 0)),
        atom(3, "C2", "COF", "Z", 3, (4, 0, 0)),
        atom(4, "C3", "OTH", "W", 4, (10, 0, 0)),
    ]) + "\nEND\n")
    ap.project_curated(path, out, form_bonds=[("LIG", "C1", "COF", "C2", 1.5)])
    parsed, _ = ap._parse_pdb(out)
    assert parsed[1].xyz == (20, 0, 0)
    with pytest.raises(ValueError, match="distance"):
        ap.project_curated(path, tmp_path / "bad.pdb", form_bonds=[
            ("LIG", "C1", "COF", "C2", 1.5), ("LIG", "C1", "OTH", "C3", 1.5)])


def test_project_curated_cli_fails_on_partially_applied_spec(tmp_path):
    path, out, spec = tmp_path / "r.pdb", tmp_path / "p.pdb", tmp_path / "spec.json"
    path.write_text(atom(1, "C1", "LIG", "X", 1, (0, 0, 0)) + "\nEND\n")
    spec.write_text(json.dumps({"drop_atoms": [["LIG", "MISSING"]]}))
    result = CliRunner().invoke(cli, ["project-curated", "--r-pdb", str(path),
                                     "--spec", str(spec), "--out-pdb", str(out)])
    assert result.exit_code != 0
    assert not out.exists()


def test_project_state_strict_rejects_partial_moves(tmp_path):
    path, out = tmp_path / "r.pdb", tmp_path / "p.pdb"
    path.write_text(atom(1, "C1", "LIG", "X", 1, (0, 0, 0)) + "\n" +
                    atom(2, "C2", "COF", "Y", 1, (4, 0, 0)) + "\nEND\n")
    atoms, _ = ap._parse_pdb(path)
    mapping = {1: atoms[0], 2: atoms[1]}
    moves = [ap.AtomMove(1, 2, (), 1.5, "C", "C"), ap.AtomMove(3, 2, (), 1.5, "C", "C")]
    with pytest.raises(ValueError, match="unresolved"):
        ap.project_state(path, moves, mapping, out, strict=True)
    assert not out.exists()
    report = ap.project_state(path, moves, mapping, out)
    assert report["status"] == "partial_diagnostic"


@pytest.mark.parametrize("complete", [False, True])
def test_build_rp_cli_requires_every_move_to_resolve(tmp_path, monkeypatch, complete):
    path, out = tmp_path / "r.pdb", tmp_path / "out"
    path.write_text("\n".join([
        atom(1, "C1", "SUB", "X", 1, (0, 0, 0)),
        atom(2, "C2", "COF", "Y", 1, (4, 0, 0)),
        atom(3, "C3", "COF", "Y", 1, (6, 0, 0)),
    ]) + "\nEND\n")
    atoms, _ = ap._parse_pdb(path)
    sdf = tmp_path / "s.sdf"
    Chem.MolToMolFile(Chem.MolFromSmiles("C"), str(sdf))
    cofactor = tmp_path / "cofactor.sdf"
    Chem.MolToMolFile(Chem.MolFromSmiles("CC"), str(cofactor))
    mapped = "[CH4:1].[CH3:2][CH3:3]>>[CH4:1].[CH3:2][CH3:3]"
    def canonicalize(source, sub, dest, **kw):
        dest.write_text(source.read_text())
        return {"unmapped": 0}
    monkeypatch.setattr(ap, "canonicalize_ligand_names", canonicalize)
    monkeypatch.setattr(ap, "select_reaction_moves", lambda **kw:
        SimpleNamespace(mapped_rxn=mapped, source="curated", diagnostics=[]))
    moves = [ap.AtomMove(1, 2, (), 1.5, "C", "C"), ap.AtomMove(3, 2, (), 1.5, "C", "C")]
    monkeypatch.setattr(ap, "derive_atom_moves", lambda *a, **kw: (moves, []))
    monkeypatch.setattr(ap, "resolve_map_to_pdb", lambda *a: {
        i+1: atom_ for i, atom_ in enumerate(atoms) if complete or i != 2})
    args = ["build-rp", "--r-complex", str(path), "--ref-pdb", str(path),
            "--substrate-resname", "GPP", "--cofactor-resname", "SAM",
            "--curated-mapped-rxn", mapped, "--out", str(out)]
    for flag in ["--substrate-sdf", "--cofactor-sdf", "--product-substrate-sdf", "--product-cofactor-sdf"]:
        args.extend([flag, str(cofactor if "cofactor" in flag else sdf)])
    result = CliRunner().invoke(cli, args)
    assert (result.exit_code == 0) == complete, result.output
    assert (out / "P_complex.pdb").exists() == complete
    report = json.loads((out / "build_rp.json").read_text())
    assert report["resolve"]["n_resolved"] == (2 if complete else 1)


def test_mapping_sanity_rejects_element_swap_before_projection():
    report = ap.sanity_check_mapping("[CH3:1][OH:2]>>[OH:1][CH3:2]")
    assert report["formula_conserved"]
    assert not report["atom_mapping_valid"]


@pytest.mark.parametrize("survives", [True, False])
def test_actual_map_output_is_accepted_by_build(tmp_path, monkeypatch, survives):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    import pairzyme.docking.coupled as coupled

    mapping, rec = tmp_path / "map.json", tmp_path / "rec.pdb"
    rec.write_text("")
    for state, smiles in (("R", "CCO"), ("P", "CC=O")):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=1)
        with Chem.SDWriter(str(tmp_path / f"{state}.sdf")) as writer:
            writer.write(mol)
    result = CliRunner().invoke(cli, ["map", "-r", "CCO>>CC=O", "--mapper", "mcs", "--out", str(mapping)])
    assert result.exit_code == 0, result.output
    observed = []
    def fake(spec):
        observed.append(spec)
        paths = {}
        for state in ("R", "P"):
            paths[state] = spec.out_dir / f"complex_{state}_top1.pdb"
            mol = Chem.SDMolSupplier(str(spec.state_sdf[state]), removeHs=False)[0]
            coupled._rdkit_mol_to_pdb(mol, paths[state], resname="UNL")
        candidate = coupled.CoupledCandidate("R", {"R": -5.0, "P": -4.0}, {"R": 0.0, "P": 0.1}, {"R": 0.0, "P": 0.1},
                                             {"R": 0, "P": 0}, "consensus", paths)
        return coupled.CoupledResult.write(spec, [candidate] if survives else [], "X", order="default")
    monkeypatch.setattr(coupled, "run_coupled", fake)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"case": "test", "receptor": "rec.pdb", "pocket_center": [0, 0, 0],
        "pocket_size": [20, 20, 20], "states": {"R": "R.sdf", "P": "P.sdf"},
        "maps": [{"sides": ["R", "P"], "path": "map.json"}], "coupled": {"seed_state": "R"}}))
    result = CliRunner().invoke(cli, ["build", "--config", str(cfg), "--out", str(tmp_path / "out")])
    assert (result.exit_code == 0) == survives, result.output
    if survives:
        table = json.loads((tmp_path / "out/components.json").read_text())
        assert [c["smiles"] for s in "RP" for c in table[s]] == ["CCO", "CC=O"]
        assert [len(table[s][0]["atoms"]) for s in "RP"] == [3, 3]
    else:
        assert "no candidate passed the checks" in result.output
    assert len(observed) == 1


def run_control(tmp_path, monkeypatch, *, mode="valid", multi=False):
    import pairzyme.aam.mcs_mapper as mapper
    import pairzyme.docking.build as build_module
    import pairzyme.validation.structure_check as validator
    mapped = "[CH3:1][OH:2]>>[CH2:1]=[O:2]"
    if multi:
        mapped = "[CH3:1][OH:2].[NH3:3]>>[CH2:1]=[O:2].[NH3:3]"
    monkeypatch.setattr(mapper, "map_reaction_mcs", lambda _: SimpleNamespace(
        mapped_rxn=mapped, confidence=1.0, alternatives=[], n_unmapped=0, n_unmapped_h=0))
    cfg, out = tmp_path / "build.yaml", tmp_path / "run"
    cfg.write_text(yaml.safe_dump({"states": {"R": "r.sdf", "P": "p.sdf"}}))
    (out / "build").mkdir(parents=True)
    (out / "build/final_candidate_R_complex.pdb").write_text("STALE\n")
    calls = []
    def build(config, out_dir, **kw):
        paths = {s: str(Path(out_dir) / f"current_{s}.pdb") for s in ("R", "P")}
        final = {"complex_pdb_by_state": paths, "components_by_state": {
            s: [{"residue": "X:1", "smiles": smiles, "part_of_protein": False}] for s, smiles in (("R", "CO"), ("P", "C=O"))}}
        if mode.startswith("missing_"):
            del paths[mode[-1].upper()]
        if mode.startswith("empty_"):
            final["components_by_state"][mode[-1].upper()] = []
        return {"final_candidate": None if mode == "no_candidate" else final, "summary_json": "summary.json"}
    def validate(path, smiles, residue, *, linked):
        calls.append((str(path), smiles, residue))
        return {"residue": residue, "smiles": smiles, "ok": not (mode == "bad_p" and "current_P" in str(path)), "failed": {}}
    monkeypatch.setattr(build_module, "build_from_config", build)
    monkeypatch.setattr(validator, "validate_component", validate)
    result = CliRunner().invoke(cli, ["run", "--reaction-smiles", mapped, "--out", str(out), "--mapper", "mcs",
                                      "--build-yaml", str(cfg)])
    return result, calls, out


@pytest.mark.parametrize("mode", ["valid", "no_candidate", "bad_p", "missing_p", "missing_r", "empty_p"])
def test_run_uses_current_manifest_and_validates_both_states(tmp_path, monkeypatch, mode):
    result, calls, out = run_control(tmp_path, monkeypatch, mode=mode)
    assert all("final_candidate_R" not in path for path, *_ in calls)
    assert (result.exit_code == 0) == (mode == "valid"), result.output
    absent = mode[-1].upper() if mode.startswith(("missing_", "empty_")) else None
    if mode != "no_candidate":
        assert [c[1:] for c in calls] == [(smiles, "X:1") for s, smiles in (("R", "CO"), ("P", "C=O")) if s != absent]
    report = json.loads((out / "validate/validation.json").read_text())
    if absent:
        assert set(report["endpoints"]) == {"R", "P"} and report["endpoints"][absent]["status"] == "missing"
        assert f"state {absent}" in result.output and f"- {absent}: missing" in (out / "REPORT.md").read_text()
    assert report["overall_ok"] == (mode == "valid")
    assert ("Problem:" in (out / "REPORT.md").read_text()) == (mode != "valid")


def test_run_reports_molecules_that_the_build_did_not_place(tmp_path, monkeypatch):
    result, _, out = run_control(tmp_path, monkeypatch, multi=True)
    assert result.exit_code != 0
    report = json.loads((out / "validate/validation.json").read_text())
    assert not report["overall_ok"]
    assert all(e["status"] == "incomplete" and "2 molecules" in e["reason"] for e in report["endpoints"].values())
