"""Regression tests for structure I/O, prediction collection and MD handoff."""

from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tarfile

from click.testing import CliRunner
import gemmi
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.backends.boltz import BoltzBackend
from pairzyme.cli import cli
from pairzyme.handoff import prepare_handoff
from pairzyme.ligand_conect import add_ligand_conect
from pairzyme.mdflow_input import build_mdflow_input
from pairzyme.pose_select import receptor_atom
from pairzyme.preflight import preflight
from pairzyme.receptor.cofactor_state import build_cofactor_state, check_stereo
from pairzyme.receptor.curator import curate_receptor
from pairzyme.validation.structure_check import validate_component, validate_complex


def atom(i, name, res, chain, number, x, el, *, y=0, icode=" ", charge="", het=True):
    record = "HETATM" if het else "ATOM  "
    field = f"{name:<4}" if len(el) == 2 else f" {name:<3}"
    return (f"{record}{i:5d} {field} {res:>3} {chain}{number:4d}{icode}   "
            f"{x:8.3f}{y:8.3f}{0:8.3f}  1.00  0.00          {el:>2}{charge}\n")


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def invoke(*args):
    return CliRunner().invoke(cli, list(map(str, args)))


def cif_from(pdb, destination):
    gemmi.read_structure(str(pdb)).make_mmcif_document().write_file(str(destination))
    return destination


PROTEIN = atom(1, "CA", "ALA", "A", 1, 20, "C", het=False)
WATER = atom(2, "O", "LIG", "X", 10, 0, "O")
LINK_GLY = (
    atom(2, "N", "GLY", "A", 20, 0, "N", het=False)
    + atom(3, "CA", "GLY", "A", 20, 0, "C", y=1.4, het=False)
    + atom(4, "C", "GLY", "A", 20, 1.4, "C", y=1.4, het=False)
    + atom(5, "O", "GLY", "A", 20, 2, "O", y=2.4, het=False)
)
GLY_BONDS = "CONECT    2    3\nCONECT    3    4\nCONECT    4    5    5\n"
ALDEHYDE = (atom(2, "C1", "LIG", "X", 1, 0, "C") + atom(3, "C2", "LIG", "X", 1, 1.49, "C")
            + atom(4, "O1", "LIG", "X", 1, 2.10, "O", y=1.06))


def spec(root, pdb, **overrides):
    return put(root, "spec.yaml", yaml.safe_dump({
        "complex": str(pdb), "protein": {"chains": ["A"]}, **overrides,
    }))


def test_cofactor_writes_target_charge_bonds_and_hydrogens(tmp_path):
    formate = atom(2, "O1", "FMT", "X", 10, 0, "O") + atom(3, "C1", "FMT", "X", 10, 1.22, "C")
    formate += atom(4, "O2", "FMT", "X", 10, 1.85, "O", y=1.14, charge="1-")
    metal = atom(5, "ZN", "ZN", "M", 1, -2.2, "ZN")
    link = "LINK         O1  FMT X  10                ZN    ZN M   1     1555   1555  2.20\n"
    inp = put(tmp_path, "source.pdb", link + PROTEIN + formate + metal
              + "CONECT    3    2    2    4    4\nCONECT    5    2\nEND\n")
    table = put(tmp_path, "map.csv", "crystal_atom,target_index\nO1,0\nC1,1\nO2,2\n")
    out = tmp_path / "out.pdb"
    build_cofactor_state(inp, "X", 10, "FMT", "O=CO", out, "FMA", mapping_csv=table)
    lines = out.read_text().splitlines()
    residue = [line for line in lines if line.startswith("HETATM") and line[21] == "X"]
    assert len(residue) == 5 and all(not line[78:80].strip() for line in residue)
    assert "CONECT    5    2" in lines and any(line.startswith("LINK") and "FMA" in line for line in lines)
    assert validate_complex(out, "O=CO", ligand_chain="X").overall_ok


def test_check_stereo_reports_double_bond(tmp_path):
    para = [
        atom(1, "F1", "LIG", "X", 1, -.69, "F", y=1.15),
        atom(2, "C1", "LIG", "X", 1, 0, "C"),
        atom(3, "C2", "LIG", "X", 1, 1.32, "C"),
        atom(4, "F2", "LIG", "X", 1, 2.01, "F", y=-1.15),
    ]
    pdb = put(tmp_path, "trans.pdb", "".join(para) + "END\n")
    for smiles, status in (("F/C=C/F", "matches"), ("F/C=C\\F", "differs"), ("FC=CF", "not specified")):
        result, = check_stereo(pdb, smiles, "LIG")
        assert result["bonds"][0]["status"] == status
        assert result["ok"] == (status != "differs")


def test_curate_verifies_only_retained_ligand(tmp_path):
    second = atom(3, "C", "LIG", "B", 10, 10, "C")
    receptor = atom(1, "CA", "GLY", "B", 1, 20, "C", het=False)
    pdb = put(tmp_path, "two.pdb", receptor + WATER + second + "END\n")
    args = ("curate", "--pdb", pdb, "--mode", "product", "--ligand", "LIG")
    fail = invoke(*args, "--chain", "B", "--verify-smiles", "O", "--out", tmp_path / "fail")
    assert fail.exit_code == 1 and not json.loads(fail.stdout)["verify_atom_order"]["matched"]
    ambiguous = invoke(*args, "--verify-smiles", "O", "--out", tmp_path / "ambiguous")
    assert ambiguous.exit_code != 0 and "--ligand-residue" in ambiguous.output
    good = invoke(*args, "--verify-smiles", "C", "--ligand-residue", "B:10", "--out", tmp_path / "good")
    assert good.exit_code == 0 and json.loads(good.stdout)["verify_atom_order"]["n_atoms_pdb"] == 1


def test_prediction_keeps_each_entity_copy(tmp_path):
    fasta = put(tmp_path, "protein.fasta", ">p\nAGV\n")
    sdf = tmp_path / "ligand.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(Chem.MolFromSmiles("CCO"))
    for backend in ("af3", "boltz"):
        config = put(tmp_path, backend + ".yaml", yaml.safe_dump({
            "case": "test", "backend": backend, "protein_fasta": str(fasta), "seeds": [1],
            "ligand_entities": {"s": {"sdf": str(sdf)}, "mg": {"ccd": "MG"}},
            "state_composition": {"R": ["s", "mg", "mg"], "P": ["s", "mg"]},
        }))
        out = tmp_path / backend
        result = invoke("predict", "--config", config, "--steps", "prepare", "--out", out)
        assert result.exit_code == 0, result.output
        for state, count in (("R", 2), ("P", 1)):
            job, = (out / "prepared").glob(f"*_{state}_seed1.*")
            ligands = [entry["ligand"] for entry in yaml.safe_load(job.read_text())["sequences"]
                       if "ligand" in entry]
            assert sum(row.get("ccdCodes") == ["MG"] or row.get("ccd") == "MG" for row in ligands) == count
            assert len({row["id"] for row in ligands}) == count + 1


def test_boltz_confidence_matches_model_name(tmp_path):
    pdb = put(tmp_path, "source.pdb", PROTEIN + WATER + "END\n")
    source = tmp_path / "models"
    source.mkdir()
    for index, score in enumerate((.97, .51, None)):
        cif_from(pdb, source / f"sample_model_{index}.cif")
        if score is not None:
            put(source, f"confidence_sample_model_{index}.json", json.dumps({"confidence_score": score}))
    collected = BoltzBackend().collect(source, tmp_path / "out", {})
    assert [json.loads((p / "pocket.json").read_text()).get("ranking_score") for p in collected] == [.97, .51, None]


def pdbqt(root, file, x, el="C"):
    return put(root, f"_multipass/{file}",
               f"MODEL 1\nREMARK minimizedAffinity -5\nREMARK SMILES {el}\nREMARK SMILES IDX 1 1\n"
               + atom(1, el, "LIG", "X", 1, x, el) + "ENDMDL\n")


def test_select_pose_writes_the_ranked_file(tmp_path):
    receptor = put(tmp_path, "rec.pdb", PROTEIN + "END\n")
    first = pdbqt(tmp_path, "multipass_seed7.pdbqt", 23)
    second = pdbqt(tmp_path, "multipass_seed7_repeat.pdbqt", 28)
    args = ("select-pose", "--docked", tmp_path, "--receptor", receptor,
            "--receptor-atom", "A:1:CA", "--ligand-smarts", "C")
    out = tmp_path / "out"
    result = invoke(*args, "--out", out)
    assert result.exit_code == 0, result.output
    chosen = json.loads((out / "selection.json").read_text())["chosen"]
    output = next(line for line in (out / "complex.pdb").read_text().splitlines()
                  if line.startswith("HETATM") and line[76:78].strip() == "C")
    assert float(output[30:38]) == 23 and Path(chosen["file"]) == first
    ambiguous = invoke(*args, "--pose", "7:1", "--out", tmp_path / "ambiguous")
    assert ambiguous.exit_code != 0 and first.name in ambiguous.output and second.name in ambiguous.output
    explicit = invoke(*args, "--pose", f"{second}:7:1", "--out", tmp_path / "explicit")
    assert explicit.exit_code == 0 and second.name in (tmp_path / "explicit/selection.json").read_text()


def test_handoff_matches_elements_and_neighbours_for_each_map(tmp_path):
    pdb = put(tmp_path, "gly.pdb", LINK_GLY + GLY_BONDS + "END\n")
    component = {"residue": "A:20", "resname": "GLY", "part_of_protein": True,
                 "smiles": "[NH2:1][CH2:2][CH:3]=[O:4]"}
    for name, maps, status in (("right", (1, 2, 3, 4), "candidate_for_review"),
                               ("elements", (4, 2, 3, 1), "rejected"),
                               ("neighbours", (1, 3, 2, 4), "rejected")):
        component["atoms"] = [{"name": n, "map": m} for n, m in zip(("N", "CA", "C", "O"), maps)]
        result = prepare_handoff(pdb, None, tmp_path / name, components=[component])
        assert result["status"] == status


@pytest.mark.parametrize("mapped, swap", [
    ("[CH3:1][C:2](=[O:3])[OH:4]", (3, 4)),                                        # acid: C=O and C-OH
    ("[CH3:1][C:2](=[NH:3])[NH2:4]", (3, 4)),                                      # amidine
    ("[CH3:1][O:2][P:3](=[O:4])([OH:5])[O-:6]", (5, 6)),                           # OH and O-, both single bonds
    ("[CH2:1]=[CH:2][CH:3]([OH:4])[CH2:5][CH3:6]", ((1, 6), (2, 5))),              # vinyl and ethyl arms
    ("[cH:1]1[cH:2][nH:3][cH:4][n:5]1", None)])
def test_handoff_compares_bond_orders_and_charges_for_each_map(tmp_path, mapped, swap):
    mol = Chem.MolFromSmiles(mapped)
    number = {a.GetIdx(): a.GetAtomMapNum() for a in mol.GetAtoms()}
    plain = Chem.Mol(mol)
    for a in plain.GetAtoms():
        a.SetAtomMapNum(0)
    mol = Chem.AddHs(plain)
    assert AllChem.EmbedMolecule(mol, randomSeed=2) == 0
    text = PROTEIN.replace("20.000", "40.000") + "".join(
        f"{ln[:46]}{p[2]:8.3f}{ln[54:]}" for ln, p in (
            (atom(a.GetIdx() + 2, f"{a.GetSymbol()}{a.GetIdx() + 1}", "LIG", "X", 1, p[0], a.GetSymbol(), y=p[1]), p)
            for a, p in zip(mol.GetAtoms(), mol.GetConformer().GetPositions())))
    smiles = Chem.MolToSmiles(plain)
    add_ligand_conect(put(tmp_path, "plain.pdb", text + "END\n"), tmp_path / "c.pdb", [f"LIG:{smiles}"])
    component = {"residue": "X:1", "resname": "LIG", "part_of_protein": False, "smiles": smiles, "mapped_smiles": mapped}
    pairs = [] if swap is None else [swap] if isinstance(swap[0], int) else list(swap)
    exchanged = {x: y for a, b in pairs for x, y in ((a, b), (b, a))}
    for name, maps, status in (("right", {}, "candidate_for_review"), ("swapped", exchanged, "rejected")):
        if name == "swapped" and swap is None:
            continue
        component["atoms"] = [{"name": f"{a.GetSymbol()}{i + 1}", "map": maps.get(number[i], number[i])}
                              for i, a in enumerate(plain.GetAtoms())]
        result = prepare_handoff(tmp_path / "c.pdb", None, tmp_path / name, components=[component])
        checks = json.loads((tmp_path / name / "validation.json").read_text())["components"][0]
        assert result["status"] == status, checks["failed"]
        if name == "swapped":
            wrong = checks["failed"]["atom_table"]["bond_orders_or_charges"]
            assert {number[int(n[1:]) - 1] for n in wrong} >= set(exchanged)


def test_curate_to_mdflow_preserves_hybrid36_residue_numbers(tmp_path):
    path = put(tmp_path, "seed.pdb", PROTEIN + atom(2, "CA", "HIS", "A", 2, 0, "C", icode="B", het=False)
               + atom(3, "CA", "HIS", "A", -7, 5, "C", het=False) + "END\n")
    structure = gemmi.read_structure(str(path))
    residues = list(structure[0][0])
    for residue in residues:
        if residue.seqid.num > 0:
            residue.seqid = gemmi.SeqId(9999 + residue.seqid.num, residue.seqid.icode)
    cif = tmp_path / "large.cif"
    structure.make_mmcif_document().write_file(str(cif))
    curated = curate_receptor(cif, tmp_path / "curated", source_mode="apo", pocket_center=(0, 0, 0))
    out = tmp_path / "md"
    build_mdflow_input(spec(tmp_path, curated.receptor_pdb), out)
    written = gemmi.read_structure(str(out / "complex_md.pdb"))
    assert {str(res.seqid) for res in written[0][0]} == {"10000", "10001B", "-7"}


def test_protonation_selects_exact_insertion_code(tmp_path):
    pdb = put(tmp_path, "his.pdb", atom(1, "CA", "HIS", "A", 7, 0, "C", het=False)
              + atom(2, "CA", "HIS", "A", 7, 4, "C", icode="A", het=False) + "END\n")
    config = spec(tmp_path, pdb, protein={"chains": ["A"], "protonation": {"A:7": "HIE", "A:7A": "HIP"}})
    build_mdflow_input(config, tmp_path / "out")
    assert [(ln[17:20], ln[22:27]) for ln in (tmp_path / "out/complex_md.pdb").read_text().splitlines()
            if ln.startswith("ATOM")] == [("HIE", "   7 "), ("HIP", "   7A")]


def test_supplied_parameter_files_keep_distinct_content(tmp_path):
    second = (atom(5, "C1", "SUB", "Y", 1, 8, "C") + atom(6, "C2", "SUB", "Y", 1, 9.49, "C")
              + atom(7, "O1", "SUB", "Y", 1, 10.10, "O", y=1.06))
    pdb = put(tmp_path, "input.pdb", PROTEIN + ALDEHYDE + second + "END\n")
    for chain, prep in (("X", "first"), ("Y", "second")):
        put(tmp_path, f"{chain}/params.prepi", prep)
        put(tmp_path, f"{chain}/params.frcmod", "same")
    entries = [{"from": {"chain": c}, "smiles": "CC=O", "prep": f"{c}/params.prepi",
                "frcmod": f"{c}/params.frcmod"} for c in ("X", "Y")]
    out = tmp_path / "md"
    build_mdflow_input(spec(tmp_path, pdb, components=entries), out)
    ff = yaml.safe_load((out / "system.yaml").read_text())["forcefield"]
    assert [(out / name).read_text() for name in ff["custom_prep"]] == ["first", "second"]
    assert [(out / name).read_text() for name in ff["custom_frcmod"]] == ["same"]


def test_curation_uses_link_atom_elements_in_pdb_and_cif(tmp_path):
    asp = atom(1, "OD1", "ASP", "A", 141, 0, "O", het=False)
    heme = atom(2, "FE", "HEM", "A", 300, 2.1, "FE")
    link = f"LINK        {asp[12:27]}{'':15}{heme[12:27]}     1555   1555  2.10\n"
    pdb = put(tmp_path, "heme.pdb", link + asp + heme + "END\n")
    cif = cif_from(pdb, tmp_path / "heme.cif")
    for source in (pdb, cif):
        out = curate_receptor(source, tmp_path / source.suffix[1:], source_mode="apo", pocket_center=(0, 0, 0), keep_static=["HEM"])
        assert sum(ln.startswith("LINK") for ln in out.receptor_pdb.read_text().splitlines()) == 1


def test_mdflow_accepts_manganese_and_halide_by_element_and_charge(tmp_path):
    pdb = put(tmp_path, "ions.pdb", PROTEIN + atom(2, "MN", "MNY", "M", 10, 0, "MN")
              + atom(3, "BR", "BRX", "M", 11, 8, "BR") + "END\n")
    ions = [{"from": {"chain": "M", "resseq": n}, "smiles": s} for n, s in ((10, "[Mn+2]"), (11, "[Br-]"))]
    result = build_mdflow_input(spec(tmp_path, pdb, components=ions), tmp_path / "out")
    assert [row["net_charge"] for row in result["components"]] == [2, -1]


def test_cofactor_commands_accept_insertion_code_selector(tmp_path):
    pdb = put(tmp_path, "waters.pdb", PROTEIN + WATER + atom(3, "O", "LIG", "X", 10, 5, "O", icode="A")
              + "END\n")
    args = ("--pdb", pdb, "--resname", "LIG", "--smiles", "O")
    check = invoke("check-stereo", *args, "--resseq", "X:10A")
    assert check.exit_code == 0 and json.loads(check.stdout)[0]["residue"] == "LIG X:10A"
    assert invoke("check-stereo", *args, "--chain", "X", "--resseq", "10").exit_code != 0
    out = tmp_path / "state.pdb"
    result = invoke("cofactor-state", *args, "--resseq", "X:10A", "--out-resname", "HOH", "--out", out)
    assert result.exit_code == 0 and "HOH X  10A" in out.read_text() and WATER in out.read_text()


def test_select_pose_accepts_atom_on_insertion_code():
    lines = [atom(1, "OD2", "ASP", "A", -7, 0, "O", het=False),
             atom(2, "OD2", "ASP", "A", -7, 5, "O", icode="A", het=False)]
    assert list(receptor_atom(lines, "A:-7A:OD2")) == [5, 0, 0]


def test_metal_donor_clearance_matches_validate(tmp_path):
    receptor = put(tmp_path, "receptor.pdb", PROTEIN + atom(2, "MG", "MG", "M", 1, 0, "MG") + "END\n")
    for x, exit_code in ((1.90, 0), (1.60, 1)):
        pdbqt(tmp_path, "multipass_seed7.pdbqt", x, "O")
        out = tmp_path / str(x)
        result = invoke("select-pose", "--receptor", receptor, "--docked", tmp_path, "--receptor-atom", "MG:MG",
                        "--ligand-smarts", "O", "--out", out)
        assert result.exit_code == exit_code, result.output
        complex_pdb = put(tmp_path, "combined.pdb", receptor.read_text().removesuffix("END\n")
                          + atom(3, "O", "LIG", "X", 1, x, "O") + "END\n")
        assert validate_complex(complex_pdb, "O").overall_ok == (exit_code == 0)


def test_linked_validation_uses_peptide_bond_not_residue_number(tmp_path):
    # 1.33 A from C, 2.2 A from O: the angles of a peptide bond
    flank = atom(6, "N", "GLY", "A", 40, 2.06, "N", y=0.25, het=False)
    pdb = put(tmp_path, "gap.pdb", LINK_GLY + flank + GLY_BONDS + "END\n")
    assert validate_component(pdb, "NCC=O", "A:20", linked=True)["ok"]
    impostor = atom(6, "O", "GLY", "A", 21, 2.06, "O", y=0.25, het=False)
    pdb = put(tmp_path, "number_only.pdb", LINK_GLY + impostor + GLY_BONDS + "END\n")
    assert "clash" in validate_component(pdb, "NCC=O", "A:20", linked=True)["failed"]


@pytest.mark.parametrize("name, el, x, y, record, clash", [
    ("N", "N", 1.6, 1.2, "", True),                       # 0.28 A from C: no peptide bond
    ("N", "N", 2.06, 0.25, "", False),                    # peptide bond, 1.33 A
    ("CA", "C", 2.06, 0.25, "", True),                    # not the atom that a peptide bond joins
    ("SG", "S", 0.0, 3.2, "CONECT    3    6\n", False),   # recorded bond to CA, 1.8 A
    ("SG", "S", 0.0, 3.2, "", True),                      # the same place without a bond
    ("SG", "S", 0.0, 1.8, "CONECT    3    6\n", True),    # recorded, but at an impossible distance
])
def test_only_the_bond_to_a_neighbouring_residue_is_no_clash(tmp_path, name, el, x, y, record, clash):
    neighbour = atom(6, name, "CYS" if el == "S" else "GLY", "A", 21, x, el, y=y, het=False)
    result = validate_component(put(tmp_path, "a.pdb", LINK_GLY + neighbour + GLY_BONDS + record + "END\n"),
                                "NCC=O", "A:20", linked=True)
    own = {"N": (0, 0), "CA": (0, 1.4), "C": (1.4, 1.4), "O": (2, 2.4)}
    closest = min(((x - a) ** 2 + (y - b) ** 2) ** 0.5 for a, b in own.values())
    assert ("clash" in result["failed"]) == clash and result["ok"] != clash
    if clash:
        assert result["failed"]["clash"]["closest_A"] == pytest.approx(closest, abs=0.002)


def test_other_atoms_of_a_bonded_residue_can_clash(tmp_path):
    """The next residue is bonded by N, and its CB lies on the O of the checked residue."""
    neighbour = (atom(6, "N", "ALA", "A", 21, 2.06, "N", y=0.25, het=False)
                 + atom(7, "CB", "ALA", "A", 21, 2.9, "C", y=2.9, het=False))
    result = validate_component(put(tmp_path, "a.pdb", LINK_GLY + neighbour + GLY_BONDS + "END\n"), "NCC=O", "A:20", linked=True)
    assert result["failed"] == {"clash": {"closest_A": pytest.approx(1.03, abs=0.01)}}


def test_predict_collect_counts_failures_and_preserves_scores(tmp_path):
    bad = put(tmp_path, "apo.pdb", PROTEIN + "END\n")
    out = tmp_path / "only_bad"
    bad_result = invoke("predict", "--steps", "collect", "--out", out, bad)
    assert bad_result.exit_code == 1 and "0 of 1" in bad_result.output
    pdb = put(tmp_path, "holo.pdb", PROTEIN + WATER + "END\n")
    job = tmp_path / "job"
    model_dir = job / "seed-1_sample-0"
    model_dir.mkdir(parents=True)
    cif_from(pdb, model_dir / "job_model.cif")
    put(job, "ranking_scores.csv", "seed,sample,ranking_score\n1,0,0.87\n")
    cif_from(pdb, job / "job_model.cif")
    put(job, "job_summary_confidences.json", '{"ranking_score": 0.91}')
    out = tmp_path / "mixed"
    result = invoke("predict", "--steps", "collect", "--backend", "af3", "--out", out, job, bad)
    assert result.exit_code == 0 and "2 of 3" in result.output
    scores = {p.parent.name: json.loads(p.read_text())["ranking_score"]
              for p in (out / "receptors").glob("*/pocket.json")}
    assert scores == {"job_model": .91, "seed-1_sample-0_job_model": .87}


def test_preflight_resolves_python_after_runner_environment(tmp_path):
    put(tmp_path, "app/run_alphafold.py", "")
    put(tmp_path, "app/models/weights", "fixture")
    put(tmp_path, "db/database", "fixture")
    for exe in ("jackhmmer", "nhmmer", "hmmalign", "hmmsearch", "hmmbuild"):
        put(tmp_path, f"hmmer/{exe}", "#!/bin/sh\nexit 0\n").chmod(0o755)
    executable = put(tmp_path, "bin/af3_test_python", "#!/bin/sh\nexit 7\n")
    executable.chmod(0o755)
    config = put(tmp_path, "af3.yaml", yaml.safe_dump({
        "af3_dir": "app", "db_dir": "db", "hmmer_bindir": "hmmer", "python": executable.name,
        "preflight": f'cd "{tmp_path}"\nexport PATH="{executable.parent}:$PATH"',
    }))
    checks = preflight("af3", config)
    assert checks["ok"] and next(c["path"] for c in checks["checks"] if c["name"] == "af3_python") == str(executable)


def test_distance_bonds_always_writes_single_bonds(tmp_path):
    path = put(tmp_path, "aldehyde.pdb", ALDEHYDE + "END\n")
    for use_distances, orders in ((True, [1, 1]), (False, [1, 2])):
        out = tmp_path / "ligand.pdb"
        add_ligand_conect(path, out, ["LIG:CC=O"], distance_bonds=use_distances)
        mol = Chem.MolFromPDBFile(str(out), sanitize=False, proximityBonding=False)
        assert sorted(b.GetBondTypeAsDouble() for b in mol.GetBonds()) == orders


def test_sdist_contains_local_documentation_targets(tmp_path):
    origin = Path.cwd()
    copy = tmp_path / "tree"
    shutil.copytree(origin, copy, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.egg-info", "dist", "build"))
    subprocess.run([sys.executable, "-c",
                    "from setuptools.build_meta import build_sdist; build_sdist('dist')"],
                   cwd=copy, capture_output=True, check=True, timeout=60)
    archive, = (copy / "dist").glob("*.tar.gz")
    with tarfile.open(archive) as tf:
        files = {name.split("/", 1)[1] for name in tf.getnames() if "/" in name}
    expected = {"README.md", "README.ja.md", "docs/figures/overview.svg", "docs/figures/overview.ja.svg"}
    for path in [*origin.glob("README*.md"), *origin.glob("docs/**/*.md"), *origin.glob("skills/**/*.md")]:
        expected.add(str(path.relative_to(origin)))
        text = path.read_text()
        links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
        for markdown_link in links:
            link = markdown_link.split("#")[0]
            if link and "://" not in link:
                target = (path.parent / link).resolve()
                if target.is_file() and target.is_relative_to(origin):
                    expected.add(str(target.relative_to(origin)))
    assert not expected - files, sorted(expected - files)


def test_mdflow_counts_nucleic_acid_separately_and_requires_force_field(tmp_path):
    dna = atom(2, "P", "DA", "D", 5, 3, "P", het=False)
    pdb = put(tmp_path, "enzyme.pdb", PROTEIN + dna + "END\n")
    options = {"protein": {"chains": ["A", "D"]}}
    with pytest.raises(ValueError, match="mdflow.forcefield.general"):
        build_mdflow_input(spec(tmp_path, pdb, **options), tmp_path / "missing")
    cfg = spec(tmp_path, pdb, **options, mdflow={"forcefield": {"general": "DNA.OL15"}})
    out = tmp_path / "out"
    result = build_mdflow_input(cfg, out)
    assert (result["protein_heavy_atoms"], result["nucleic_acid_heavy_atoms"], result["other_heavy_atoms"]) == (1, 1, 0)
    assert yaml.safe_load((out / "system.yaml").read_text())["forcefield"]["general"] == "DNA.OL15"


def test_validate_cofactor_accepts_chain_number_and_insertion_code(tmp_path):
    pdb = put(tmp_path, "complex.pdb", PROTEIN + WATER
              + atom(3, "O", "COF", "A", 7, 3, "O")
              + atom(4, "O", "COF", "A", 7, 7, "O", icode="A") + "END\n")
    args = ("validate", "--complex-pdb", pdb, "--smiles", "O", "--cofactor-resname", "COF",
            "--cofactor-atom-name", "O")
    for selector, distance in (("A:7A", 7), ("A:7", 3)):
        result = invoke(*args, "--cofactor-resseq", selector)
        assert result.exit_code == 0, result.output
        check = next(c for c in json.loads(result.stdout)["checks"] if c["name"] == "nac_distance")
        assert check["details"]["closest_3_aa"] == [distance]
    assert invoke(*args, "--cofactor-resseq", "7").exit_code == 1


def _hybrid(number):
    """The five-column serial that gemmi writes for this number."""
    structure = gemmi.read_pdb_string(PROTEIN + "END\n")
    structure[0][0][0][0].serial = number
    options = gemmi.PdbWriteOptions()
    options.preserve_serial = True
    return next(ln[6:11] for ln in structure.make_pdb_string(options).splitlines() if ln.startswith("ATOM"))


def test_hybrid36_atom_serials_in_every_command_that_writes_bonds(tmp_path):
    serial = {i: _hybrid(99998 + i) for i in range(1, 11)}
    assert serial[1] == "99999" and serial[2] == "A0000"
    mol = Chem.AddHs(Chem.MolFromSmiles("CC=O"))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    lines = [atom(1, f"{a.GetSymbol()}{a.GetIdx() + 1}", "LIG", "X", 1, p[0], a.GetSymbol(), y=p[1])
             for a, p in zip(mol.GetAtoms(), mol.GetConformer().GetPositions())]
    lines = [f"{ln[:6]}{serial[i]}{ln[11:46]}{p[2]:8.3f}{ln[54:]}" for i, (ln, p) in enumerate(
        zip(lines, mol.GetConformer().GetPositions()), start=1)]
    source = put(tmp_path, "in.pdb", PROTEIN + "".join(lines) + "END\n")

    def bonds(path):
        """Bonds of the CONECT records by atom name, with the serials decoded by gemmi."""
        atoms = {a.atom.serial: a.atom.name for a in gemmi.read_structure(str(path))[0].all()}
        decode = {_hybrid(n): n for n in atoms}
        out = {}
        for ln in path.read_text().splitlines():
            if ln.startswith("CONECT"):
                a, *others = (atoms[decode[ln[i:i + 5]]] for i in range(6, len(ln.rstrip()), 5))
                for b in others:
                    out[frozenset((a, b))] = out.get(frozenset((a, b)), 0) + 1
        return out
    expected = {frozenset(f"{a.GetSymbol()}{a.GetIdx() + 1}" for a in (b.GetBeginAtom(), b.GetEndAtom())):
                int(b.GetBondTypeAsDouble()) for b in mol.GetBonds()}
    linked = tmp_path / "bonds.pdb"
    result = invoke("add-ligand-conect", "--pdb-in", source, "--pdb-out", linked, "--residue", "LIG:CC=O")
    assert result.exit_code == 0 and bonds(linked) == expected, result.output
    assert invoke("validate", "--complex-pdb", linked, "--smiles", "CC=O").exit_code == 0
    result = invoke("curate", "--pdb", linked, "--mode", "product", "--verify-smiles", "CC=O", "--out", tmp_path / "cur")
    assert result.exit_code == 0 and bonds(tmp_path / "cur/receptor.pdb") == expected, result.output
    result = invoke("cofactor-state", "--pdb", linked, "--resseq", "X:1", "--resname", "LIG", "--smiles", "CCO",
                    "--out-resname", "EOH", "--out", tmp_path / "state.pdb")
    assert result.exit_code == 0, result.output
    assert sorted(bonds(tmp_path / "state.pdb").values()) == [1] * 8      # the bonds of ethanol


def test_select_pose_continues_hybrid36_serials(tmp_path):
    receptor = put(tmp_path, "rec.pdb", PROTEIN.replace("    1", _hybrid(99999), 1) + "END\n")
    pdbqt(tmp_path, "multipass_seed1.pdbqt", 23)
    result = invoke("select-pose", "--docked", tmp_path, "--receptor", receptor, "--receptor-atom", "A:1:CA",
                    "--ligand-smarts", "C", "--out", tmp_path / "out")
    assert result.exit_code == 0, result.output
    written = [a.atom.serial for a in gemmi.read_structure(str(tmp_path / "out/complex.pdb"))[0].all()]
    assert written == list(range(99999, 99999 + len(written))) and len(written) == 6


@pytest.mark.parametrize("smiles, aromatic", [
    ("CC(=O)O", False), ("Cc1ncc(COP(=O)(O)O)c(C=O)c1O", False), ("Cc1ncc(COP(=O)(O)O)c(C=O)c1O", True),
    ("NC(=O)c1ccc[n+](C)c1", True)])
@pytest.mark.parametrize("selection", [(), ("--chain", "X")])
def test_curation_keeps_the_bond_table_of_mmcif(tmp_path, smiles, aromatic, selection):
    """The table names the bonds of the component; the coordinates alone have no bond orders."""
    mol = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    orders = Chem.Mol(mol)
    if not aromatic:
        Chem.Kekulize(orders, clearAromaticFlags=True)
    names = [f"{a.GetSymbol()}{a.GetIdx() + 1}" for a in mol.GetAtoms()]
    text = "".join(atom(i + 2, names[i], "LIG", "X", 1, p[0], a.GetSymbol(), y=p[1],
                        charge=f"{a.GetFormalCharge()}+" if a.GetFormalCharge() else "")
                   for i, (a, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions())))
    document = gemmi.read_structure(str(put(tmp_path, "a.pdb", PROTEIN + text + "END\n"))).make_mmcif_document()
    table = document.sole_block().init_loop("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
    word = {1.0: "SING", 2.0: "DOUB", 1.5: "AROM"}
    for b in orders.GetBonds():
        table.add_row(["LIG", names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()], word[b.GetBondTypeAsDouble()]])
    document.write_file(str(tmp_path / "a.cif"))
    result = invoke("curate", "--pdb", tmp_path / "a.cif", "--mode", "product", "--verify-smiles", smiles,
                    "--out", tmp_path / "out", *selection)
    assert result.exit_code == 0, result.output
    kept = Chem.MolFromPDBFile(str(tmp_path / "out/receptor.pdb"), proximityBonding=False)
    ligand = max(Chem.GetMolFrags(kept, asMols=True), key=lambda m: m.GetNumAtoms())
    assert Chem.MolToSmiles(ligand) == Chem.MolToSmiles(mol)


def _mmcif(root, smiles, word, *, table_hydrogens=True, table_charges=True, name="LIG"):
    """A complex with the component table of ``smiles``, whose bonds are named by ``word(bond)``."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    names = [f"{a.GetSymbol()}{a.GetIdx() + 1}" for a in mol.GetAtoms()]
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    text = "".join(f"{ln[:46]}{p[2]:8.3f}{ln[54:]}" for ln, p in (
        (atom(i + 2, names[i], name, "X", 1, p[0], mol.GetAtomWithIdx(i).GetSymbol(), y=p[1]), p)
        for i, p in enumerate(mol.GetConformer().GetPositions()) if i in heavy))
    document = gemmi.read_structure(str(put(root, "a.pdb", PROTEIN + text + "END\n"))).make_mmcif_document()
    atoms = document.sole_block().init_loop("_chem_comp_atom.", ["comp_id", "atom_id", "type_symbol", "charge"])
    for a in mol.GetAtoms():
        if table_hydrogens or a.GetIdx() in heavy:
            atoms.add_row([name, names[a.GetIdx()], a.GetSymbol(), str(a.GetFormalCharge()) if table_charges else "?"])
    bonds = document.sole_block().init_loop("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if table_hydrogens or {i, j} <= set(heavy):
            bonds.add_row([name, names[i], names[j], word(b)])
    document.write_file(str(root / "a.cif"))
    return root / "a.cif"


def _delocalized(value, terminal=True):
    """Aromatic bonds and those of carboxylates, phosphates, nitro and guanidinium groups are ``value``."""
    def word(b):
        ends = (b.GetBeginAtom(), b.GetEndAtom())
        plain = {1.0: "SING", 2.0: "DOUB", 3.0: "TRIP"}
        if b.GetIsAromatic():
            return value
        if terminal and "H" not in {a.GetSymbol() for a in ends}:
            for centre, end in (ends, ends[::-1]):
                heavy = [n for n in centre.GetNeighbors() if n.GetAtomicNum() > 1 and n.GetSymbol() == end.GetSymbol()
                         and n.GetDegree() - n.GetTotalNumHs(includeNeighbors=True) == 1]
                order = {b.GetOwningMol().GetBondBetweenAtoms(centre.GetIdx(), n.GetIdx()).GetBondTypeAsDouble() for n in heavy}
                if end.GetIdx() in {n.GetIdx() for n in heavy} and len(heavy) > 1 and 2.0 in order:
                    return value
        return plain[b.GetBondTypeAsDouble()]
    return word


@pytest.mark.parametrize("value", ["DELO", "AROM", "PI", "delo"])
@pytest.mark.parametrize("smiles", [
    "c1ccccc1", "Oc1ccccc1", "CC(=O)[O-]", "O=C([O-])c1ccc[nH]1", "Cc1c[nH]cn1", "O=[N+]([O-])c1ccccc1",
    "NC(=[NH2+])NC", "COP(=O)([O-])[O-]", "CS(=O)(=O)[O-]", "NC(=O)c1ccc[n+](C)c1", "Cc1ncc(C)s1", "Nc1ncnc2c1ncn2C",
    "COP(=O)(O)[O-]", "O=S([O-])CCN"])
def test_curation_writes_delocalized_bonds_of_mmcif_as_a_valid_molecule(tmp_path, smiles, value):
    path = _mmcif(tmp_path, smiles, _delocalized(value))
    assert value in path.read_text()
    result = invoke("curate", "--pdb", path, "--mode", "product", "--verify-smiles", smiles, "--out", tmp_path / "out")
    assert result.exit_code == 0, result.output
    kept = Chem.MolFromPDBFile(str(tmp_path / "out/receptor.pdb"), proximityBonding=False)
    ligand = max(Chem.GetMolFrags(kept, asMols=True), key=lambda m: m.GetNumAtoms())
    assert Chem.MolToSmiles(ligand, isomericSmiles=False) == Chem.CanonSmiles(smiles)


@pytest.mark.parametrize("smiles", ["c1ccccc1", "Oc1ccccc1", "c1ccncc1", "c1cc[nH]c1", "c1ccoc1", "Cc1ccc2ccccc2c1"])
@pytest.mark.parametrize("value", ["DELO", "AROM"])
def test_delocalized_rings_without_hydrogens_or_charges(tmp_path, smiles, value):
    path = _mmcif(tmp_path, smiles, _delocalized(value), table_hydrogens=False, table_charges=False)
    result = invoke("curate", "--pdb", path, "--mode", "product", "--verify-smiles", smiles, "--out", tmp_path / "out")
    assert result.exit_code == 0, result.output


def test_other_values_of_the_mmcif_bond_order(tmp_path):
    """The dictionary has sing, doub, trip, quad, arom, poly, delo and pi; `.` stands for the default, sing."""
    def orders(root, smiles, word):
        root.mkdir()
        invoke("curate", "--pdb", _mmcif(root, smiles, word), "--mode", "product", "--ligand", "LIG", "--out", root / "out")
        counts = {}
        for ln in (root / "out/receptor.pdb").read_text().splitlines():
            if ln.startswith("CONECT"):
                a, *others = ln[6:].split()
                counts.update({(a, b): others.count(b) for b in others})
        return sorted(counts.values())
    assert orders(tmp_path / "a", "CC#N", _delocalized("DELO")) == [1, 3]
    assert orders(tmp_path / "b", "CCO", lambda b: ".") == [1, 1]
    assert orders(tmp_path / "c", "CCO", lambda b: "POLY") == [1, 1]
    assert orders(tmp_path / "d", "CC", lambda b: "QUAD" if b.GetBeginAtom().GetSymbol() == b.GetEndAtom().GetSymbol() else "SING") == [4]
    # an unknown order, or a nitro group without charges, is not guessed
    assert orders(tmp_path / "e", "CCO", lambda b: "?") == []
    (tmp_path / "f").mkdir()
    path = _mmcif(tmp_path / "f", "C[N+](=O)[O-]", _delocalized("DELO"), table_charges=False)
    result = invoke("curate", "--pdb", path, "--mode", "product", "--verify-smiles", "C[N+](=O)[O-]", "--out", tmp_path / "f/out")
    assert result.exit_code == 1
