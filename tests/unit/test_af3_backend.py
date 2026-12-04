"""Unit tests for backends.af3.AF3Backend (M1 thin adapter over write_jobs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


from enzyrxpair.backends.af3 import AF3Backend, _split_entities
from enzyrxpair.common.run_inputs import LigandEntity, RunInputs, TemplateSpec


def _make_sdf(tmp_path: Path, name: str, smiles: str) -> Path:
    """Write a tiny SDF with one molecule built from ``smiles``."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    out = tmp_path / f"{name}.sdf"
    w = Chem.SDWriter(str(out))
    w.write(mol)
    w.close()
    return out


def test_split_entities_basic(tmp_path: Path) -> None:
    gpp_sdf = _make_sdf(tmp_path, "gpp", "CC(=CCO)C")
    mgpp_sdf = _make_sdf(tmp_path, "mgpp", "CCC(=CCO)C")
    entities = {
        "GPP": LigandEntity(name="GPP", sdf=gpp_sdf),
        "MGPP": LigandEntity(name="MGPP", sdf=mgpp_sdf),
        "SAM": LigandEntity(name="SAM", ccd="SAM"),
        "SAH": LigandEntity(name="SAH", ccd="SAH"),
        "MG": LigandEntity(name="MG", ccd="MG"),
    }
    composition = {"R": ["GPP", "SAM", "MG"], "P": ["MGPP", "SAH", "MG"]}
    state_smiles, state_ccd, static = _split_entities(entities, composition)
    assert "R" in state_smiles and "P" in state_smiles
    assert state_smiles["R"]  # non-empty SMILES
    assert state_ccd["R"] == ["SAM"]
    assert state_ccd["P"] == ["SAH"]
    assert static == ["MG"]


def test_split_entities_accepts_multi_sdf_per_state(tmp_path: Path) -> None:
    a = _make_sdf(tmp_path, "a", "CC")
    b = _make_sdf(tmp_path, "b", "CCC")
    entities = {
        "A": LigandEntity(name="A", sdf=a),
        "B": LigandEntity(name="B", sdf=b),
    }
    composition = {"R": ["A", "B"]}
    state_smiles, _, _ = _split_entities(entities, composition)
    # Multi-SDF state: state_smiles[state] is a list of canonical SMILES.
    assert isinstance(state_smiles["R"], list)
    assert len(state_smiles["R"]) == 2


def test_af3_templates_are_not_silently_ignored(tmp_path: Path) -> None:
    inputs = RunInputs(case="test", protein_fasta=tmp_path / "p.fa",
                       ligand_entities={"MG": LigandEntity(name="MG", ccd="MG")},
                       state_composition={"R": ["MG"]}, seeds=[1],
                       protein_templates=[TemplateSpec(path=tmp_path / "template.cif")])
    with pytest.raises(ValueError, match="does not emit protein_templates"):
        AF3Backend().prepare(inputs, tmp_path / "out")


def test_af3backend_prepare_writes_jobs(tmp_path: Path) -> None:
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">x\nMKVL\n")
    gpp_sdf = _make_sdf(tmp_path, "gpp", "CC(=CCO)C")
    mgpp_sdf = _make_sdf(tmp_path, "mgpp", "CCC(=CCO)C")
    inputs = RunInputs(
        case="testcase",
        protein_fasta=fasta,
        ligand_entities={
            "GPP": LigandEntity(name="GPP", sdf=gpp_sdf),
            "MGPP": LigandEntity(name="MGPP", sdf=mgpp_sdf),
            "SAM": LigandEntity(name="SAM", ccd="SAM"),
            "SAH": LigandEntity(name="SAH", ccd="SAH"),
            "MG": LigandEntity(name="MG", ccd="MG"),
        },
        state_composition={"R": ["GPP", "SAM", "MG"], "P": ["MGPP", "SAH", "MG"]},
        seeds=[1, 2],
    )
    out = tmp_path / "af3_input"
    paths = AF3Backend().prepare(inputs, out)
    assert len(paths) == 4  # 2 states * 2 seeds
    sample = json.loads(paths[0].read_text())
    assert sample["dialect"] == "alphafold3"
    assert sample["version"] == 1
    seq_kinds = {next(iter(s)) for s in sample["sequences"]}
    assert seq_kinds == {"protein", "ligand"}
    # SAM/SAH should appear in the right state
    ccd_codes = {
        tuple(s["ligand"]["ccdCodes"])
        for s in sample["sequences"]
        if "ligand" in s and "ccdCodes" in s["ligand"]
    }
    if "_R_" in paths[0].name:
        assert ("SAM",) in ccd_codes
        assert ("MG",) in ccd_codes
    else:
        assert ("SAH",) in ccd_codes
        assert ("MG",) in ccd_codes
