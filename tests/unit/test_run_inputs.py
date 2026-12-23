"""Unit tests for common.run_inputs (RunInputs / LigandEntity / TemplateSpec)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pairzyme.common.run_inputs import (
    LigandEntity,
    RunInputs,
    TemplateSpec,
)


def test_ligand_entity_sdf_only(tmp_path: Path) -> None:
    sdf = tmp_path / "x.sdf"
    sdf.touch()
    e = LigandEntity(name="GPP", sdf=sdf)
    assert e.name == "GPP"
    assert e.sdf == sdf
    assert e.ccd is None


def test_ligand_entity_ccd_only() -> None:
    e = LigandEntity(name="SAM", ccd="SAM")
    assert e.ccd == "SAM"
    assert e.sdf is None


def test_ligand_entity_rejects_both_sdf_and_ccd(tmp_path: Path) -> None:
    sdf = tmp_path / "x.sdf"
    sdf.touch()
    with pytest.raises(ValueError, match="exactly one"):
        LigandEntity(name="GPP", sdf=sdf, ccd="GPP")


def test_ligand_entity_rejects_neither() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        LigandEntity(name="X")


def test_ligand_entity_sdf_must_be_path() -> None:
    with pytest.raises(TypeError, match="must be Path"):
        LigandEntity(name="X", sdf="not_a_path")  # type: ignore[arg-type]


def test_template_spec_minimal(tmp_path: Path) -> None:
    p = tmp_path / "7fbo.cif"
    p.touch()
    t = TemplateSpec(path=p)
    assert t.path == p
    assert t.boltz_extra is None


def test_template_spec_with_boltz_extra(tmp_path: Path) -> None:
    p = tmp_path / "7fbo.cif"
    p.touch()
    t = TemplateSpec(path=p, boltz_extra={"force": True, "threshold": 6.0})
    assert t.boltz_extra == {"force": True, "threshold": 6.0}


def test_run_inputs_minimal(tmp_path: Path) -> None:
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">x\nMKVL\n")
    sdf = tmp_path / "gpp.sdf"
    sdf.touch()
    ri = RunInputs(
        case="c6_methylation",
        protein_fasta=fasta,
        ligand_entities={
            "GPP": LigandEntity(name="GPP", sdf=sdf),
            "MG": LigandEntity(name="MG", ccd="MG"),
        },
        state_composition={"R": ["GPP", "MG"]},
        seeds=[1, 2],
    )
    assert ri.case == "c6_methylation"
    assert ri.seeds == [1, 2]


def test_run_inputs_rejects_unknown_state_entity(tmp_path: Path) -> None:
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">x\nMKVL\n")
    sdf = tmp_path / "gpp.sdf"
    sdf.touch()
    with pytest.raises(ValueError, match="not declared in ligand_entities"):
        RunInputs(
            case="c6_methylation",
            protein_fasta=fasta,
            ligand_entities={"GPP": LigandEntity(name="GPP", sdf=sdf)},
            state_composition={"R": ["GPP", "UNKNOWN"]},
            seeds=[1],
        )


def test_run_inputs_rejects_restraint_for_unknown_state(tmp_path: Path) -> None:
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">x\nMKVL\n")
    sdf = tmp_path / "gpp.sdf"
    sdf.touch()
    rjson = tmp_path / "r.json"
    rjson.write_text("{}")
    with pytest.raises(ValueError, match="references state not in state_composition"):
        RunInputs(
            case="c6_methylation",
            protein_fasta=fasta,
            ligand_entities={"GPP": LigandEntity(name="GPP", sdf=sdf)},
            state_composition={"R": ["GPP"]},
            seeds=[1],
            restraints={"P": rjson},
        )


def test_run_inputs_rejects_empty_case(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        RunInputs(
            case="",
            protein_fasta=tmp_path / "p.fasta",
            ligand_entities={"x": LigandEntity(name="x", ccd="X")},
            state_composition={"R": ["x"]},
            seeds=[1],
        )
