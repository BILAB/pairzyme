"""Unit tests for af3/{json_builder, extractor}."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pairzyme.af3.json_builder import (
    build_af3_job,
    read_fasta_first_sequence,
    write_jobs,
)
from pairzyme.receptor.curator import curate_receptor


def curate_af3_receptor(*args, **kwargs):
    """Local shim — the previous af3.extractor wrapper was removed; tests
    still target the same af3-mode entry point via the canonical curator."""
    kwargs.setdefault("source_mode", "af3")
    return curate_receptor(*args, **kwargs)


SMALL_FASTA = """>test|prot
MKVLW
"""


def test_read_fasta_first_sequence(tmp_path: Path) -> None:
    p = tmp_path / "p.fasta"
    p.write_text(SMALL_FASTA)
    assert read_fasta_first_sequence(p) == "MKVLW"


def test_read_fasta_invalid_chars_raises(tmp_path: Path) -> None:
    p = tmp_path / "p.fasta"
    p.write_text(">x\nMKVL!*\n")
    # Stops and non-amino-acid punctuation are invalid protein input.
    with pytest.raises(ValueError, match="invalid"):
        read_fasta_first_sequence(p)


def test_build_af3_job_includes_protein_ligand_ccd_codes() -> None:
    job = build_af3_job(
        case="c6_methylation",
        state_name="R",
        seed=1,
        protein_sequence="MKVL",
        ligand_smiles="CC=CC",
        static_entities=["MG", "FAD"],
    )
    assert job["name"] == "c6_methylation_R_seed1"
    assert job["dialect"] == "alphafold3"
    assert job["version"] == 1
    assert job["modelSeeds"] == [1]
    assert any(s.get("protein", {}).get("id") == "A" for s in job["sequences"])
    smi_entries = [
        s for s in job["sequences"] if "ligand" in s and "smiles" in s["ligand"]
    ]
    assert any(s["ligand"]["smiles"] == "CC=CC" for s in smi_entries)
    assert all(s["ligand"]["id"] == "B" for s in smi_entries)
    # AF3 v3 has no `ion` sequence type — ions / cofactors are CCD-coded ligands.
    ccd_entries = [
        s for s in job["sequences"] if "ligand" in s and "ccdCodes" in s["ligand"]
    ]
    ccd_codes = {tuple(s["ligand"]["ccdCodes"]) for s in ccd_entries}
    assert ("MG",) in ccd_codes
    assert ("FAD",) in ccd_codes
    # This builder uses single uppercase letters, a valid AF3 ID subset.
    all_ids = [
        s[next(iter(s))]["id"] for s in job["sequences"] if isinstance(s, dict)
    ]
    assert all(len(i) == 1 and i.isupper() for i in all_ids), all_ids


def test_build_af3_job_state_ccd_codes_emit_per_state() -> None:
    """state-specific CCD ligands (e.g. SAM in R, SAH in P) become ligand
    entries with `ccdCodes`, distinct from shared static_entities.
    """
    job_r = build_af3_job(
        case="c6_methylation",
        state_name="R",
        seed=1,
        protein_sequence="MKVL",
        ligand_smiles="CC=CC",
        state_ccd_codes=["SAM"],
        static_entities=["MG"],
    )
    job_p = build_af3_job(
        case="c6_methylation",
        state_name="P",
        seed=1,
        protein_sequence="MKVL",
        ligand_smiles="CC=CCO",
        state_ccd_codes=["SAH"],
        static_entities=["MG"],
    )
    r_ccds = {
        tuple(s["ligand"]["ccdCodes"])
        for s in job_r["sequences"]
        if "ligand" in s and "ccdCodes" in s["ligand"]
    }
    p_ccds = {
        tuple(s["ligand"]["ccdCodes"])
        for s in job_p["sequences"]
        if "ligand" in s and "ccdCodes" in s["ligand"]
    }
    assert ("SAM",) in r_ccds and ("MG",) in r_ccds
    assert ("SAH",) in p_ccds and ("MG",) in p_ccds
    assert ("SAH",) not in r_ccds and ("SAM",) not in p_ccds


def test_write_jobs_creates_per_state_per_seed_files(tmp_path: Path) -> None:
    fasta = tmp_path / "p.fasta"
    fasta.write_text(SMALL_FASTA)
    out_dir = tmp_path / "af3_input"
    paths = write_jobs(
        case="case1",
        protein_fasta=fasta,
        state_smiles={"R": "CC", "P": "CCO"},
        out_dir=out_dir,
        seeds=[1, 2],
    )
    assert len(paths) == 4  # 2 states × 2 seeds
    for p in paths:
        loaded = json.loads(p.read_text())
        assert loaded["version"] == 1
        assert "case1_" in loaded["name"]


PDB_AF3_LIKE = """\
HEADER    AF3 fake output
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A   2       2.000   0.000   0.000  1.00  0.00           C
HETATM    3 MG    MG A 100      10.000  10.000  10.000  1.00  0.00          MG
HETATM    4  C1  GPP A 200      15.000  15.000  15.000  1.00  0.00           C
HETATM    5  C2  GPP A 200      16.000  15.000  15.000  1.00  0.00           C
HETATM    6  O   WAT A 300      50.000  50.000  50.000  1.00  0.00           O
END
"""


def test_curate_af3_receptor_drops_ligand_keeps_metal(tmp_path: Path) -> None:
    p = tmp_path / "af3.pdb"
    p.write_text(PDB_AF3_LIKE)
    out = tmp_path / "curated"
    res = curate_af3_receptor(p, out, ligand_resnames=["GPP"])
    receptor_text = res.receptor_pdb.read_text()
    assert "ALA" in receptor_text
    assert "MG" in receptor_text
    assert "GPP" not in receptor_text
    assert "WAT" not in receptor_text
    assert res.static_entities_kept == ["MG"]
    pocket = json.loads((out / "pocket.json").read_text())
    assert pocket["ligand_resname"] == "GPP"
    assert pocket["n_ligand_atoms_dropped"] == 2
    # GPP centroid is at (15.5, 15, 15)
    assert pocket["pocket_center"][0] == pytest.approx(15.5)


def test_curate_af3_receptor_auto_ligand_detection(tmp_path: Path) -> None:
    p = tmp_path / "af3.pdb"
    p.write_text(PDB_AF3_LIKE)
    out = tmp_path / "curated"
    res = curate_af3_receptor(p, out)
    assert res.ligand_resname == "GPP"


EXAMPLE_AF3_CONFIG = """
af3:
  python: python3.11
  af3_dir: /opt/alphafold3/v3.0.1
  db_dir: /scratch/databases
  hmmer_bindir: /opt/hmmer/bin
  preflight: |
    module load cuda/12.6
    source /opt/alphafold3/v3.0.1/.venv/bin/activate
  extra_args:
    - --some_flag=value
"""


def test_af3_config_from_yaml_roundtrip(tmp_path: Path) -> None:
    from pairzyme.af3.config import AF3RunConfig

    cfg_path = tmp_path / "af3.yaml"
    cfg_path.write_text(EXAMPLE_AF3_CONFIG)
    cfg = AF3RunConfig.from_yaml(cfg_path)
    assert cfg.af3_dir == "/opt/alphafold3/v3.0.1"
    assert cfg.python == "python3.11"
    assert cfg.extra_args == ["--some_flag=value"]


def test_af3_config_validate_rejects_missing_required(tmp_path: Path) -> None:
    from pairzyme.af3.config import AF3RunConfig

    cfg_path = tmp_path / "af3.yaml"
    cfg_path.write_text("af3:\n  python: python3.11\n")
    cfg = AF3RunConfig.from_yaml(cfg_path)
    with pytest.raises(ValueError, match="missing required field"):
        cfg.validate()


def test_af3_config_build_command_assembles_required_flags(tmp_path: Path) -> None:
    from pairzyme.af3.config import AF3RunConfig

    cfg_path = tmp_path / "af3.yaml"
    cfg_path.write_text(EXAMPLE_AF3_CONFIG)
    cfg = AF3RunConfig.from_yaml(cfg_path)
    parts = cfg.build_command(json_path="x.json", output_dir="out/")
    assert parts[0] == "python3.11"
    assert any("run_alphafold.py" in p for p in parts)
    flag_set = " ".join(parts)
    for required in (
        "--jackhmmer_binary_path=/opt/hmmer/bin/jackhmmer",
        "--db_dir=/scratch/databases",
        "--model_dir=/opt/alphafold3/v3.0.1/models",
        "--json_path=x.json",
        "--output_dir=out/",
        "--some_flag=value",
    ):
        assert required in flag_set, f"missing flag: {required}"


def test_af3_config_external_weights_directory(tmp_path: Path) -> None:
    from pairzyme.af3.config import AF3RunConfig

    config = AF3RunConfig.from_dict({"af3_dir": "/opt/af3/code", "model_dir": "/weights/af3",
                                    "db_dir": "/databases", "hmmer_bindir": "/hmmer/bin"})
    command = config.build_command("input.json", "output")
    assert "--model_dir=/weights/af3" in command
    assert not any("code/models" in flag for flag in command)


def test_af3_launcher_is_executable_and_has_preflight(tmp_path: Path) -> None:
    from pairzyme.af3.config import AF3RunConfig
    from pairzyme.af3.local_runner import write_launcher

    cfg_path = tmp_path / "af3.yaml"
    cfg_path.write_text(EXAMPLE_AF3_CONFIG)
    cfg = AF3RunConfig.from_yaml(cfg_path)
    p = tmp_path / "run.sh"
    write_launcher(p, cfg)
    assert p.exists()
    assert (p.stat().st_mode & 0o111) != 0
    text = p.read_text()
    assert "set -euo pipefail" in text
    assert "module load cuda/12.6" in text
    assert "/opt/alphafold3/v3.0.1/run_alphafold.py" in text


def test_af3_launcher_requires_validated_config(tmp_path: Path) -> None:
    from pairzyme.af3.config import AF3RunConfig
    from pairzyme.af3.local_runner import write_launcher

    cfg_path = tmp_path / "af3.yaml"
    cfg_path.write_text("af3:\n  python: python3.11\n")
    cfg = AF3RunConfig.from_yaml(cfg_path)
    with pytest.raises(ValueError, match="missing required field"):
        write_launcher(tmp_path / "run.sh", cfg)
