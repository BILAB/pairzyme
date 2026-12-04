"""Executed stub tests check orchestration only, never AF3 inference."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from enzyrxpair.af3.config import AF3RunConfig
from enzyrxpair.af3.json_builder import build_af3_job, write_jobs
from enzyrxpair.af3.local_runner import run_af3_jobs, write_launcher


@pytest.fixture
def af3_stub(tmp_path):
    root = tmp_path / "af3 with spaces"
    root.mkdir()
    (root / "run_alphafold.py").write_text(
        "import json, pathlib, sys\n"
        "args=dict(a[2:].split('=',1) for a in sys.argv[1:])\n"
        "job=json.loads(pathlib.Path(args['json_path']).read_text())\n"
        "out=pathlib.Path(args['output_dir']); out.mkdir(exist_ok=True, parents=True)\n"
        "if job.get('fail'): sys.exit(7)\n"
        "if not job.get('empty'): (out/'stub_model.cif').write_text('stub only')\n"
    )
    inp = tmp_path / "input with spaces"
    inp.mkdir()
    (inp / "job.json").write_text('{}')
    cfg = AF3RunConfig(af3_dir=str(root), db_dir=str(root), hmmer_bindir=str(root), python=sys.executable)
    return cfg, inp


def test_launcher_expands_paths_and_returns_failures(af3_stub, tmp_path):
    cfg, inp = af3_stub
    launcher = write_launcher(tmp_path / "run.sh", cfg)
    out = tmp_path / "output with spaces"
    proc = subprocess.run(["bash", str(launcher), str(inp), str(out)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert (out / "job" / "stub_model.cif").is_file()
    again = subprocess.run(["bash", str(launcher), str(inp), str(out)], capture_output=True, text=True)
    assert again.returncode == 1
    (inp / "job.json").write_text('{"fail": true}')
    failed = subprocess.run(["bash", str(launcher), str(inp), str(tmp_path / "failed")], capture_output=True, text=True)
    assert failed.returncode == 1
    assert "failed" in failed.stderr


def test_runner_resumes_only_matching_successful_inputs(af3_stub, tmp_path):
    cfg, inp = af3_stub
    out = tmp_path / "runs"
    assert run_af3_jobs(inp, out, cfg)[0].returncode == 0
    assert "verified run record" in run_af3_jobs(inp, out, cfg)[0].stdout_tail
    (out / "job" / "stub_model.cif").write_text("modified")
    assert run_af3_jobs(inp, out, cfg)[0].returncode == 1
    (inp / "job.json").write_text('{"fail": true}')
    assert run_af3_jobs(inp, out, cfg)[0].returncode == 1
    failed = run_af3_jobs(inp, tmp_path / "failure", cfg)[0]
    assert failed.returncode == 7
    assert json.loads((failed.output_dir / "run.json").read_text())["returncode"] == 7


def test_runner_rejects_empty_and_missing_model(af3_stub, tmp_path):
    cfg, inp = af3_stub
    (inp / "job.json").write_text('{"empty": true}')
    assert run_af3_jobs(inp, tmp_path / "runs", cfg)[0].returncode == 1
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no input JSON"):
        run_af3_jobs(empty, tmp_path / "runs2", cfg)


def test_preflight_failure_and_timeout_are_not_success(af3_stub, tmp_path):
    cfg, inp = af3_stub
    cfg.preflight = "false"
    assert run_af3_jobs(inp, tmp_path / "failed-preflight", cfg)[0].returncode != 0
    cfg.preflight = "sleep 1"
    result = run_af3_jobs(inp, tmp_path / "timeout", cfg, timeout=.05)[0]
    assert result.returncode == 124
    assert json.loads((result.output_dir / "run.json").read_text())["error"] == "AF3 timed out"


@pytest.mark.parametrize("kwargs", [{"seed": -1}, {"seed": True}, {"protein_sequence": "AA-A"},
                                   {"ligand_smiles": "INVALID"}, {"case": "../escape"}])
def test_builder_rejects_invalid_job(kwargs):
    params = dict(case="case", state_name="R", seed=1, protein_sequence="AAA", ligand_smiles="CO")
    params.update(kwargs)
    with pytest.raises(ValueError):
        build_af3_job(**params)


def test_no_silent_seed_replacement(tmp_path):
    fasta = tmp_path / "protein.fa"
    fasta.write_text(">p\nAAAA\n")
    with pytest.raises(ValueError, match="at least one AF3 seed"):
        write_jobs(case="case", protein_fasta=fasta, state_smiles={"R": "CC"}, seeds=[], out_dir=tmp_path / "jobs")
