"""Preflight is diagnostic only; failed tools must remain visible."""
from __future__ import annotations

import json
import subprocess

import pytest
from click.testing import CliRunner

from enzyrxpair.cli import cli
from enzyrxpair.preflight import preflight


def test_existing_route_does_not_require_docking_or_mapper():
    result = preflight("existing")
    assert result["ok"]
    assert {c["name"] for c in result["checks"]} == {"rdkit", "numpy", "gemmi"}


def test_missing_af3_paths_fail_cli(tmp_path):
    config = tmp_path / "af3.yaml"
    config.write_text(f"af3_dir: {tmp_path}/absent\ndb_dir: {tmp_path}/absent\nhmmer_bindir: {tmp_path}/absent\n")
    result = CliRunner().invoke(cli, ["preflight", "--mode", "af3", "--run-config", str(config)])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["ok"] is False
    assert next(c for c in payload["checks"] if c["name"] == "runner")["ok"] is False


def test_boltz_nonzero_subprocess_fails(monkeypatch, tmp_path):
    from enzyrxpair.backends.boltz import BoltzBackend

    (tmp_path / "input_seed1.yaml").write_text("version: 1\n")
    def fail(cmd, **kwargs):
        assert kwargs["check"] is True
        raise subprocess.CalledProcessError(9, cmd)
    monkeypatch.setattr("enzyrxpair.backends.boltz.subprocess.run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        BoltzBackend().run(tmp_path, {"output_dir": str(tmp_path / "out")})


def test_boltz_seed_reaches_upstream_cli(monkeypatch, tmp_path):
    from enzyrxpair.backends.boltz import BoltzBackend

    (tmp_path / "case_R_seed123.yaml").write_text("version: 1\n")
    calls = []
    monkeypatch.setattr("enzyrxpair.backends.boltz.subprocess.run", lambda cmd, **kw: calls.append(cmd))
    BoltzBackend().run(tmp_path, {"output_dir": str(tmp_path / "out")})
    assert len(calls) == 1
    assert calls[0][calls[0].index("--seed") + 1] == "123"
    with pytest.raises(ValueError, match="remove --seed"):
        BoltzBackend().run(tmp_path, {"extra_args": ["--seed=99"]})


def test_boltz_empty_jobs_are_not_success(tmp_path):
    from enzyrxpair.backends.boltz import BoltzBackend

    with pytest.raises(ValueError, match="no Boltz YAML jobs"):
        BoltzBackend().run(tmp_path, {"output_dir": str(tmp_path / "out")})
