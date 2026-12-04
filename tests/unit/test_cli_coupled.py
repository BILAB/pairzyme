"""Unit tests for ``enzyrxpair build`` wire-up (coupled-only after PHASE 11 cleanup).

The end-to-end docking path is covered in tests/unit/test_coupled_dock.py
via a mocked gnina; here we exercise the CLI surface only — yaml schema
errors, NotImplementedError for v3.1 deliverables, and a smoke
invocation that lands in ``_run_build_coupled`` with run_coupled itself
monkeypatched to a no-op.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml as pyyaml
from click.testing import CliRunner

from enzyrxpair.cli import cli


def _write_yaml(tmp_path: Path, body: dict) -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(pyyaml.safe_dump(body))
    return cfg


def _base_predict_body(tmp_path: Path) -> dict:
    (tmp_path / "p.fasta").write_text(">x\nMK\n")
    (tmp_path / "s1.sdf").write_text("dummy")
    return {
        "backend": "af3",
        "case": "testcase",
        "protein_fasta": "p.fasta",
        "ligand_entities": {"S1": {"sdf": "s1.sdf"}},
        "state_composition": {"R": ["S1"], "P": ["S1"]},
        "seeds": [1],
    }


def test_build_help_lists_reactive_dock() -> None:
    """build --help lists the NAC-enforcement reactive-dock options."""
    runner = CliRunner()
    res = runner.invoke(cli, ["build", "--help"])
    assert res.exit_code == 0
    assert "--reactive-dock" in res.output


def test_build_rejects_yaml_without_coupled_block(tmp_path: Path) -> None:
    """build on a vanilla predict yaml yields UsageError."""
    cfg = _write_yaml(tmp_path, _base_predict_body(tmp_path))
    runner = CliRunner()
    res = runner.invoke(
        cli, ["build", "--config", str(cfg), "--out", str(tmp_path / "out")]
    )
    assert res.exit_code != 0
    assert "requires a yaml with coupled-mode keys" in res.output


def test_build_coupled_accepts_state_specific_receptor(tmp_path: Path) -> None:
    """`receptors:` (state-specific) wired up 2026-05-12 for bezA SAM/SAH chemistry.

    Empty rec files will fail downstream parsing — we just verify the cli
    no longer rejects the state-specific mode at entry (= passes the
    initial `receptor / receptors_pool / receptors:` mutex check). Downstream
    parse error is acceptable.
    """
    body = _base_predict_body(tmp_path) | {
        "receptors": {"R": "rec_R.pdb", "P": "rec_P.pdb"},
        "pocket_center": [0, 0, 0],
        "pocket_size": [20, 20, 20],
        "states": {"R": "lig_R.sdf", "P": "lig_P.sdf"},
        "maps": [{"sides": ["R", "P"], "path": "m.json"}],
        "coupled": {"seed_state": "R"},
    }
    (tmp_path / "rec_R.pdb").write_text("")
    (tmp_path / "rec_P.pdb").write_text("")
    cfg = _write_yaml(tmp_path, body)
    runner = CliRunner()
    res = runner.invoke(
        cli, ["build", "--config", str(cfg), "--out", str(tmp_path / "out")]
    )
    # Downstream parse error fine; just NOT the entry "needs receptor/_pool" error.
    assert "needs `receptor:`" not in res.output


def test_build_coupled_rejects_uff_relax_clash_in_m1(tmp_path: Path) -> None:
    """coupled.uff_relax_clash=true is a v3.1 deliverable; M1 raises."""
    body = _base_predict_body(tmp_path) | {
        "receptor": "rec.pdb",
        "pocket_center": [0, 0, 0],
        "pocket_size": [20, 20, 20],
        "states": {"R": "lig_R.sdf", "P": "lig_P.sdf"},
        "maps": [{"sides": ["R", "P"], "path": "m.json"}],
        "coupled": {"seed_state": "R", "uff_relax_clash": True},
    }
    (tmp_path / "rec.pdb").write_text("")
    cfg = _write_yaml(tmp_path, body)
    runner = CliRunner()
    res = runner.invoke(
        cli, ["build", "--config", str(cfg), "--out", str(tmp_path / "out")]
    )
    assert res.exit_code != 0
    assert "v3.1 deliverable" in res.output


def test_build_coupled_invokes_run_coupled(tmp_path: Path, monkeypatch) -> None:
    """A complete coupled yaml lands in run_coupled (monkeypatched to a no-op)."""
    body = _base_predict_body(tmp_path) | {
        "receptor": "rec.pdb",
        "pocket_center": [0, 0, 0],
        "pocket_size": [20, 20, 20],
        "states": {"R": "lig_R.sdf", "P": "lig_P.sdf"},
        "maps": [{"sides": ["R", "P"], "path": "m.json"}],
        "coupled": {"seed_state": "R"},
    }
    (tmp_path / "rec.pdb").write_text("")
    (tmp_path / "lig_R.sdf").write_text("")
    (tmp_path / "lig_P.sdf").write_text("")
    (tmp_path / "m.json").write_text(
        json.dumps(
            {
                "sides": ["R", "P"],
                "mapped_smiles": {"R": "[CH3:1][CH2:2]O", "P": "[CH3:1][CH:2]=O"},
            }
        )
    )
    cfg = _write_yaml(tmp_path, body)

    called: dict[str, object] = {}

    from enzyrxpair.docking.coupled import CoupledCandidate, CoupledResult
    from enzyrxpair import cli as cli_mod

    out_dir = tmp_path / "out"

    def fake_run_coupled(spec, **kw):
        called["spec_case"] = spec.case
        called["spec_states"] = spec.states
        called["spec_seed"] = spec.seed_state
        called["spec_out"] = spec.out_dir
        summary = spec.out_dir / "summary.json"
        spec.out_dir.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps({"case": spec.case}))
        cand = CoupledCandidate(
            seed_state=spec.seed_state,
            affinity_by_state={s: -6.0 for s in spec.states},
            mcs_rmsd_pocket={s: 0.0 for s in spec.states},
            mcs_rmsd_intrinsic={s: 0.0 for s in spec.states},
            clash_count={s: 0 for s in spec.states},
            status="consensus",
            complex_pdb_by_state={s: summary for s in spec.states},
        )
        return CoupledResult(
            case=spec.case,
            states=spec.states,
            candidates=[cand],
            final_candidate=cand,
            summary_json=summary,
        )

    # Patch the run_coupled symbol that _run_build_coupled imports lazily.
    import enzyrxpair.docking.coupled as coupled_mod

    monkeypatch.setattr(coupled_mod, "run_coupled", fake_run_coupled)
    monkeypatch.setattr(cli_mod, "_run_build_coupled", cli_mod._run_build_coupled)

    runner = CliRunner()
    res = runner.invoke(
        cli, ["build", "--config", str(cfg), "--out", str(out_dir)]
    )
    assert res.exit_code == 0, res.output
    assert called["spec_case"] == "testcase"
    assert set(called["spec_states"]) == {"R", "P"}
    assert called["spec_seed"] == "R"
    assert called["spec_out"] == out_dir
