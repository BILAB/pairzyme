"""Read-only dependency checks; never invoke inference or docking."""
from __future__ import annotations

import importlib
import os
import shutil
import subprocess
from pathlib import Path


def preflight(mode: str, run_config: Path | None = None) -> dict:
    checks = []
    modules = ["rdkit", "numpy", "gemmi"]
    if mode == "docking":
        modules.append("meeko")
    for name in modules:
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as exc:
            checks.append({"name": name, "ok": False, "error": str(exc)})
        else:
            checks.append({"name": name, "ok": True,
                           "version": getattr(module, "__version__", "unknown")})
    if mode == "docking":
        for name, flag in (("gnina", "--version"), ("obabel", "-V")):
            executable = shutil.which(name)
            record = {"name": name, "path": executable, "ok": False}
            if executable:
                try:
                    proc = subprocess.run([executable, flag], capture_output=True,
                                          text=True, timeout=15, check=False)
                    record.update(ok=proc.returncode == 0,
                                  version=(proc.stdout + proc.stderr).strip(),
                                  returncode=proc.returncode)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    record["error"] = str(exc)
            checks.append(record)
    if mode == "af3":
        from .af3.config import AF3RunConfig

        if run_config is None:
            checks.append({"name": "af3_config", "ok": False,
                           "error": "--run-config is required"})
        else:
            try:
                cfg = AF3RunConfig.from_yaml(run_config)
                cfg.validate()
                required = {
                    "runner": Path(cfg.af3_dir) / "run_alphafold.py",
                    "models": Path(cfg.resolved_model_dir),
                    "databases": Path(cfg.db_dir),
                    **{b: Path(cfg.hmmer_bindir) / b for b in
                       ("jackhmmer", "nhmmer", "hmmalign", "hmmsearch", "hmmbuild")},
                }
                for name, path in required.items():
                    if name in {"models", "databases"}:
                        ok = path.is_dir() and any(path.iterdir())
                    else:
                        ok = path.is_file() and os.access(path, os.R_OK if name == "runner" else os.X_OK)
                    checks.append({"name": name, "path": str(path), "ok": ok})
                checks.append({"name": "af3_python", "path": shutil.which(cfg.python),
                               "ok": shutil.which(cfg.python) is not None})
            except (ValueError, OSError, TypeError) as exc:
                checks.append({"name": "af3_config", "ok": False, "error": str(exc)})
    return {"mode": mode, "ok": all(c["ok"] for c in checks), "checks": checks,
            "scope": "dependency/path checks only; AF3 GPU, weights, database completeness and docking quality are untested"}
