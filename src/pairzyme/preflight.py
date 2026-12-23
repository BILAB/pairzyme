"""Read-only dependency checks; never invoke inference or docking."""
from __future__ import annotations

import importlib
import os
import shlex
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
        from .af3.local_runner import environment_shell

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
                python = shlex.quote(cfg.python)
                probe = ('printf "\nAF3_CWD=%s\n" "$(pwd -P)"\n'
                         f'executable=$(type -P -- {python}) && test -x "$executable" '
                         '&& printf "AF3_PYTHON=%s\n" "$executable"')
                result = subprocess.run(["bash", "-c", environment_shell(cfg.preflight, probe)],
                                        capture_output=True, text=True, timeout=15, check=False)
                lines = result.stdout.splitlines()
                cwd = next((Path(line.removeprefix("AF3_CWD=")) for line in reversed(lines)
                            if line.startswith("AF3_CWD=")), None)
                for name, path in required.items():
                    if cwd is None:
                        ok = False
                    else:
                        path = cwd / path
                        if name in {"models", "databases"}:
                            ok = path.is_dir() and any(path.iterdir())
                        else:
                            ok = path.is_file() and os.access(path, os.R_OK if name == "runner" else os.X_OK)
                    checks.append({"name": name, "path": str(path), "ok": ok})
                python_path = lines[-1].removeprefix("AF3_PYTHON=") if lines and lines[-1].startswith("AF3_PYTHON=") else None
                ok = result.returncode == 0 and cwd is not None and bool(python_path)
                record = {"name": "af3_python", "path": str(cwd / python_path) if ok else None, "ok": ok}
                if not ok:
                    record["error"] = ("Check python and the preflight commands in --run-config. "
                                       + result.stderr.strip())
                checks.append(record)
            except (ValueError, OSError, TypeError, subprocess.TimeoutExpired) as exc:
                checks.append({"name": "af3_config", "ok": False, "error": str(exc)})
    return {"mode": mode, "ok": all(c["ok"] for c in checks), "checks": checks,
            "scope": "dependency/path checks only; AF3 GPU, weights, database completeness and docking quality are untested"}
