"""User-supplied configuration for invoking AlphaFold-3.

AF3 install layout, database paths, hmmer binary location, and any
preflight commands (`module load`, `conda activate`, venv source) all
vary per environment. This module loads a small YAML config the user
maintains in their own workspace (never committed to the repo) and
turns it into a reusable command-builder.

Example `af3_config.yaml`:

```yaml
af3:
  python: python3.11
  af3_dir: /<path>/alphafold3/v3.0.1     # contains run_alphafold.py
  model_dir: /<path>/alphafold3/models  # optional, defaults to af3_dir/models
  db_dir: /<path>/public_database
  hmmer_bindir: /<path>/hmmer/3.4/bin
  preflight: |
    module load cuda/<ver> python<ver> gcc/<ver>
    source /<path>/alphafold3/v3.0.1/.venv/bin/activate
  extra_args: []                          # any extra flags appended to the AF3 invocation
```

Required: `af3_dir`, `db_dir`, `hmmer_bindir`. Optional: `python` (default
"python"), `model_dir` (default af3_dir/models), `preflight` (default ""),
`extra_args` (default []).
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AF3RunConfig:
    af3_dir: str = ""          # required
    db_dir: str = ""           # required
    hmmer_bindir: str = ""     # required
    python: str = "python"
    preflight: str = ""
    extra_args: list[str] = field(default_factory=list)
    model_dir: str = ""

    @property
    def resolved_model_dir(self) -> str:
        return self.model_dir or str(Path(self.af3_dir) / "models")

    @classmethod
    def from_yaml(cls, path: Path | str) -> "AF3RunConfig":
        import yaml

        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "AF3RunConfig":
        """Construct from a dict that may be wrapped under an ``af3:`` key
        or be the inner section directly.
        """
        af3 = data.get("af3", data)  # accept either {af3: {...}} or inner
        return cls(
            af3_dir=str(af3.get("af3_dir", "")),
            db_dir=str(af3.get("db_dir", "")),
            hmmer_bindir=str(af3.get("hmmer_bindir", "")),
            python=str(af3.get("python", "python")),
            preflight=str(af3.get("preflight", "")),
            extra_args=list(af3.get("extra_args", []) or []),
            model_dir=str(af3.get("model_dir", "")),
        )

    def validate(self) -> None:
        for field_name in ("af3_dir", "db_dir", "hmmer_bindir"):
            if not getattr(self, field_name):
                raise ValueError(
                    f"af3 config missing required field: {field_name}"
                )

    def build_command(
        self,
        json_path: str,
        output_dir: str,
        *,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        """Return the AF3 command (list[str], no shell wrapping)."""
        self.validate()
        parts: list[str] = [
            self.python,
            f"{self.af3_dir}/run_alphafold.py",
            f"--jackhmmer_binary_path={self.hmmer_bindir}/jackhmmer",
            f"--nhmmer_binary_path={self.hmmer_bindir}/nhmmer",
            f"--hmmalign_binary_path={self.hmmer_bindir}/hmmalign",
            f"--hmmsearch_binary_path={self.hmmer_bindir}/hmmsearch",
            f"--hmmbuild_binary_path={self.hmmer_bindir}/hmmbuild",
            f"--db_dir={self.db_dir}",
            f"--model_dir={self.resolved_model_dir}",
            f"--json_path={json_path}",
            f"--output_dir={output_dir}",
        ]
        parts.extend(self.extra_args)
        if extra_args:
            parts.extend(extra_args)
        return parts

    def render_command_line(
        self, json_path: str, output_dir: str, *, line_continuation: bool = True
    ) -> str:
        """Render the AF3 command as a single shell-safe string for inlining
        into a bash script. Optionally split with `\\` line continuation.
        """
        parts = [shlex.quote(p) for p in self.build_command(json_path, output_dir)]
        if line_continuation:
            return " \\\n    ".join(parts)
        return " ".join(parts)
