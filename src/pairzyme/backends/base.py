"""Backend protocol shared by AF3Backend / BoltzBackend.

The plan/boltz_backend_v4.md design guarantees that the receptors/ output
schema is identical across backends, so post-prediction stages
(curate / dock / score / export) are completely backend-blind.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from ..common.run_inputs import RunInputs


@runtime_checkable
class Backend(Protocol):
    name: str

    def prepare(self, inputs: RunInputs, out_dir: Path) -> list[Path]:
        """Generate per-(state, seed) job inputs.

        Returns a list of input file paths actually written. The backend is
        responsible for interpreting templates / restraints relevant to it,
        and for emitting an info-level log when ignoring fields it cannot use
        (e.g., AF3 ignoring TemplateSpec.boltz_extra; AF3 / Boltz vanilla
        ignoring ``restraints``).
        """
        ...

    def run(self, out_dir: Path, cfg: dict) -> None:
        """Execute the backend on prepared jobs under ``out_dir``.

        ``cfg`` is the YAML ``<backend>:`` section (e.g. ``{"af3_dir": ...,
        "db_dir": ...}`` for AF3 or ``{"msa_mode": ..., "cache": ...}`` for
        Boltz).
        """
        ...

    def collect(self, out_dir: Path, into_dir: Path, cfg: dict) -> list[Path]:
        """Produce receptor sub-dirs (pocket.json + receptor.pdb + meta.json)
        under ``into_dir``. Returns the list of created sub-dir paths.

        The output schema is shared across backends (see plan §4.4) so the
        downstream pipeline is backend-agnostic.
        """
        ...
