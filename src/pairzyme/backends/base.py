"""Backend protocol and shared structure collection."""

from __future__ import annotations

import logging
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
        """Collect model files and return the output directories that succeeded."""
        ...


def collect_models(source: Path, into: Path, cfg: dict, score) -> list[Path]:
    """Curate each input with its backend's score and keep one result per file."""
    from ..receptor.curator import curate_receptor

    files = [source] if source.is_file() else sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdb", ".ent", ".cif", ".mmcif", ".bcif"}
    )
    anchor = source.parent if source.is_file() else source
    rows = cfg.get("rows")
    used = cfg.get("used_targets", set())
    ligand = cfg.get("ligand_resname")
    into.mkdir(parents=True, exist_ok=True)
    created = []
    for model in files:
        stem = "_".join(model.relative_to(anchor).with_suffix("").parts)
        name = stem
        index = 2
        while name in used:
            name = f"{stem}_{index}"
            index += 1
        used.add(name)
        target = into / name
        value, provenance = score(model)
        row = {"input": str(model)}
        try:
            result = curate_receptor(
                model, target, source_mode="af3",
                ligand_resnames=[ligand] if ligand else None,
                ranking_score=value, ranking_score_source=provenance,
                ranking_score_direction="higher_better" if value is not None else None,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            row["error"] = str(exc)
            logging.getLogger(__name__).warning("curate skipped %s: %s", model.name, exc)
        else:
            created.append(target)
            row.update(receptor=str(result.receptor_pdb), pocket_center=result.pocket_center,
                       ligand_resname=result.ligand_resname, static_entities_kept=result.static_entities_kept)
        if rows is not None:
            rows.append(row)
    return created
