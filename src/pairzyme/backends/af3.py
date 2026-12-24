"""Prepare, run and collect AF3 predictions."""

from __future__ import annotations

import csv
import json
import logging
import re
from math import isfinite
from pathlib import Path

from ..common.run_inputs import LigandEntity, RunInputs

log = logging.getLogger(__name__)


class AF3Backend:
    name = "af3"

    def prepare(self, inputs: RunInputs, out_dir: Path) -> list[Path]:
        from ..af3.json_builder import write_jobs

        if inputs.protein_templates:
            raise ValueError(
                "AF3Backend does not emit protein_templates; prepare an official "
                "AF3 JSON with explicit query/template indices, or use Boltz templates"
            )
        if inputs.restraints:
            log.info(
                "AF3Backend: ignoring restraints for states %s "
                "(AF3 has no distance-restraint mechanism)",
                sorted(inputs.restraints),
            )

        state_smiles, state_ccd_codes, static_entities = _split_entities(
            inputs.ligand_entities, inputs.state_composition
        )

        return write_jobs(
            case=inputs.case,
            protein_fasta=inputs.protein_fasta,
            state_smiles=state_smiles,
            out_dir=out_dir,
            seeds=list(inputs.seeds),
            static_entities=static_entities,
            state_ccd_codes=state_ccd_codes,
        )

    def run(self, out_dir: Path, cfg: dict) -> None:
        from ..af3.config import AF3RunConfig
        from ..af3.local_runner import run_af3_jobs

        af3_cfg = AF3RunConfig.from_dict({"af3": cfg})
        results = run_af3_jobs(
            input_dir=out_dir,
            output_dir=cfg.get("output_dir", out_dir.parent / "af3_output"),
            config=af3_cfg,
        )
        failures = [r for r in results if r.returncode != 0]
        if failures:
            raise RuntimeError(f"AF3 failed for {len(failures)}/{len(results)} jobs")

    def collect(self, out_dir: Path, into_dir: Path, cfg: dict) -> list[Path]:
        from .base import collect_models

        return collect_models(out_dir, into_dir, cfg, _find_af3_ranking_score)


def _find_af3_ranking_score(model: Path) -> tuple[float | None, str | None]:
    """Read the model's summary or its seed/sample row in the job CSV."""
    if model.stem == "model" or model.stem.endswith("_model"):
        summary = model.with_name(model.stem.removesuffix("model") + "summary_confidences.json")
        try:
            value = float(json.loads(summary.read_text())["ranking_score"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        else:
            if isfinite(value):
                return value, f"alphafold3/{summary.name}"

    sample_dir = model.parent
    match = re.fullmatch(r"seed[-_](\d+)_sample[-_](\d+)", sample_dir.name)
    parents = [sample_dir, sample_dir.parent]
    if match is None:
        match = re.fullmatch(r"seed[-_](\d+)/sample[-_](\d+)", "/".join(sample_dir.parts[-2:]))
        parents.append(sample_dir.parent.parent)
    if match is None:
        return None, None
    seed, sample = map(int, match.groups())
    for parent in parents:
        score_file = parent / "ranking_scores.csv"
        if not score_file.is_file():
            continue
        try:
            with score_file.open() as f:
                for row in csv.DictReader(f):
                    try:
                        if int(row["seed"]) == seed and int(row["sample"]) == sample:
                            value = float(row["ranking_score"])
                            if isfinite(value):
                                return value, "alphafold3/ranking_scores.csv"
                    except (KeyError, ValueError, TypeError):
                        continue
        except OSError:
            pass
        break
    return None, None


def _split_entities(
    ligand_entities: dict[str, LigandEntity],
    state_composition: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str]]:
    """Split ligand entities into (state_smiles, state_ccd_codes, static_entities)
    suitable for ``af3.json_builder.write_jobs``.

    state_smiles: RDKit canonical SMILES of each SDF entity.
    state_ccd_codes: per-state CCD entities not shared across all states.
    static_entities: CCD entities present in every state's composition.
    """
    states = list(state_composition)
    if not states:
        raise ValueError("state_composition is empty")
    from collections import Counter

    per_state_ccd = {
        state: Counter(ligand_entities[n].ccd for n in names if ligand_entities[n].ccd is not None)
        for state, names in state_composition.items()
    }
    shared = per_state_ccd[states[0]].copy()
    for state in states[1:]:
        shared &= per_state_ccd[state]
    static_entities = sorted(shared.elements())

    state_smiles: dict[str, list[str]] = {}
    state_ccd_codes: dict[str, list[str]] = {}
    for state, names in state_composition.items():
        sdf_names = [n for n in names if ligand_entities[n].sdf is not None]
        if not sdf_names:
            raise ValueError(
                f"AF3Backend: state {state!r} has 0 SDF entities; need at "
                f"least 1 (CCD-only state would be empty for substrate)"
            )
        state_smiles[state] = [
            _sdf_to_smiles(ligand_entities[n].sdf)  # type: ignore[arg-type]
            for n in sdf_names
        ]
        state_ccd_codes[state] = sorted((per_state_ccd[state] - shared).elements())
    return state_smiles, state_ccd_codes, static_entities


def _sdf_to_smiles(sdf_path: Path) -> str:
    """Return the RDKit canonical SMILES of the first molecule in ``sdf_path``."""
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    if not len(suppl):
        raise ValueError(f"SDF {sdf_path} has no molecules")
    mol = suppl[0]
    if mol is None:
        raise ValueError(f"SDF {sdf_path}: RDKit failed to parse first molecule")
    return Chem.MolToSmiles(mol)
