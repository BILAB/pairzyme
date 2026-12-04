"""AF3 backend: thin adapter over existing ``af3.json_builder`` /
``af3.local_runner`` / ``receptor.curator`` modules.

``enzyrxpair predict --backend af3 --steps prepare`` flows through this
adapter's ``Backend.prepare()`` seam, which delegates to
``af3.json_builder.write_jobs``.

Conversion from ``RunInputs`` to ``af3.json_builder.write_jobs`` arguments:

  - For each state, pick the single SDF entity (= the substrate) and emit its
    canonical RDKit SMILES into ``state_smiles``.
  - Per-state CCD entities (= state-dependent cofactors like SAM/SAH) go into
    ``state_ccd_codes``.
  - Entities present in every state's composition are emitted as
    ``static_entities``.

Each SDF is emitted as a separate SMILES ligand, including states with
multiple substrates. The supported runner interface is AF3 v3.0.1.
"""

from __future__ import annotations

import logging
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
        # ``out_dir`` is the JSON input directory in this seam; the actual AF3
        # output is written next to it. predict() (M2) chooses the output path
        # and passes it via the config layer.
        results = run_af3_jobs(
            input_dir=out_dir,
            output_dir=cfg.get("output_dir", out_dir.parent / "af3_output"),
            config=af3_cfg,
        )
        failures = [r for r in results if r.returncode != 0]
        if failures:
            raise RuntimeError(f"AF3 failed for {len(failures)}/{len(results)} jobs")

    def collect(self, out_dir: Path, into_dir: Path, cfg: dict) -> list[Path]:
        from ..receptor.curator import curate_receptor

        into_dir.mkdir(parents=True, exist_ok=True)
        created: list[Path] = []
        for cif in sorted(out_dir.rglob("*.cif")):
            target = into_dir / "_".join(cif.relative_to(out_dir).with_suffix("").parts)
            rs = _find_af3_ranking_score(cif)
            try:
                curate_receptor(
                    cif,
                    target,
                    source_mode="af3",
                    ranking_score=rs,
                    ranking_score_source=(
                        "alphafold3/ranking_scores.csv" if rs is not None else None
                    ),
                    ranking_score_direction=("higher_better" if rs is not None else None),
                )
                created.append(target)
            except ValueError as e:
                log.warning("curate skipped %s: %s", cif, e)
        return created


def _find_af3_ranking_score(cif: Path) -> float | None:
    """Look up AF3 ``ranking_scores.csv`` for the (seed, sample) of ``cif``.

    AF3 emits one ``ranking_scores.csv`` per job (next to or above the
    per-sample subdirs), with columns ``seed,sample,ranking_score``. The
    sample is parsed from the cif path (``seed-N_sample-K`` or
    ``seed_N/sample_K``). Returns ``None`` if either the csv or the
    matching row is absent.
    """
    import csv
    import re

    m = re.search(r"seed[-_](\d+)[/_]sample[-_](\d+)", str(cif))
    if not m:
        return None
    seed = int(m.group(1))
    sample = int(m.group(2))
    for parent in (cif.parent, *cif.parents):
        csv_path = parent / "ranking_scores.csv"
        if not csv_path.exists():
            continue
        try:
            with csv_path.open() as f:
                for row in csv.DictReader(f):
                    try:
                        if int(row["seed"]) == seed and int(row["sample"]) == sample:
                            return float(row["ranking_score"])
                    except (KeyError, ValueError):
                        continue
        except OSError:
            return None
        return None
    return None


def _split_entities(
    ligand_entities: dict[str, LigandEntity],
    state_composition: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str]]:
    """Split ligand entities into (state_smiles, state_ccd_codes, static_entities)
    suitable for ``af3.json_builder.write_jobs``.

    state_smiles: one SDF entity per state -> RDKit canonical SMILES.
    state_ccd_codes: per-state CCD entities not shared across all states.
    static_entities: CCD entities present in every state's composition.
    """
    states = list(state_composition)
    if not states:
        raise ValueError("state_composition is empty")
    # Compute which CCD entities appear in every state's composition.
    per_state_ccd: dict[str, set[str]] = {}
    for state, names in state_composition.items():
        per_state_ccd[state] = {
            n for n in names if ligand_entities[n].ccd is not None
        }
    shared_ccd_names = set.intersection(*per_state_ccd.values()) if per_state_ccd else set()
    static_entities = sorted(
        ligand_entities[n].ccd for n in shared_ccd_names  # type: ignore[arg-type]
    )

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
        ccd_names = per_state_ccd[state] - shared_ccd_names
        state_ccd_codes[state] = sorted(
            ligand_entities[n].ccd for n in ccd_names  # type: ignore[arg-type]
        )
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
