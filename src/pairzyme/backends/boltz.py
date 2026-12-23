"""Boltz (vanilla, upstream jwohlwend/boltz) backend.

Templates only — no restraint lowering. Reactive-pair distance restraints
are out of scope for the vanilla backend.

YAML schema follows upstream ``docs/prediction.md``:

  sequences:
    - protein: { id: A, sequence: <fasta>, msa: <a3m or 'empty'> }
    - ligand:  { id: B, smiles: <SMILES> }
    - ligand:  { id: C, ccd: SAM }
  templates:
    - cif: 7fbo.cif
      chain_id: [A]
      template_id: [A]
      force: true
      threshold: 6.0
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

from ..common.run_inputs import LigandEntity, RunInputs

log = logging.getLogger(__name__)


class BoltzBackend:
    name = "boltz"

    def prepare(self, inputs: RunInputs, out_dir: Path) -> list[Path]:
        if inputs.restraints:
            log.info(
                "BoltzBackend (vanilla): ignoring restraints for states %s "
                "(reactive-pair distance lowering not supported by vanilla boltz)",
                sorted(inputs.restraints),
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for state, entity_names in inputs.state_composition.items():
            for seed in inputs.seeds:
                yaml_doc = build_boltz_yaml(
                    inputs=inputs,
                    state=state,
                    seed=seed,
                    entity_names=entity_names,
                    include_restraints=False,
                )
                path = out_dir / f"{inputs.case}_{state}_seed{seed}.yaml"
                path.write_text(_dump_yaml(yaml_doc))
                written.append(path)
        return written

    def run(self, out_dir: Path, cfg: dict) -> None:
        out_root = Path(cfg.get("output_dir", out_dir.parent / "boltz_output"))
        out_root.mkdir(parents=True, exist_ok=True)
        cache = cfg.get("cache", "~/.boltz")
        jobs = sorted(out_dir.glob("*.yaml"))
        if not jobs:
            raise ValueError(f"no Boltz YAML jobs in {out_dir}")
        for yaml_path in jobs:
            seed_match = re.search(r"_seed(-?\d+)$", yaml_path.stem)
            if seed_match is None:
                raise ValueError(f"Boltz prepared filename must end with _seedN: {yaml_path.name}")
            cmd = [
                "boltz",
                "predict",
                str(yaml_path),
                "--out_dir",
                str(out_root / yaml_path.stem),
                "--cache",
                str(Path(cache).expanduser()),
                "--seed",
                seed_match.group(1),
            ]
            extra = cfg.get("extra_args") or []
            if any(str(arg).split("=", 1)[0] == "--seed" for arg in extra):
                raise ValueError("Boltz seed comes from prepared jobs; remove --seed from extra_args")
            cmd.extend(str(a) for a in extra)
            log.info("BoltzBackend.run: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)

    def collect(self, out_dir: Path, into_dir: Path, cfg: dict) -> list[Path]:
        from ..receptor.curator import curate_receptor

        into_dir.mkdir(parents=True, exist_ok=True)
        created: list[Path] = []
        for cif in sorted(out_dir.rglob("*.cif")):
            target = into_dir / "_".join(cif.relative_to(out_dir).with_suffix("").parts)
            cs = _find_boltz_confidence_score(cif)
            try:
                curate_receptor(
                    cif,
                    target,
                    source_mode="af3",
                    ranking_score=cs,
                    ranking_score_source=(
                        "boltz/confidence_model_0.json" if cs is not None else None
                    ),
                    ranking_score_direction=("higher_better" if cs is not None else None),
                )
                created.append(target)
            except ValueError as e:
                log.warning("BoltzBackend.collect: skipped %s: %s", cif, e)
        return created


def _find_boltz_confidence_score(cif: Path) -> float | None:
    """Look up Boltz ``confidence_*_model_0.json::confidence_score`` next to ``cif``.

    Boltz emits one ``confidence_<input>_model_<k>.json`` per sample alongside
    the ``*.cif`` it scores. Returns ``None`` if the json is absent or its
    ``confidence_score`` field cannot be parsed.
    """
    import json as _json

    for sibling in cif.parent.glob("confidence_*_model_*.json"):
        try:
            data = _json.loads(sibling.read_text())
        except (OSError, _json.JSONDecodeError):
            continue
        score = data.get("confidence_score")
        if score is None:
            continue
        try:
            return float(score)
        except (TypeError, ValueError):
            continue
    return None


def build_boltz_yaml(
    *,
    inputs: RunInputs,
    state: str,
    seed: int,
    entity_names: list[str],
    include_restraints: bool,
    restraints_lower: dict | None = None,
) -> dict:
    """Build the upstream Boltz YAML body for one (state, seed) job.

    ``include_restraints`` is reserved for future use; vanilla passes
    False and the restraints / conformer_restraints blocks are omitted. If True,
    ``restraints_lower`` is the already-lowered upstream-shape dict produced by
    a restraint lowering layer (currently no-op).
    """
    fasta = inputs.protein_fasta.read_text()
    sequence = _first_fasta_sequence(fasta)
    sequences: list[dict] = [
        {
            "protein": {
                "id": "A",
                "sequence": sequence,
                "msa": "empty",  # default, callers override via cfg msa_mode
            }
        }
    ]
    chain_id_iter = iter("BCDEFGHIJKLMNOPQRSTUVWXYZ")
    for entity_name in entity_names:
        chain_id = next(chain_id_iter)
        e = inputs.ligand_entities[entity_name]
        ligand_dict = _ligand_dict(chain_id, e)
        sequences.append({"ligand": ligand_dict})

    templates = []
    for t in inputs.protein_templates:
        entry: dict[str, Any] = {}
        suffix = t.path.suffix.lower()
        key = "cif" if suffix in (".cif", ".mmcif") else "pdb"
        entry[key] = str(t.path)
        if t.chain_id:
            entry["chain_id"] = list(t.chain_id)
        if t.template_id:
            entry["template_id"] = list(t.template_id)
        if t.boltz_extra:
            entry.update(t.boltz_extra)
        templates.append(entry)

    doc: dict[str, Any] = {
        "version": 1,
        "sequences": sequences,
    }
    if templates:
        doc["templates"] = templates
    if include_restraints and restraints_lower:
        # placeholder: restraint config block goes here when implemented
        # `restraints_config:` wrapper (verified against upstream restr_example.yaml).
        if "restraints_config" in restraints_lower:
            doc["restraints_config"] = restraints_lower["restraints_config"]
        if "constraints" in restraints_lower:
            doc["constraints"] = restraints_lower["constraints"]
    return doc


def _ligand_dict(chain_id: str, e: LigandEntity) -> dict[str, Any]:
    """Emit the per-ligand block: ``{id, smiles}`` (SDF) or ``{id, ccd}``."""
    if e.sdf is not None:
        return {"id": chain_id, "smiles": _sdf_first_smiles(e.sdf)}
    if e.ccd is not None:
        return {"id": chain_id, "ccd": e.ccd}
    raise ValueError(f"LigandEntity {e.name!r} has neither sdf nor ccd")


def _sdf_first_smiles(path: Path) -> str:
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(path), removeHs=False)
    if not len(suppl) or suppl[0] is None:
        raise ValueError(f"SDF {path}: cannot parse")
    return Chem.MolToSmiles(suppl[0])


def _first_fasta_sequence(text: str) -> str:
    seq: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if seq:
                break
            continue
        seq.append(line.strip())
    return "".join(seq)


def _dump_yaml(doc: dict) -> str:
    import yaml

    return yaml.safe_dump(doc, sort_keys=False)
