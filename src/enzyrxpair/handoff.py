"""Validate and package one existing complex for human review before MD."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from .validation.structure_check import validate_complex


def prepare_handoff(complex_pdb: Path, smiles: str, out_dir: Path, *,
                    ligand_chain: str = "X", sources: tuple[Path, ...] = ()) -> dict:
    """Write a new, self-contained candidate bundle, retaining rejected evidence."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"refusing populated output directory: {out_dir}")
    inputs = [complex_pdb, *sources]
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"input file missing: {path}")
    result = validate_complex(complex_pdb, smiles, ligand_chain=ligand_chain)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(complex_pdb, out_dir / "candidate.pdb")
    source_records = []
    for i, path in enumerate(sources, start=1):
        target = out_dir / f"source_{i}{path.suffix}"
        shutil.copyfile(path, target)
        source_records.append({"original_path": str(path.resolve()), "file": target.name,
                               "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    (out_dir / "validation.json").write_text(json.dumps(result.to_json(), indent=2) + "\n")
    (out_dir / "atom_mapping.json").write_text(json.dumps(result.atom_mapping, indent=2) + "\n")
    manifest = {
        "schema_version": 1,
        "status": "candidate_for_review" if result.overall_ok else "rejected",
        "complex": "candidate.pdb", "ligand_chain": ligand_chain,
        "smiles": smiles, "validation": "validation.json",
        "atom_mapping": "atom_mapping.json", "sources": source_records,
        "provenance": result.provenance,
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(out_dir.iterdir()) if p.is_file()},
        "next": "human review of chemistry, missing components, waters/metals and atom identity; then md-flow",
    }
    (out_dir / "REPORT.md").write_text(
        "# Enzyme complex candidate\n\n"
        f"Status: {manifest['status']}\n\n"
        f"Ligand: chain {ligand_chain}; SMILES `{smiles}`\n\n"
        f"Structural checks: {'passed' if result.overall_ok else 'failed'}; "
        f"mapped heavy atoms: {len(result.atom_mapping)}.\n\n"
        "See validation.json for every check and handoff.json for hashes and sources. "
        "NAC distances are informational, not proof of a reactive pose.\n\n"
        "Review required: chemical state and mechanism; full component inventory; "
        "cofactor/water/metal placement; symmetric atom identities; alternatives and selection. "
        "No MD or reaction calculation has been authorized by this bundle.\n"
    )
    manifest["files_sha256"]["REPORT.md"] = hashlib.sha256((out_dir / "REPORT.md").read_bytes()).hexdigest()
    (out_dir / "handoff.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
