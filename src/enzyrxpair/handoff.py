"""Validate and package one existing complex for human review before MD."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from .validation.structure_check import validate_complex, validate_component


def prepare_handoff(complex_pdb: Path, smiles: str | None, out_dir: Path, *,
                    ligand_chain: str = "X", ligand_resseq: int | None = None,
                    components: list[dict] | None = None,
                    sources: tuple[Path, ...] = ()) -> dict:
    """Write a new, self-contained candidate bundle, retaining rejected evidence."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"refusing populated output directory: {out_dir}")
    inputs = [complex_pdb, *sources]
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"input file missing: {path}")
    if components is not None:
        checks = []
        for c in components:
            chain, _, number = c["residue"].partition(":")
            checks.append(validate_component(complex_pdb, c["smiles"], chain, int(number),
                                             linked=c["part_of_protein"]))
        ok = bool(checks) and all(c["ok"] for c in checks)
        validation = {"overall_ok": ok, "components": checks}
        mapping, provenance = components, {}
        ligands = "; ".join(f"{c['resname']} {c['residue']} `{c['smiles']}`" for c in components)
        n_mapped = sum(len(c["atoms"]) for c in components)
    else:
        result = validate_complex(complex_pdb, smiles, ligand_chain=ligand_chain, ligand_resseq=ligand_resseq)
        ok, validation = result.overall_ok, result.to_json()
        mapping, provenance = result.atom_mapping, result.provenance
        where = f"chain {ligand_chain}" + ("" if ligand_resseq is None else f" residue {ligand_resseq}")
        ligands, n_mapped = f"{where}; SMILES `{smiles}`", len(mapping)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(complex_pdb, out_dir / "candidate.pdb")
    source_records = []
    for i, path in enumerate(sources, start=1):
        target = out_dir / f"source_{i}{path.suffix}"
        shutil.copyfile(path, target)
        source_records.append({"original_path": str(path.resolve()), "file": target.name,
                               "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    (out_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (out_dir / "atom_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    manifest = {
        "schema_version": 1,
        "status": "candidate_for_review" if ok else "rejected",
        "complex": "candidate.pdb", "ligand_chain": ligand_chain if components is None else None,
        "ligand_resseq": ligand_resseq,
        # ready to paste under `components:` of an mdflow-input spec
        "mdflow_components": None if components is None else [
            {"from": dict(zip(("chain", "resseq"), (c["residue"].split(":")[0], int(c["residue"].split(":")[1])))),
             "smiles": c["smiles"], "resname": c["resname"]}
            for c in components if not c["part_of_protein"]],
        "smiles": smiles, "validation": "validation.json",
        "atom_mapping": "atom_mapping.json", "sources": source_records,
        "provenance": provenance,
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(out_dir.iterdir()) if p.is_file()},
        "next": "human review of chemistry, missing components, waters/metals and atom identity; then md-flow",
    }
    (out_dir / "REPORT.md").write_text(
        "# Enzyme complex candidate\n\n"
        f"Status: {manifest['status']}\n\n"
        f"Ligand: {ligands}\n\n"
        f"Structural checks: {'passed' if ok else 'failed'}; "
        f"mapped heavy atoms: {n_mapped}.\n\n"
        "See validation.json for every check and handoff.json for hashes and sources. "
        "NAC distances are informational, not proof of a reactive pose.\n\n"
        "Review required: chemical state and mechanism; full component inventory; "
        "cofactor/water/metal placement; symmetric atom identities; alternatives and selection. "
        "No MD or reaction calculation has been authorized by this bundle.\n"
    )
    manifest["files_sha256"]["REPORT.md"] = hashlib.sha256((out_dir / "REPORT.md").read_bytes()).hexdigest()
    (out_dir / "handoff.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
