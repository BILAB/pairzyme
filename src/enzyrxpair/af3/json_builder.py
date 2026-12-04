"""Build AF3 input JSON jobs for protein + state ligand combinations.

We emit AlphaFold 3 dialect, JSON version 1, supported by AF3 v3.0.1:

    {
      "name": "<case>_<state>_seed<seed>",
      "modelSeeds": [<seed>],
      "sequences": [
        {"protein": {"id": "A", "sequence": "<fasta>"}},
        {"ligand": {"id": "B", "smiles": "<state_smiles>"}},
        {"ligand": {"id": "C", "ccdCodes": ["MG"]}}
      ],
      "version": 1,
      "dialect": "alphafold3"
    }

One file per (state, seed). Missing protein sequence raises early.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from ..defaults import DEFAULT_AF3_SEEDS


_PROTEIN_SEQUENCE = re.compile(r"[ACDEFGHIKLMNPQRSTVWYX]+")


def _validate_sequence(sequence: str) -> None:
    if not _PROTEIN_SEQUENCE.fullmatch(sequence):
        raise ValueError("protein sequence contains invalid amino-acid characters (no gaps or stops)")


def read_fasta_first_sequence(path: Path | str) -> str:
    """Concatenate the first record of a FASTA file into a single sequence string."""
    text = Path(path).read_text()
    parts: list[str] = []
    seen_header = False
    for line in text.splitlines():
        if line.startswith(">"):
            if seen_header:
                break
            seen_header = True
            continue
        parts.append(line.strip())
    seq = "".join(parts)
    if not seq:
        raise ValueError(f"no sequence found in {path}")
    _validate_sequence(seq.upper())
    return seq.upper()


def build_af3_job(
    *,
    case: str,
    state_name: str,
    seed: int,
    protein_sequence: str,
    ligand_smiles: str | list[str],
    state_ccd_codes: Iterable[str] = (),
    static_entities: Iterable[str] = (),
) -> dict:
    _validate_sequence(protein_sequence)
    if type(seed) is not int or seed < 0:
        raise ValueError("AF3 seed must be a non-negative integer")
    for label, value in (("case", case), ("state", state_name)):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"{label} must contain only letters, digits, underscores or hyphens")
    # This builder uses the single-letter subset of AF3's uppercase chain IDs.
    # Layout: A = protein, B/C/... = SMILES ligands (substrate + cosubstrates),
    # then continuing letters for state-specific CCD ligands (cofactors like
    # SAM/SAH) followed by shared CCD ligands (ions like MG). AF3 v3 has no
    # separate `ion` sequence type — ions and CCD cofactors both ride on
    # `ligand` with `ccdCodes`.
    smiles_list = [ligand_smiles] if isinstance(ligand_smiles, str) else list(ligand_smiles)
    from rdkit import Chem

    if not smiles_list or any(not smi or Chem.MolFromSmiles(smi) is None for smi in smiles_list):
        raise ValueError("at least one valid ligand SMILES is required")
    sequences: list[dict] = [
        {"protein": {"id": "A", "sequence": protein_sequence}},
    ]
    next_id_ord = ord("B")
    for smi in smiles_list:
        seq_id = chr(next_id_ord)
        if seq_id > "Z":
            raise ValueError(
                "too many ligand entities for AF3 single-letter id namespace"
            )
        sequences.append({"ligand": {"id": seq_id, "smiles": smi}})
        next_id_ord += 1
    all_ccds: list[str] = list(state_ccd_codes) + list(static_entities)
    for ccd in all_ccds:
        if not isinstance(ccd, str) or not re.fullmatch(r"[A-Za-z0-9]+", ccd):
            raise ValueError(f"invalid CCD code: {ccd!r}")
        seq_id = chr(next_id_ord)
        if seq_id > "Z":
            raise ValueError(
                f"too many CCD entities for AF3 single-letter id namespace; "
                f"got {len(all_ccds)}"
            )
        sequences.append({"ligand": {"id": seq_id, "ccdCodes": [ccd]}})
        next_id_ord += 1
    return {
        "name": f"{case}_{state_name}_seed{seed}",
        "modelSeeds": [seed],
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 1,
    }


def write_jobs(
    *,
    case: str,
    protein_fasta: Path | str,
    state_smiles: dict[str, str | list[str]],
    out_dir: Path | str,
    seeds: list[int] | None = None,
    static_entities: Iterable[str] = (),
    state_ccd_codes: dict[str, list[str]] | None = None,
) -> list[Path]:
    """Write one JSON per (state, seed) under `out_dir/`.

    `state_ccd_codes` is an optional `{state: [CCD, ...]}` mapping for
    cofactors that differ between states (e.g. SAM in R, SAH in P). They
    are emitted as additional `{ligand: {ccdCodes: [...]}}` entries
    before any shared `static_entities`. Returns the list of created paths.
    """
    seeds = list(DEFAULT_AF3_SEEDS if seeds is None else seeds)
    if not seeds:
        raise ValueError("at least one AF3 seed is required")
    sequence = read_fasta_first_sequence(protein_fasta)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_ccd_codes = state_ccd_codes or {}
    written: list[Path] = []
    for state, smiles in state_smiles.items():
        for seed in seeds:
            job = build_af3_job(
                case=case,
                state_name=state,
                seed=seed,
                protein_sequence=sequence,
                ligand_smiles=smiles,
                state_ccd_codes=state_ccd_codes.get(state, []),
                static_entities=static_entities,
            )
            path = out_dir / f"{case}_{state}_seed{seed}.json"
            path.write_text(json.dumps(job, indent=2))
            written.append(path)
    return written
