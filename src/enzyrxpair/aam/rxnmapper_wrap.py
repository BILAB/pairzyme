"""Thin wrapper around rxnmapper.RXNMapper with lazy loading.

The transformer model is non-trivial to load (~500 MB on first call), so we
keep import / instantiation inside a function and cache the instance.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class MappedReaction:
    mapped_rxn: str
    confidence: float


class RxnTooLongForRxnmapper(ValueError):
    """Raised pre-call when a reaction SMILES exceeds the RXNMapper
    transformer's tokenizer cap (~512). The model raises a generic
    ValueError otherwise, swallowed downstream as a vague "all backends
    failed" with no signal that the cause was RC3 (the ledger token cap).
    Carry ``n_tokens`` / ``limit`` / ``smiles_len`` for actionable
    diagnostics in select_reaction_moves.
    """

    def __init__(self, n_tokens: int, limit: int, smiles_len: int):
        super().__init__(
            f"Reaction SMILES has {n_tokens} tokens > limit {limit} "
            f"(SMILES length {smiles_len} chars); RXNMapper cannot map this. "
            "Reconcile against an oracle/curated reaction is mandatory for "
            "this reaction class (RC3)."
        )
        self.n_tokens = n_tokens
        self.limit = limit
        self.smiles_len = smiles_len


@lru_cache(maxsize=1)
def _get_mapper():  # pragma: no cover - exercised only with model on disk
    from rxnmapper import RXNMapper

    return RXNMapper(config={"model_path": str(_model_directory())})


def _model_directory():
    """RXNMapper's own model in the file format that current PyTorch reads.

    rxnmapper ships its checkpoint in the format used before PyTorch 1.6, which
    ``torch.load`` refuses by default since 2.6. The file comes with the
    installed package, so it is as trusted as the package's code; it is read
    once and saved again in the current format in the user's cache.
    """
    import os
    import shutil
    from importlib.metadata import version
    from pathlib import Path
    from uuid import uuid4

    import rxnmapper
    import torch

    source = Path(rxnmapper.__file__).parent / "models/transformers/albert_heads_8_uspto_all_1310k"
    checkpoint = source / "pytorch_model.bin"
    if not checkpoint.is_file():
        raise RuntimeError(f"rxnmapper's model is not at {source}; install rxnmapper 0.4 or 0.5")
    with open(checkpoint, "rb") as fh:
        if fh.read(2) == b"PK":
            return source
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    target = cache / "enzyrxpair" / f"rxnmapper-{version('rxnmapper')}"
    if not (target / "pytorch_model.bin").is_file():
        part = target.with_name(f"{target.name}.{uuid4().hex}")
        shutil.copytree(source, part, ignore=shutil.ignore_patterns("pytorch_model.bin", "training_args.bin"))
        torch.save(torch.load(checkpoint, map_location="cpu", weights_only=False), part / "pytorch_model.bin")
        try:
            part.rename(target)
        except OSError:          # another process was faster
            shutil.rmtree(part)
    return target


def map_reactions(reaction_smiles: list[str]) -> list[MappedReaction]:
    """Map a batch of reaction SMILES with RXNMapper.

    Each item must be a single reaction SMILES `reactants>>products` (no
    catalysts segment). Returns one MappedReaction per input.
    """
    if not reaction_smiles:
        return []
    mapper = _get_mapper()
    # D-P2: pre-check token length so caller gets a typed RC3 signal
    # instead of the model's generic ValueError swallowed downstream.
    tok = getattr(mapper, "tokenizer", None)
    if tok is not None:
        limit = int(getattr(tok, "model_max_length", 512) or 512)
        for s in reaction_smiles:
            try:
                n = len(tok(s)["input_ids"])
            except Exception:  # noqa: BLE001
                continue  # let the model raise its own error path
            if n > limit:
                raise RxnTooLongForRxnmapper(n, limit, len(s))
    raw = mapper.get_attention_guided_atom_maps(reaction_smiles)
    return [MappedReaction(r["mapped_rxn"], float(r["confidence"])) for r in raw]


def map_reaction(reaction_smiles: str) -> MappedReaction:
    """Convenience: single-reaction wrapper around `map_reactions`."""
    return map_reactions([reaction_smiles])[0]
