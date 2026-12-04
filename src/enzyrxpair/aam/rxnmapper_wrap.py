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

    return RXNMapper()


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
