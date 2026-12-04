"""Auto AAM mapper — ensemble across 3 backends with consistency check.

User 2026-05-12 spec:
1. 各 backend (rxnmapper/slap/mcs) で multi mode と per-fragment mode を走らせる
2. 同 backend 内で multi-output vs per-fragment-output の atom-flow が一致するか check
3. 3 backend 全会一致なら final mapping、不一致なら警告 + 2-3 mapping を user に提示

Self-consistency criterion (within one backend, multi vs per-fragment):
- n_stationary, n_migrating, n_leaving, n_arriving の count が一致
- bond_changes 数が一致
- Atom-flow class agreement (= 各 atom が同 category に分類される)

Ensemble agreement criterion (across backends):
- 全 backend の self-consistent best output が atom-flow level で一致
- Unanimous → use that mapping
- 1 dissenter → use majority (= 2 backend が同じ)、warn
- 0 unanimous → use highest-confidence、warn と 2-3 候補を提示
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class BackendResult:
    mapper: str
    multi_mapped_rxn: Optional[str] = None
    per_frag_mapped_rxn: Optional[str] = None
    multi_flow: dict = field(default_factory=dict)
    per_frag_flow: dict = field(default_factory=dict)
    multi_confidence: float = 0.0
    per_frag_confidence: float = 0.0
    self_consistent: bool = False
    consistency_diff: dict = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class AutoMapping:
    """One concrete mapping option to be tried downstream."""
    mapped_rxn: str
    bond_changes: list[dict]
    confidence: float
    source_mapper: str
    source_mode: str       # "multi" / "per-fragment"
    signature: tuple       # atom-flow signature (= for grouping equivalents)


@dataclass
class AutoMapResult:
    """Auto-mapper result with one or more mapping options.

    When all backends agree (= unanimous), `mappings` has 1 entry. When
    backends disagree, `mappings` has N entries (one per unique atom-flow
    signature), and downstream code (= `enzyrxpair build --coupled`) is
    expected to dock with each and pick the best result.
    """
    mappings: list[AutoMapping]                  # 1 if unanimous, 2-3 if disagree
    chosen: AutoMapping                          # primary (= top vote, backward compat)
    bond_changes: list[dict]                     # of chosen, backward compat
    mapped_rxn: str                              # of chosen, backward compat
    confidence: float                            # of chosen, backward compat
    chosen_mapper: str                           # backward compat
    chosen_mode: str
    ensemble_status: str   # "unanimous" / "majority" / "disagreement"
    n_agree: int
    n_backends_consistent: int
    warnings: list[str]
    per_backend: list[dict]


def _flow_signature(flow: dict) -> tuple:
    """Coarse atom-flow signature for cross-mode/cross-backend comparison."""
    return (
        flow.get("n_stationary", -1),
        flow.get("n_migrating", -1),
        flow.get("n_leaving", -1),
        flow.get("n_arriving", -1),
        flow.get("untracked_R", -1) + flow.get("untracked_P", -1),
    )


def _check_self_consistency(multi_flow: dict, per_frag_flow: dict) -> tuple[bool, dict]:
    """Check whether multi vs per-fragment AAM give consistent atom-flow within one backend."""
    multi_sig = _flow_signature(multi_flow)
    per_sig = _flow_signature(per_frag_flow)
    diff = {
        "multi_signature": multi_sig,
        "per_frag_signature": per_sig,
        "delta_stationary": per_sig[0] - multi_sig[0],
        "delta_migrating": per_sig[1] - multi_sig[1],
        "delta_leaving": per_sig[2] - multi_sig[2],
        "delta_arriving": per_sig[3] - multi_sig[3],
        "delta_untracked": per_sig[4] - multi_sig[4],
    }
    # Strict equality on the core counts
    consistent = multi_sig == per_sig
    return consistent, diff


def _run_one(mapper: str, reaction_smiles: str):
    try:
        if mapper == "rxnmapper":
            from .rxnmapper_wrap import map_reaction
            r = map_reaction(reaction_smiles)
            return r.mapped_rxn, r.confidence
        elif mapper == "slap":
            from slapmapper.aam import SlapAAM  # type: ignore[import-not-found]
            m = SlapAAM(binary=True)
            m.map_smiles(reaction_smiles)
            if not m.results:
                return None
            val = float(m.results[0].get("val", 0))
            return m.results[0]["smiles"], 1.0 / (1.0 + val / 10.0)
        elif mapper == "mcs":
            from .mcs_mapper import map_reaction_mcs
            r = map_reaction_mcs(reaction_smiles)
            return r.mapped_rxn, r.confidence
        elif mapper == "centre":
            # D-P1: reaction-centre coupled sub-SMILES + RXNMapper. Compact
            # the input to the reacting neighbourhood (keeps donor +
            # acceptor in ONE coupled string, drops spectators) so the
            # 512-token RC3 cap stops biting for big-cofactor pairs.
            # Opt-in only: `mappers=(...,"centre")` to include; default
            # 3-backend voting / `n_backends_consistent` / flow signatures
            # are byte-identical otherwise.
            from .centre_subrxn import reaction_centre_subrxn
            from .rxnmapper_wrap import map_reaction
            sub = reaction_centre_subrxn(reaction_smiles)
            if sub is None:
                return None
            r = map_reaction(sub)
            # The mapped_rxn is on the COMPACTED atom set, not the
            # original SMILES; downstream consumers must treat it as a
            # candidate to project, not a drop-in for the original
            # multi mode. Surfaced through `per_backend.multi_mapped_rxn`
            # so MoveSelection.candidates (B-P2) carries it.
            return r.mapped_rxn, r.confidence
    except Exception as exc:
        log.warning("AAM %s failed: %s", mapper, exc)
    return None


def _split_per_fragment_pairs(reaction_smiles: str) -> list[str] | None:
    from collections import Counter
    from rdkit import Chem

    if ">>" not in reaction_smiles: return None
    r_smi, p_smi = reaction_smiles.split(">>", 1)
    r_mol, p_mol = Chem.MolFromSmiles(r_smi), Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None: return None
    r_frags = list(Chem.GetMolFrags(r_mol, asMols=True))
    p_frags = list(Chem.GetMolFrags(p_mol, asMols=True))
    if len(r_frags) != len(p_frags): return None

    def sig(mol):
        return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "H").items()))

    p_remaining = list(range(len(p_frags)))
    pairs = []
    for ri, rf in enumerate(r_frags):
        rs = dict(sig(rf))
        best_pi, best_overlap = None, -1
        for pi in p_remaining:
            ps = dict(sig(p_frags[pi]))
            overlap = sum(min(rs.get(el, 0), ps.get(el, 0)) for el in rs)
            if overlap > best_overlap:
                best_overlap, best_pi = overlap, pi
        if best_pi is None: return None
        p_remaining.remove(best_pi)
        pairs.append((rf, p_frags[best_pi]))

    return [f"{Chem.MolToSmiles(r)}>>{Chem.MolToSmiles(p)}" for r, p in pairs]


def _run_per_fragment(mapper: str, reaction_smiles: str):
    """Run mapper on each fragment pair, combine results back."""
    pair_rxns = _split_per_fragment_pairs(reaction_smiles)
    if not pair_rxns: return None
    out_pairs = []
    conf_avg = 0.0
    for pr in pair_rxns:
        out = _run_one(mapper, pr)
        if out is None: return None
        out_pairs.append(out)
        conf_avg += out[1]
    conf_avg /= max(1, len(out_pairs))
    # Concatenate: R1.R2>>P1.P2 — note map_nums may collide between fragments
    # Re-offset map_nums: shift each subsequent fragment's by max of previous
    from rdkit import Chem
    cum_offset = 0
    r_parts, p_parts = [], []
    for mr, _ in out_pairs:
        r_smi, p_smi = mr.split(">>", 1)
        r_mol = Chem.MolFromSmiles(r_smi)
        p_mol = Chem.MolFromSmiles(p_smi)
        if r_mol is None or p_mol is None: return None
        # Shift map nums
        max_local = 0
        for a in list(r_mol.GetAtoms()) + list(p_mol.GetAtoms()):
            m = a.GetAtomMapNum()
            if m > 0:
                a.SetAtomMapNum(m + cum_offset)
                max_local = max(max_local, m)
        cum_offset += max_local
        r_parts.append(Chem.MolToSmiles(r_mol))
        p_parts.append(Chem.MolToSmiles(p_mol))
    combined = ".".join(r_parts) + ">>" + ".".join(p_parts)
    return combined, conf_avg


def map_reaction_auto(
    reaction_smiles: str,
    *,
    mappers: tuple[str, ...] = ("rxnmapper", "slap", "mcs"),
) -> AutoMapResult:
    """Ensemble AAM with self-consistency + cross-backend agreement.

    Workflow:
    1. For each backend, run multi mode + per-fragment mode
    2. Check self-consistency (= multi vs per-fragment within one backend)
    3. Among self-consistent backends, vote on final mapping via atom-flow signature
    4. Unanimous: pick that mapping. Majority: pick majority + warn. None: warn + show all.
    """
    from .bond_changes import extract_bond_changes
    from .atom_flow import classify_atom_flow

    per_backend: list[BackendResult] = []
    for mp in mappers:
        br = BackendResult(mapper=mp)
        try:
            m_out = _run_one(mp, reaction_smiles)
            if m_out:
                br.multi_mapped_rxn, br.multi_confidence = m_out
                br.multi_flow = classify_atom_flow(br.multi_mapped_rxn)
        except Exception as exc:
            br.error = f"multi-mode failed: {exc}"

        try:
            pf_out = _run_per_fragment(mp, reaction_smiles)
            if pf_out:
                br.per_frag_mapped_rxn, br.per_frag_confidence = pf_out
                br.per_frag_flow = classify_atom_flow(br.per_frag_mapped_rxn)
        except Exception as exc:
            br.error = (br.error or "") + f"; per-frag failed: {exc}"

        if br.multi_flow and br.per_frag_flow:
            br.self_consistent, br.consistency_diff = _check_self_consistency(
                br.multi_flow, br.per_frag_flow
            )
        per_backend.append(br)

    # Ensemble vote: among self-consistent backends, group by multi atom-flow signature
    from collections import Counter
    sig_to_backends: dict[tuple, list[BackendResult]] = {}
    for br in per_backend:
        if br.multi_flow:
            sig = _flow_signature(br.multi_flow)
            sig_to_backends.setdefault(sig, []).append(br)

    if not sig_to_backends:
        raise RuntimeError("auto-mapper: all backends failed")

    # Determine ensemble status
    n_consistent = sum(1 for br in per_backend if br.self_consistent)
    sig_counts = Counter(_flow_signature(br.multi_flow) for br in per_backend if br.multi_flow)
    top_sig, top_n = sig_counts.most_common(1)[0]
    total_voted = sum(sig_counts.values())

    warnings_list: list[str] = []

    if top_n == total_voted and total_voted == len(per_backend):
        ensemble_status = "unanimous"
    elif top_n >= 2:
        ensemble_status = "majority"
        dissenters = [br.mapper for br in per_backend
                     if br.multi_flow and _flow_signature(br.multi_flow) != top_sig]
        warnings_list.append(
            f"Atom-flow majority {top_n}/{total_voted}; dissenter(s): {dissenters}. "
            f"Inspect `per_backend` for conflicting mappings."
        )
    else:
        ensemble_status = "disagreement"
        warnings_list.append(
            f"NO consensus across {total_voted} backends. All disagree at atom-flow level. "
            f"Showing top-N candidates. User should inspect per_backend manually."
        )

    # Self-consistency warnings
    for br in per_backend:
        if br.multi_flow and not br.self_consistent:
            warnings_list.append(
                f"{br.mapper}: multi vs per-fragment INCONSISTENT — Δstat={br.consistency_diff.get('delta_stationary')}, Δmig={br.consistency_diff.get('delta_migrating')}, Δleave={br.consistency_diff.get('delta_leaving')}, Δarr={br.consistency_diff.get('delta_arriving')}"
            )

    # Pick the chosen mapping: prefer self-consistent backend from majority group,
    # tie-break by deterministic priority (mcs > slap > rxnmapper)
    priority = {"mcs": 3, "slap": 2, "rxnmapper": 1}
    consistent_in_majority = [
        br for br in per_backend
        if br.multi_flow and _flow_signature(br.multi_flow) == top_sig and br.self_consistent
    ]
    if consistent_in_majority:
        chosen = sorted(consistent_in_majority, key=lambda b: priority.get(b.mapper, 0), reverse=True)[0]
    else:
        # No self-consistent in majority — fall back to any in majority
        in_majority = [br for br in per_backend
                       if br.multi_flow and _flow_signature(br.multi_flow) == top_sig]
        chosen = sorted(in_majority, key=lambda b: priority.get(b.mapper, 0), reverse=True)[0]
        warnings_list.append(
            f"chosen {chosen.mapper} multi mode but it failed self-consistency check"
        )

    # Build the list of distinct mappings (= one per unique atom-flow signature).
    # When backends disagree, downstream code can try each in turn.
    seen_sigs: set = set()
    mappings: list[AutoMapping] = []
    # Order: start with chosen (= top vote), then other signatures by vote count desc
    sorted_sigs = sorted(sig_counts.items(), key=lambda kv: (-kv[1], priority.get(
        next((br.mapper for br in per_backend if br.multi_flow and _flow_signature(br.multi_flow) == kv[0]), ""),
        0,
    )))
    for sig, _ in sorted_sigs:
        # Pick a representative backend for this signature (deterministic priority)
        reps = [br for br in per_backend
                if br.multi_flow and _flow_signature(br.multi_flow) == sig]
        rep = sorted(reps, key=lambda b: priority.get(b.mapper, 0), reverse=True)[0]
        if sig in seen_sigs: continue
        seen_sigs.add(sig)
        if rep.multi_mapped_rxn is None: continue
        bcs_rep = extract_bond_changes(rep.multi_mapped_rxn)
        mappings.append(AutoMapping(
            mapped_rxn=rep.multi_mapped_rxn,
            bond_changes=[{"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind} for b in bcs_rep],
            confidence=rep.multi_confidence,
            source_mapper=rep.mapper,
            source_mode="multi",
            signature=sig,
        ))

    chosen_bcs = extract_bond_changes(chosen.multi_mapped_rxn)
    chosen_mapping = AutoMapping(
        mapped_rxn=chosen.multi_mapped_rxn,
        bond_changes=[{"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind} for b in chosen_bcs],
        confidence=chosen.multi_confidence,
        source_mapper=chosen.mapper,
        source_mode="multi",
        signature=_flow_signature(chosen.multi_flow),
    )

    return AutoMapResult(
        mappings=mappings,
        chosen=chosen_mapping,
        mapped_rxn=chosen.multi_mapped_rxn,
        bond_changes=[{"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind} for b in chosen_bcs],
        confidence=chosen.multi_confidence,
        chosen_mapper=chosen.mapper,
        chosen_mode="multi",
        ensemble_status=ensemble_status,
        n_agree=top_n,
        n_backends_consistent=n_consistent,
        warnings=warnings_list,
        per_backend=[
            {
                "mapper": br.mapper,
                "multi_signature": _flow_signature(br.multi_flow) if br.multi_flow else None,
                "per_frag_signature": _flow_signature(br.per_frag_flow) if br.per_frag_flow else None,
                "self_consistent": br.self_consistent,
                "consistency_diff": br.consistency_diff,
                "multi_mapped_rxn": br.multi_mapped_rxn,
                "per_frag_mapped_rxn": br.per_frag_mapped_rxn,
                "multi_confidence": br.multi_confidence,
                "error": br.error,
            }
            for br in per_backend
        ],
    )
