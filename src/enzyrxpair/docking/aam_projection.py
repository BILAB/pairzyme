"""AAM-projection: synthesize a reaction state from a docked reference state.

This is the **canonical R/P (R/IM/P) pair generator** (ledger-LOCKED recipe).

State *A* (e.g. R) is docked once with the multiseed strategy (the LOCKED
winner). State *B* (e.g. P) is **not docked independently** — independent
docking lets the two states settle into different sub-poses and the heavy-atom
RMSD between them diverges to 4-7 A, which is unusable as a Growing-String /
NEB end-point. Instead *B* copies *A* verbatim and only the reaction-centre
atoms are repositioned, at ideal local geometry off their *new* bonding
partner. Every non-reacting atom keeps its *A* coordinate, so the A/B
heavy-atom RMSD stays < 1 A (GSM / NEB friendly).

This generalises an earlier case-specific projection recipe, which hard-coded
(1) the two bezA atom moves, (2) RCSB GPP atom names, and (3) a 1.52 A C-C
bond length. Here the moves are derived from the atom-mapped reaction SMILES
(``extract_bond_changes`` machinery), atom identities are resolved through the
per-state SDF, and bond lengths come from a covalent-radius table.

Scope (v1): the *migration* reaction-centre pattern — an atom that breaks a
bond to one partner and forms a bond to another (methyl transfer, 1,2-shift,
proton transfer with ``ignore_h=False``). Pure additions / eliminations whose
new bond joins two non-migrating atoms are reported as unsupported and skipped
with a warning rather than silently mis-placed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Cordero et al. 2008 single-bond covalent radii (A), enough elements for the
# enzyme substrate / cofactor chemistry we cover. Fallback 0.77 (C).
_COVALENT_RADII = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "CL": 1.02, "BR": 1.20, "I": 1.39,
    "MG": 1.41, "ZN": 1.22, "FE": 1.32, "MN": 1.39, "NA": 1.66,
}
# Empirical refinements for the most common reaction-centre pairs (A); a
# covalent-radius sum slightly underestimates these single-bond lengths.
_BOND_LENGTH_OVERRIDE = {
    frozenset(("C", "C")): 1.52,
    frozenset(("C", "N")): 1.47,
    frozenset(("C", "O")): 1.43,
    frozenset(("C", "S")): 1.81,
    frozenset(("C", "H")): 1.09,
    frozenset(("O", "H")): 0.97,
    frozenset(("N", "H")): 1.01,
}


def ideal_bond_length(elem_a: str, elem_b: str) -> float:
    """Ideal single-bond length (A) for an element pair."""
    a, b = elem_a.strip().upper(), elem_b.strip().upper()
    # override table keys are title-cased element symbols
    ov = _BOND_LENGTH_OVERRIDE.get(frozenset((a.title(), b.title())))
    if ov is not None:
        return ov
    ra = _COVALENT_RADII.get(a, _COVALENT_RADII["C"])
    rb = _COVALENT_RADII.get(b, _COVALENT_RADII["C"])
    return ra + rb


_NAC_APPROACH_WEIGHT = 0.4
"""Blend weight for the moved atom's R-approach direction into the vacant
cone (A-P1). The vacant cone alone is 43–64 degrees off the true product
direction for non-methyl acceptors (water O / sp2 carbonyl), because it
discards the near-attack vector the migrating atom already carries in R.
0.4 is the documented global sweet spot on bezA/COMT/VIM1: forming bonds
stay invariant (still placed at ideal bond length from the kept centre,
only the azimuth shifts); breaking-partner distances improve markedly
(bezA CE-SD 0.85→0.24, COMT SD 0.75→0.15, VIM1 C7..N4 1.59→0.61).
No per-system tuning."""


def place_atom(
    center_xyz: np.ndarray,
    occupied_neighbor_xyzs: list[np.ndarray],
    bond_length: float,
    *,
    approach_xyz: np.ndarray | None = None,
    approach_weight: float = _NAC_APPROACH_WEIGHT,
    breaking_partner_xyzs: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Place an atom bonded to ``center`` along the vacant valence direction.

    The vacant direction is the negative of the summed unit vectors from the
    centre to the atoms already bonded to it (so the new atom sits opposite
    the existing substituents — sp3 / sp2 vacant cone). Degenerate cases
    (no neighbours, or neighbours that sum to ~0 such as a linear centre)
    fall back to an arbitrary axis perpendicular to the existing bonds.

    ``approach_xyz`` (opt-in; default None = exact legacy behaviour): the
    moved atom's R-position. When given, blend the vacant cone with the
    unit R-approach direction at ``approach_weight`` — this is the
    near-attack signal the migrating atom already encodes, which the
    vacant cone alone discards. Used by ``project_state`` to fix the
    non-methyl breaking-direction error documented in A-P1.

    ``breaking_partner_xyzs`` (A-P2, opt-in): the R-position of every atom
    the moved atom dissociates from. When the blended (A-P1) placement
    puts the moved atom *closer* to a breaking partner than its R-distance
    (chemically impossible for a dissociating bond), pick whichever of
    {cone, blend} maximises the min breaking separation — a pure safety
    rail against future systems with dissociative geometry traps. By
    measurement the predicate never fires on bezA/COMT/VIM1 (their proj
    separations all exceed R), so the 3 anchors stay byte-identical.
    """
    center = np.asarray(center_xyz, dtype=np.float64)
    if not occupied_neighbor_xyzs:
        return center + np.array([bond_length, 0.0, 0.0])
    sum_v = np.zeros(3)
    units = []
    for nb in occupied_neighbor_xyzs:
        v = np.asarray(nb, dtype=np.float64) - center
        n = np.linalg.norm(v)
        if n > 1e-9:
            u = v / n
            units.append(u)
            sum_v += u
    norm = np.linalg.norm(sum_v)
    if norm > 1e-6:
        vacant = -sum_v / norm
    else:
        # Symmetric / linear: pick a direction perpendicular to the first bond.
        ref = units[0] if units else np.array([1.0, 0.0, 0.0])
        trial = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(trial, ref)) > 0.9:
            trial = np.array([0.0, 1.0, 0.0])
        vacant = np.cross(ref, trial)
        vacant /= np.linalg.norm(vacant)
    direction = vacant
    cone_p = center + vacant * bond_length          # A-P2 candidate 1
    blend_p = cone_p                                 # A-P2 fallback
    if approach_xyz is not None:
        v = np.asarray(approach_xyz, dtype=np.float64) - center
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            d_c = v / n
            blend = (1.0 - approach_weight) * vacant + approach_weight * d_c
            bn = float(np.linalg.norm(blend))
            if bn > 1e-9:
                direction = blend / bn
                blend_p = center + direction * bond_length
    chosen = center + direction * bond_length

    # A-P2: anti-overshoot guard. If ANY breaking partner ends up closer
    # to `chosen` than to the moved atom's R-position (= a chemically
    # invalid dissociating-bond shortening), pick whichever of the two
    # already-computed candidates maximises the min breaking separation.
    if approach_xyz is not None and breaking_partner_xyzs:
        approach = np.asarray(approach_xyz, dtype=np.float64)
        bps = [np.asarray(bp, dtype=np.float64)
               for bp in breaking_partner_xyzs]

        def _min_sep(p: np.ndarray) -> float:
            return min(float(np.linalg.norm(p - bp)) for bp in bps)

        r_sep = _min_sep(approach)
        if _min_sep(chosen) < r_sep:
            # Predicate fired: chosen is closer to a breaker than R was.
            # Pick whichever of {cone, blend} has the larger min-sep.
            chosen = max((cone_p, blend_p), key=_min_sep)
    return chosen


def full_reaction_smiles_from_sdfs(
    reactant_sdfs: list, product_sdfs: list
) -> str:
    """Build a (heavy-atom) reaction SMILES from per-fragment SDF Mols.

    The reactant side joins every substrate / cofactor fragment with ``.``;
    likewise the product side. The cofactor MUST be included — a
    substrate-only reaction hides cofactor-transferred groups (e.g. the SAM
    methyl), which then cannot be derived and have to be hand-injected
    (the bezA technical debt this contract removes).
    """
    from rdkit import Chem

    def join(mols):
        return ".".join(Chem.MolToSmiles(Chem.RemoveHs(m)) for m in mols)

    return f"{join(reactant_sdfs)}>>{join(product_sdfs)}"


@dataclass
class MoveSelection:
    moves: list["AtomMove"]
    source: str  # "auto" | "curated"
    mapped_rxn: str
    diagnostics: list[str]
    # B-P2: enumerated candidate set the auto-mapper considered. SKILL.md
    # Step 4 asks the agent to "collect every candidate ... judge against
    # the mechanism", but the data (`AutoMapResult.mappings` +
    # `per_backend` `multi_mapped_rxn` / `per_frag_mapped_rxn`) was
    # discarded until now. Empty when `mapped_rxn` was supplied directly
    # (= caller already chose) or when the auto-mapper was not run.
    candidates: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# B-P3: oracle-free sanity gate
# ---------------------------------------------------------------------------
def _is_intermolecular_transfer(reaction_smiles: str) -> bool:
    """D-P4 helper: True if any paired (reactant, product) fragment has a
    different heavy-atom multiset. For such reactions per-fragment
    self-consistency is UNDEFINED (the leg cannot represent a fragment-
    crossing event), so reporting `self_consistent == False` on it is
    misleading. Used to upgrade the distrust diagnostic from
    'INCONSISTENT' to 'UNDEFINED — intermolecular transfer'.

    Greedy heavy-formula overlap pairing matches
    auto_mapper._split_per_fragment_pairs; returns False on any parse /
    pairing error (conservative — falls back to the existing message).
    """
    from collections import Counter
    from rdkit import Chem

    if ">>" not in reaction_smiles:
        return False
    r_smi, p_smi = reaction_smiles.split(">>", 1)
    rmol = Chem.MolFromSmiles(r_smi, sanitize=False)
    pmol = Chem.MolFromSmiles(p_smi, sanitize=False)
    if rmol is None or pmol is None:
        return False
    r_frags = list(Chem.GetMolFrags(rmol, asMols=True))
    p_frags = list(Chem.GetMolFrags(pmol, asMols=True))
    if len(r_frags) != len(p_frags) or len(r_frags) < 2:
        return False

    def sig(mol) -> tuple:
        return tuple(sorted(
            Counter(a.GetSymbol() for a in mol.GetAtoms()
                    if a.GetSymbol() != "H").items()
        ))

    p_remaining = list(range(len(p_frags)))
    for rf in r_frags:
        rs = dict(sig(rf))
        best_pi, best_overlap = None, -1
        for pi in p_remaining:
            ps = dict(sig(p_frags[pi]))
            overlap = sum(min(rs.get(el, 0), ps.get(el, 0)) for el in rs)
            if overlap > best_overlap:
                best_overlap, best_pi = overlap, pi
        if best_pi is None:
            return False
        if sig(rf) != sig(p_frags[best_pi]):
            return True       # any paired-but-formula-mismatched -> transfer
        p_remaining.remove(best_pi)
    return False


def sanity_check_mapping(mapped_rxn: str) -> dict:
    """Oracle-free sanity gate on a mapped reaction SMILES.

    Pure deterministic analysis, *necessary but not sufficient*: a pass does
    not certify a correct mapping, but a fail surfaces an entire class of
    broken inputs (atom non-conservation; suspiciously many moves for a
    single intermolecular transfer) without any chemistry oracle. Designed
    to compose with the build-rp UNJUDGED_AUTO_MAP fail-loud path so a
    no-oracle caller has at least one structural guard before burning
    judgement on a fabricated 1,2-shift.

    Returns a dict with::

        formula_conserved      : bool   — reactant heavy-atom multiset == product
        react_formula          : dict   — element -> count (heavy only)
        prod_formula           : dict
        n_moves                : int    — atoms that migrate (heavy)
        n_react_frags          : int    — disconnected reactant fragments
        suspicious_extra_moves : bool   — n_moves > max(n_react_frags-1, 1)
        messages               : list[str]   — human-readable hits

    The "suspicious" heuristic flags the bezA-class fabricated 1,2-shift:
    a single SAM->GPP methyl transfer should produce 1 move; auto-map
    sometimes invents a second self-shift inside SAM, surfacing as
    n_moves > (n_react_frags - 1).
    """
    from collections import Counter
    out: dict = {
        "formula_conserved": False,
        "atom_mapping_valid": False,
        "react_formula": {},
        "prod_formula": {},
        "n_moves": 0,
        "n_react_frags": 0,
        "suspicious_extra_moves": False,
        "messages": [],
    }
    if ">>" not in mapped_rxn:
        out["messages"].append("not a reaction SMILES (no '>>')")
        return out
    react_str, prod_str = mapped_rxn.split(">>", 1)

    from rdkit import Chem
    rmol = Chem.MolFromSmiles(react_str, sanitize=False)
    pmol = Chem.MolFromSmiles(prod_str, sanitize=False)
    if rmol is None or pmol is None:
        out["messages"].append("reactant or product SMILES unparseable by RDKit")
        return out

    rf = Counter(a.GetSymbol() for a in rmol.GetAtoms() if a.GetSymbol() != "H")
    pf = Counter(a.GetSymbol() for a in pmol.GetAtoms() if a.GetSymbol() != "H")
    out["react_formula"] = dict(rf)
    out["prod_formula"] = dict(pf)
    out["formula_conserved"] = (rf == pf)
    identities = []
    for mol in (rmol, pmol):
        atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        maps = [a.GetAtomMapNum() for a in atoms]
        if not maps or any(n <= 0 for n in maps) or len(set(maps)) != len(maps):
            identities.append(None)
        else:
            identities.append({a.GetAtomMapNum(): (a.GetAtomicNum(), a.GetIsotope())
                               for a in atoms})
    out["atom_mapping_valid"] = identities[0] is not None and identities[0] == identities[1]
    if not out["atom_mapping_valid"]:
        out["messages"].append(
            "every heavy atom requires a unique map preserving element and isotope on both sides"
        )
    if not out["formula_conserved"]:
        # Show the mismatch direction.
        all_elems = set(rf) | set(pf)
        diff = {k: rf.get(k, 0) - pf.get(k, 0) for k in all_elems
                if rf.get(k, 0) != pf.get(k, 0)}
        out["messages"].append(
            f"heavy-atom multiset NOT conserved (reactant - product = {diff})"
            " — the reaction SMILES or per-fragment SDFs are wrong; fix the"
            " inputs, not the mapping"
        )

    out["n_react_frags"] = len(Chem.GetMolFrags(rmol))
    try:
        moves, _ = derive_atom_moves(mapped_rxn, ignore_h=True)
    except Exception as exc:  # noqa: BLE001
        out["messages"].append(
            f"derive_atom_moves failed during sanity check ({type(exc).__name__})"
        )
        return out
    out["n_moves"] = len(moves)
    # Heuristic: a single intermolecular group transfer between N
    # reactant fragments needs at most N-1 migrating atoms. n_moves
    # exceeding that with >1 is the fabricated-extra-shift signature.
    threshold = max(out["n_react_frags"] - 1, 1)
    if out["n_moves"] > threshold and out["n_moves"] > 1:
        out["suspicious_extra_moves"] = True
        out["messages"].append(
            f"suspicious move count: n_moves={out['n_moves']} > "
            f"max(n_react_frags-1, 1)={threshold} for a single group-transfer"
            " topology — auto-map may have fabricated an extra shift"
            " (sanity gate, not a chemistry oracle)"
        )
    return out


def select_reaction_moves(
    *,
    mapped_rxn: str | None = None,
    reactant_sdfs: list | None = None,
    product_sdfs: list | None = None,
    curated_mapped_rxn: str | None = None,
    min_confidence: float = 0.5,
    ignore_h: bool = True,
) -> MoveSelection:
    """Resolve reaction-centre moves, auto by default, curated on low trust.

    Provide either an already atom-mapped reaction (``mapped_rxn``) or the
    per-fragment SDFs (``reactant_sdfs`` / ``product_sdfs``) to auto-map via
    the 3-backend ensemble mapper.

    Trust signal — learned the hard way on bezA: ``ensemble_status`` and
    ``confidence`` are NOT chemical-correctness signals. "unanimous" can be a
    coarse atom-flow *signature* coincidence on a chemically wrong solution,
    and ``confidence`` is just the chosen backend's own internal score (bezA:
    "unanimous conf 0.957" while every backend was self-inconsistent and the
    mapping fabricated a methyl 1,2-shift). The only honest signal is
    ``n_backends_consistent`` — how many backends pass their own multi-vs-
    per-fragment self-consistency. We require >= 2 (majority of the 3 are
    internally consistent and agree). Anything less ⇒ distrust ⇒ use
    ``curated_mapped_rxn`` or, failing that, surface the distrust (the caller
    must reconcile against a QM/MM oracle or supply a curated reaction —
    auto must never silently drive projection for this reaction class).
    """
    diagnostics: list[str] = []
    candidates: list[dict] = []
    auto_rxn = mapped_rxn
    if auto_rxn is None:
        if not (reactant_sdfs and product_sdfs):
            raise ValueError(
                "select_reaction_moves: give mapped_rxn or reactant/product SDFs"
            )
        from ..aam.auto_mapper import map_reaction_auto

        raw = full_reaction_smiles_from_sdfs(reactant_sdfs, product_sdfs)
        r = map_reaction_auto(raw)
        auto_rxn = r.mapped_rxn

        # B-P2: enumerate every distinct candidate the auto-mapper
        # considered (cross-backend `mappings` and the per-backend
        # `multi_mapped_rxn` / `per_frag_mapped_rxn`). SKILL.md Step 4
        # asks the agent to "collect every candidate ... judge against
        # the mechanism"; until now that data was discarded and the
        # caller had to hand-reconstruct it with raw map_reaction_auto.
        seen: set[str] = set()
        def _add_candidate(rxn: str | None, src: str, mode: str,
                           extra: dict | None = None) -> None:
            if not rxn or rxn in seen:
                return
            seen.add(rxn)
            try:
                c_moves, _ = derive_atom_moves(rxn, ignore_h=ignore_h)
            except Exception as exc:  # noqa: BLE001
                candidates.append({
                    "mapped_rxn": rxn,
                    "source_backend": src, "source_mode": mode,
                    "n_moves": 0,
                    "moves": [],
                    "derive_error": type(exc).__name__,
                    **(extra or {}),
                })
                return
            candidates.append({
                "mapped_rxn": rxn,
                "source_backend": src, "source_mode": mode,
                "n_moves": len(c_moves),
                "moves": [
                    {"moved_map": m.moved_map, "center_map": m.center_map,
                     "moved_elem": m.moved_elem,
                     "center_elem": m.center_elem,
                     "bond_length": round(m.bond_length, 3)}
                    for m in c_moves
                ],
                **(extra or {}),
            })

        for mp in getattr(r, "mappings", []) or []:
            _add_candidate(
                getattr(mp, "mapped_rxn", None),
                getattr(mp, "source_mapper", "?"),
                getattr(mp, "source_mode", "?"),
                {"confidence": round(float(getattr(mp, "confidence", 0.0)), 3),
                 "signature": list(getattr(mp, "signature", ()))},
            )
        for pb in getattr(r, "per_backend", []) or []:
            name = pb.get("mapper") if isinstance(pb, dict) \
                   else getattr(pb, "mapper", "?")
            _add_candidate(
                pb.get("multi_mapped_rxn") if isinstance(pb, dict)
                else getattr(pb, "multi_mapped_rxn", None),
                name or "?", "multi",
                {"self_consistent": bool(
                    pb.get("self_consistent") if isinstance(pb, dict)
                    else getattr(pb, "self_consistent", False))},
            )
            _add_candidate(
                pb.get("per_frag_mapped_rxn") if isinstance(pb, dict)
                else getattr(pb, "per_frag_mapped_rxn", None),
                name or "?", "per-fragment",
                {"self_consistent": bool(
                    pb.get("self_consistent") if isinstance(pb, dict)
                    else getattr(pb, "self_consistent", False))},
            )
        trusted = r.n_backends_consistent >= 2
        diagnostics.append(
            f"auto-map n_backends_consistent={r.n_backends_consistent}/3 "
            f"(ensemble={r.ensemble_status}, conf={r.confidence:.3f} — "
            f"NOT used as trust signal); trusted={trusted}"
        )
        if not trusted:
            diagnostics.append(
                "auto-map distrusted: < 2 backends self-consistent — this "
                "reaction class needs oracle reconciliation or a curated map"
            )
            # D-P4: distinguish "self-consistency UNDEFINED for intermolecular
            # transfers" (the cross-fragment topology is structurally outside
            # what _split_per_fragment_pairs can model meaningfully -- the
            # leg cannot represent the reaction, so reporting False is
            # misleading) from "INCONSISTENT" (per-frag ran and produced
            # an actually different signature). Numeric `n_backends_consistent`
            # is unchanged (UNDEFINED stays in the not-counted bucket), so
            # the >=2 trust gate is byte-identical -- this is a diagnostic-
            # only honesty upgrade.
            if _is_intermolecular_transfer(raw):
                diagnostics.append(
                    "self-consistency UNDEFINED (intermolecular transfer): "
                    "per-fragment leg cannot represent a fragment-crossing "
                    "event — distrust here is the absence of an applicable "
                    "consistency check, NOT a positive 'inconsistent' verdict"
                )
            # D-P2: actionable RC3 signal — if any backend failed because
            # the rxn SMILES exceeded the RXNMapper tokenizer cap, surface
            # it explicitly so the caller knows the proposer is mcs/slap-only.
            for pb in getattr(r, "per_backend", []) or []:
                err = (pb.get("error") if isinstance(pb, dict)
                       else getattr(pb, "error", None)) or ""
                if "RxnTooLongForRxnmapper" in err or (
                        "token" in err.lower() and "512" in err):
                    diagnostics.append(
                        f"RC3: RXNMapper skipped on {pb.get('mapper', '?')} "
                        f"(rxn SMILES > 512-token cap); proposer fell back "
                        "to mcs/slap — reconcile against oracle / curated is "
                        "mandatory for this reaction class."
                    )
                    break
    else:
        trusted = True

    moves, warnings = derive_atom_moves(auto_rxn, ignore_h=ignore_h)
    diagnostics.extend(warnings)
    accept = trusted and bool(moves) and not warnings

    if accept:
        return MoveSelection(moves, "auto", auto_rxn, diagnostics,
                             candidates=candidates)

    if not moves:
        diagnostics.append("auto-map yielded no migration move")
    if warnings:
        diagnostics.append("auto-map produced unsupported-pattern warnings")

    if curated_mapped_rxn is not None:
        c_moves, c_warn = derive_atom_moves(curated_mapped_rxn, ignore_h=ignore_h)
        diagnostics.append(
            f"fell back to curated map ({len(c_moves)} moves, "
            f"{len(c_warn)} warnings)"
        )
        return MoveSelection(c_moves, "curated", curated_mapped_rxn,
                             diagnostics + c_warn,
                             candidates=candidates)

    diagnostics.append(
        "no curated_mapped_rxn supplied; auto result not trustworthy — "
        "caller must supply a curated mapped reaction"
    )
    # B-P3: oracle-free sanity gate on the untrusted mapping. Non-blocking
    # by design (a heuristic flag, not a chemistry oracle); composes with
    # build-rp's UNJUDGED_AUTO_MAP fail-loud so the caller has at least
    # one structural verdict (atom conservation, fabricated-shift signature)
    # before manually curating.
    sanity = sanity_check_mapping(auto_rxn)
    if not sanity["formula_conserved"]:
        diagnostics.append(
            "sanity gate (no oracle): heavy-atom multiset NOT conserved "
            f"(reactant {sanity['react_formula']} vs product "
            f"{sanity['prod_formula']}) — the SMILES / SDFs are wrong"
        )
    if sanity["suspicious_extra_moves"]:
        diagnostics.append(
            f"sanity gate (no oracle): suspicious move count "
            f"n_moves={sanity['n_moves']} vs n_react_frags="
            f"{sanity['n_react_frags']} (fabricated-shift signature; "
            "necessary not sufficient)"
        )
    return MoveSelection(moves, "auto-untrusted", auto_rxn, diagnostics,
                         candidates=candidates)


@dataclass(frozen=True)
class AtomMove:
    """A reaction-centre atom that migrates from one partner to another.

    ``moved_map`` is repositioned bonded to ``center_map`` (its product-side
    partner), in the vacant cone defined by ``occupied_maps`` (the product
    neighbours of the centre, excluding the moved atom). All map numbers are
    AAM map ids; coordinates are taken from the *reference* (state-A) complex.
    """

    moved_map: int
    center_map: int
    occupied_maps: tuple[int, ...]
    bond_length: float
    moved_elem: str
    center_elem: str
    old_partner_maps: tuple[int, ...] = ()  # bonds broken by the moved atom


def derive_atom_moves(
    mapped_rxn_smiles: str, *, ignore_h: bool = True
) -> tuple[list[AtomMove], list[str]]:
    """Derive migration moves from an atom-mapped reaction SMILES.

    Returns ``(moves, warnings)``. A move is emitted for every atom that both
    breaks and forms a heavy-atom bond (set ``ignore_h=False`` to also project
    proton transfers). Forming bonds whose endpoints are both non-migrating
    are reported in ``warnings`` and skipped (v1 scope).
    """
    from rdkit import Chem

    if ">>" not in mapped_rxn_smiles:
        raise ValueError("expected a reaction SMILES with a `>>` separator")
    react_smi, prod_smi = mapped_rxn_smiles.split(">>", 1)
    if ">" in react_smi:
        react_smi = react_smi.split(">")[0]
    rmol = Chem.MolFromSmiles(react_smi)
    pmol = Chem.MolFromSmiles(prod_smi)
    if rmol is None or pmol is None:
        raise ValueError(f"failed to parse mapped SMILES: {mapped_rxn_smiles!r}")

    def nbrs_syms(mol):
        nb: dict[int, set[int]] = {}
        sy: dict[int, str] = {}
        for at in mol.GetAtoms():
            mi = at.GetAtomMapNum()
            if mi == 0 or (ignore_h and at.GetSymbol() == "H"):
                continue
            sy[mi] = at.GetSymbol()
            s = set()
            for n in at.GetNeighbors():
                mj = n.GetAtomMapNum()
                if mj == 0 or (ignore_h and n.GetSymbol() == "H"):
                    continue
                s.add(mj)
            nb[mi] = s
        return nb, sy

    r_nb, r_sy = nbrs_syms(rmol)
    p_nb, p_sy = nbrs_syms(pmol)

    def bondset(nb):
        b = set()
        for i, ns in nb.items():
            for j in ns:
                b.add((min(i, j), max(i, j)))
        return b

    forming = bondset(p_nb) - bondset(r_nb)
    breaking = bondset(r_nb) - bondset(p_nb)

    broke: dict[int, list[int]] = {}
    formed: dict[int, list[int]] = {}
    for i, j in breaking:
        broke.setdefault(i, []).append(j)
        broke.setdefault(j, []).append(i)
    for i, j in forming:
        formed.setdefault(i, []).append(j)
        formed.setdefault(j, []).append(i)

    moves: list[AtomMove] = []
    warnings: list[str] = []
    migrating = set(broke) & set(formed)
    for m in sorted(migrating):
        new_partners = formed[m]
        if len(new_partners) != 1:
            warnings.append(
                f"atom map {m} forms {len(new_partners)} new bonds "
                f"({new_partners}); v1 projects single-partner migrations only — skipped"
            )
            continue
        b = new_partners[0]
        occupied = tuple(sorted(n for n in p_nb.get(b, set()) if n != m))
        moves.append(
            AtomMove(
                moved_map=m,
                center_map=b,
                occupied_maps=occupied,
                bond_length=ideal_bond_length(p_sy.get(m, "C"), p_sy.get(b, "C")),
                moved_elem=p_sy.get(m, "C"),
                center_elem=p_sy.get(b, "C"),
                old_partner_maps=tuple(sorted(broke.get(m, []))),
            )
        )
    # Forming bonds with no migrating endpoint = unsupported pattern in v1.
    for i, j in sorted(forming):
        if i not in migrating and j not in migrating:
            warnings.append(
                f"forming bond ({i},{j}) joins two non-migrating atoms; "
                "v1 single-atom projection cannot place it — left at reference geometry"
            )
    return moves, warnings


# ---------------------------------------------------------------------------
# PDB <-> AAM map-id resolution
# ---------------------------------------------------------------------------

@dataclass
class _PdbAtom:
    line_idx: int
    name: str
    resname: str
    chain: str
    resseq: str
    elem: str
    xyz: tuple[float, float, float]


def _parse_pdb(path: Path) -> tuple[list[_PdbAtom], list[str]]:
    atoms: list[_PdbAtom] = []
    raw: list[str] = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if line.startswith(("ATOM", "HETATM")):
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                raw.append(line)
                continue
            name = line[12:16].strip()
            elem = (line[76:78].strip().upper() or name[:1].upper())
            atoms.append(
                _PdbAtom(i, name, line[17:20].strip(), line[21:22],
                         line[22:26].strip(), elem, xyz)
            )
        raw.append(line)
    return atoms, raw


def resolve_map_to_pdb(
    ref_pdb: Path,
    residue_sdf: dict[str, "object"],
    side_mapped_smiles: str,
    *,
    symmetry_strategy: str = "auto",
) -> dict[int, _PdbAtom]:
    """Resolve every AAM map id (one reaction side) to a reference PDB atom.

    ``residue_sdf`` maps a PDB residue name (e.g. ``"GPP"``, ``"SAM"``) to the
    RDKit Mol read from that fragment's SDF. The chain is:
    ``AAM map id  ->  SMILES atom idx  ->  SDF row``  (``bridge_smiles_to_sdf``)
    then ``SDF row -> PDB atom`` via a single-bond graph match of the residue's
    heavy atoms (gnina / meeko reorder atoms, so positional assumptions break).

    A cofactor-inclusive reaction side is multi-fragment (``SAM.GPP``); each
    SDF must be bridged to its *own* fragment, never to the whole side mol
    (a 46-atom combined query can never substruct-match a 19-atom SDF — the
    failure mode the earlier substrate-only test masked).
    """
    from collections import Counter

    from rdkit import Chem

    from ..aam.mapping import atom_map_to_idx, bridge_smiles_to_sdf

    pdb_atoms, _ = _parse_pdb(ref_pdb)
    side_mol = Chem.MolFromSmiles(side_mapped_smiles)
    if side_mol is None:
        raise ValueError(f"unparseable mapped SMILES side: {side_mapped_smiles!r}")
    frags = list(Chem.GetMolFrags(side_mol, asMols=True, sanitizeFrags=False))

    def heavy_formula(mol) -> Counter:
        return Counter(a.GetSymbol() for a in mol.GetAtoms()
                       if a.GetSymbol() != "H")

    out: dict[int, _PdbAtom] = {}
    used_frag_ids: set[int] = set()
    for resname, sdf_mol in residue_sdf.items():
        heavy = [a for a in pdb_atoms if a.resname == resname and a.elem != "H"]
        if not heavy:
            continue
        sdf_formula = heavy_formula(Chem.RemoveHs(sdf_mol))
        # Pick the side fragment whose heavy-atom element multiset matches this
        # SDF (unambiguous for distinct cofactor vs substrate; never bridge the
        # whole multi-fragment side).
        match_frag = None
        for idx, fr in enumerate(frags):
            if idx in used_frag_ids:
                continue
            if heavy_formula(fr) == sdf_formula:
                match_frag = (idx, fr)
                break
        if match_frag is None:
            log.warning("resolve_map_to_pdb: no side fragment matches %s SDF "
                        "(heavy formula %s)", resname, dict(sdf_formula))
            continue
        frag_idx, frag = match_frag
        used_frag_ids.add(frag_idx)
        map_to_smi = atom_map_to_idx(frag)
        try:
            smi_to_sdf = bridge_smiles_to_sdf(
                frag, sdf_mol, symmetry_strategy=symmetry_strategy
            )
        except ValueError as exc:
            log.warning("resolve_map_to_pdb: %s fragment->SDF bridge failed: %s",
                        resname, exc)
            continue
        sdf_to_pdb = _sdf_to_pdb_rows(sdf_mol, heavy)
        if sdf_to_pdb is None:
            log.warning("resolve_map_to_pdb: %s SDF->PDB graph match failed", resname)
            continue
        for mp, si in map_to_smi.items():
            sdf_row = smi_to_sdf.get(si)
            if sdf_row is None:
                continue
            pa = sdf_to_pdb.get(sdf_row)
            if pa is not None:
                out[mp] = pa
    return out


def _sdf_to_pdb_rows(sdf_mol, pdb_heavy: list[_PdbAtom]):
    """Map SDF heavy-row index -> _PdbAtom via element-only graph match."""
    from rdkit import Chem

    block = "\n".join(
        f"HETATM{i + 1:>5} {a.name:<4} LIG X   1    "
        f"{a.xyz[0]:8.3f}{a.xyz[1]:8.3f}{a.xyz[2]:8.3f}  1.00  0.00          "
        f"{a.elem:>2}"
        for i, a in enumerate(pdb_heavy)
    ) + "\nEND"
    dock_mol = Chem.MolFromPDBBlock(
        block, removeHs=False, sanitize=False, proximityBonding=True
    )
    if dock_mol is None:
        return None
    sdf_heavy = Chem.RemoveHs(sdf_mol)
    sc = Chem.RWMol(sdf_heavy)
    for b in sc.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    dc = Chem.RWMol(dock_mol)
    for b in dc.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    sdf_q, dock_h = sc.GetMol(), dc.GetMol()
    # Try sdf-as-query first; fall back to dock-as-query (proximity-bonding ring
    # perception under sanitize=False can make one direction's subgraph search
    # fail while the reverse succeeds — phase16 dock_unl_to_sdf_mapping pattern).
    matches = dock_h.GetSubstructMatches(sdf_q, uniquify=False)
    if matches:
        m = matches[0]  # m[sdf_row] = pdb_heavy index
        return {sdf_row: pdb_heavy[m[sdf_row]] for sdf_row in range(len(m))}
    rev = sdf_q.GetSubstructMatches(dock_h, uniquify=False)
    if rev:
        m = rev[0]  # m[pdb_heavy index] = sdf_row
        return {m[pdb_idx]: pdb_heavy[pdb_idx] for pdb_idx in range(len(m))}
    return None


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def project_curated(
    ref_pdb: Path,
    out_pdb: Path,
    *,
    break_bonds: list[tuple[str, str, str, str]] | None = None,
    form_bonds: list[tuple[str, str, str, str, float]] | None = None,
    drop_atoms: list[tuple[str, str]] | None = None,
    rename_atoms: list[tuple[str, str, str, str]] | None = None,
    strict: bool = False,
) -> dict:
    """Curated-mechanism R -> P projector for multi-bond reactions the
    auto-mapper / D-P3 single-group invariant cannot deterministically
    handle (KASIII Claisen + decarb, multi-step carbazole cyclisation,
    etc).

    The caller specifies the elementary heavy-atom changes per the
    literature mechanism; this function rewrites the PDB accordingly:

      break_bonds  : list of (resname1, atom1, resname2, atom2). No
                     coordinate change -- only documents what bonds the
                     downstream pre-opt / QM / MM step should NOT have
                     (CONECT records are not emitted by this projector
                     either way, so the bond list is informational).
      form_bonds   : list of (resname1, atom1, resname2, atom2, length).
                     Rigid-translate the entire residue ``resname1`` so
                     that atom1 lands ``length`` A from atom2 along the
                     current (atom1 - atom2) unit vector. Internal
                     geometry of resname1 is preserved (minimum-
                     perturbation Friedel-Crafts / Claisen / aldol-like
                     coupling). Apply form_bonds in order; later moves
                     ride the earlier translations.
      drop_atoms   : list of (resname, atom). HETATM / ATOM lines for
                     those atoms are REMOVED from the output -- they are
                     small-molecule byproducts (CO2, thiol, water, PPi)
                     that leave the complex on completion of the
                     reaction. Their absence in P is more honest than a
                     "stranded" fragment at non-bonded geometry.
      rename_atoms : list of (old_resname, atom, new_resname, new_atom).
                     Rewrites the resname / atom-name fields for the
                     listed atoms so the product complex carries the
                     final ligand identities (e.g. donor minus leaving
                     group -> new product residue PRD).

    Returns a report dict::

      {"n_form": <int>, "n_break": <int>, "n_drop": <int>,
       "n_rename": <int>, "translation_per_form": [(t.x, t.y, t.z), ...]}

    No CONECT, no Hs added, no implicit bond perception. The caller is
    responsible for asserting chemical validity of the spec (this is the
    "curated" path -- it intentionally bypasses the automatic
    chemistry-check that ``reconcile_moves_with_oracle`` provides).

    Designed to be the in-skill canonical answer when D-P3 refuses
    (multi-step / multi-fragment-byproduct reactions): the agent writes
    a spec JSON; the script applies it deterministically.
    """
    raw = Path(ref_pdb).read_text().splitlines()

    # Index atoms by (resname, atom_name) -> list of line-indices.
    # Legacy two-field selectors are accepted only when unique. Residue
    # translations use the complete PDB residue identity, never resname alone.
    by_key: dict[tuple[str, str], int] = {}
    ambiguous: set[tuple[str, str]] = set()
    for i, ln in enumerate(raw):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        res = ln[17:20].strip()
        name = ln[12:16].strip()
        key = (res, name)
        if key in by_key or ln[16:17] not in ("", " "):
            ambiguous.add(key)
        by_key[key] = i

    def resolve(res: str, name: str) -> int | None:
        if (res, name) in ambiguous:
            raise ValueError(f"ambiguous atom selection: {res}/{name}")
        return by_key.get((res, name))

    # Index ALL line-indices per residue for rigid-translate (form_bond).
    by_res: dict[tuple[str, str, str], list[int]] = {}
    residue_ids: dict[int, tuple[str, str, str]] = {}
    for i, ln in enumerate(raw):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        residue_ids[i] = (ln[21:22], ln[22:27], ln[17:20])
        by_res.setdefault(residue_ids[i], []).append(i)

    def _xyz(idx: int) -> np.ndarray:
        ln = raw[idx]
        return np.array(
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
        )

    def _set_xyz(ln: str, x: float, y: float, z: float) -> str:
        return ln[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + ln[54:]

    report: dict = {
        "n_form": 0, "n_break": len(break_bonds or []),
        "n_drop": 0, "n_rename": 0,
        "translation_per_form": [],
        "warnings": [],
        "chemical_validation": "unassessed",
    }
    new_raw = list(raw)
    targets: list[tuple[int, int, float]] = []
    for r1, a1, r2, a2 in break_bonds or []:
        if resolve(r1, a1) is None or resolve(r2, a2) is None:
            report["warnings"].append(f"break_bond: atom not found ({r1}/{a1} or {r2}/{a2})")

    # 1. Apply form_bonds (rigid translation of resname1 residues so
    #    atom1 lands at distance `length` from atom2). Sequential.
    for r1, a1, r2, a2, length in form_bonds or []:
        i1 = resolve(r1, a1)
        i2 = resolve(r2, a2)
        if i1 is None or i2 is None:
            report["warnings"].append(
                f"form_bond: atom not found "
                f"({r1}/{a1} or {r2}/{a2}); skipping"
            )
            continue
        if residue_ids[i1] == residue_ids[i2]:
            raise ValueError("intramolecular form_bond is unsupported by rigid residue translation")
        if not np.isfinite(length) or length <= 0:
            raise ValueError("form_bond distance must be finite and positive")
        # Update coords from new_raw (so a previous translation is
        # reflected before computing the next).
        ln1, ln2 = new_raw[i1], new_raw[i2]
        x1 = np.array([float(ln1[30:38]), float(ln1[38:46]), float(ln1[46:54])])
        x2 = np.array([float(ln2[30:38]), float(ln2[38:46]), float(ln2[46:54])])
        direction = x1 - x2
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            # Degenerate; pick +x as default.
            direction = np.array([1.0, 0.0, 0.0])
            norm = 1.0
        direction = direction / norm
        target_x1 = x2 + direction * length
        translation = target_x1 - x1
        # Apply translation only to the selected residue instance.
        for j in by_res[residue_ids[i1]]:
            xj = np.array([
                float(new_raw[j][30:38]),
                float(new_raw[j][38:46]),
                float(new_raw[j][46:54]),
            ])
            nx, ny, nz = xj + translation
            new_raw[j] = _set_xyz(new_raw[j], float(nx), float(ny), float(nz))
        report["translation_per_form"].append(
            tuple(float(c) for c in translation)
        )
        report["n_form"] += 1
        targets.append((i1, i2, length))

    # 2. Rename atoms (resname / atom_name rewriting on existing lines).
    for old_res, old_name, new_res, new_name in rename_atoms or []:
        i = resolve(old_res, old_name)
        if i is None:
            report["warnings"].append(
                f"rename: atom not found ({old_res}/{old_name}); skipping"
            )
            continue
        ln = new_raw[i]
        # Atom name column is [12:16], resname is [17:20].
        nm = f"{new_name:<4s}"[:4]
        rn = f"{new_res:>3s}"[:3]
        new_raw[i] = ln[:12] + nm + ln[16:17] + rn + ln[20:]
        report["n_rename"] += 1

    # 3. Drop byproduct atoms (remove lines entirely).
    drop_line_idx: set[int] = set()
    for res, name in drop_atoms or []:
        # Re-resolve after rename: by_key may be stale, so re-scan.
        matches = [i for i, ln in enumerate(new_raw)
                   if ln.startswith(("ATOM", "HETATM"))
                   and ln[17:20].strip() == res and ln[12:16].strip() == name]
        if len(matches) > 1 or (res, name) in ambiguous:
            raise ValueError(f"ambiguous atom selection: {res}/{name}")
        if matches and matches[0] not in drop_line_idx:
            drop_line_idx.add(matches[0])
            report["n_drop"] += 1
        else:
            report["warnings"].append(
                f"drop: atom not found ({res}/{name}); skipping"
            )
    if strict and report["warnings"]:
        raise ValueError("incomplete curated projection: " + "; ".join(report["warnings"]))
    for i1, i2, length in targets:
        if i1 in drop_line_idx or i2 in drop_line_idx:
            raise ValueError("form_bond distance endpoint is also dropped")
        xyz = lambda i: np.array([float(new_raw[i][s:s+8]) for s in (30, 38, 46)])
        distance = float(np.linalg.norm(xyz(i1) - xyz(i2)))
        # PDB rounds each coordinate to 0.001 A: the difference of two
        # rounded coordinates has at most sqrt(3)*0.001 A norm error.
        if not np.isclose(distance, length, rtol=0, atol=np.sqrt(3) * 0.001):
            raise ValueError(f"final form_bond distance {distance} differs from requested {length}")
    new_raw = [ln for i, ln in enumerate(new_raw)
               if i not in drop_line_idx and not ln.startswith("CONECT")]
    report["status"] = "partial_diagnostic" if report["warnings"] else "diagnostic_geometry"

    # 4. Emit.
    Path(out_pdb).write_text("\n".join(new_raw) + "\n")
    report["out_pdb"] = str(out_pdb)
    return report


def project_state(
    ref_pdb: Path,
    moves: list[AtomMove],
    map_to_pdb: dict[int, _PdbAtom],
    out_pdb: Path,
    *,
    strict: bool = False,
) -> dict:
    """Write ``out_pdb`` = ``ref_pdb`` with only the reaction-centre atoms moved.

    Topology (atom/residue records, order) is identical to ``ref_pdb`` and no
    CONECT records are emitted; only the moved atoms' coordinates differ.
    Returns diagnostic geometry, not a validated product graph. The default
    retains partial diagnostic projections; strict callers require all move
    endpoints and named neighbours to resolve before writing any output.
    """
    _, raw = _parse_pdb(ref_pdb)
    xyz_by_line: dict[int, tuple[float, float, float]] = {}
    by_line = {}  # line_idx -> xyz, from a fresh parse for centre/neighbour coords
    pa_list, _ = _parse_pdb(ref_pdb)
    for pa in pa_list:
        by_line[pa.line_idx] = pa.xyz

    required = {n for mv in moves for n in
                (mv.moved_map, mv.center_map, *mv.occupied_maps, *mv.old_partner_maps)}
    unresolved = sorted(required - map_to_pdb.keys())
    if strict and unresolved:
        raise ValueError(f"unresolved projection map ids: {unresolved}")
    if strict and len({map_to_pdb[n].line_idx for n in required}) != len(required):
        raise ValueError("projection maps are not a unique PDB atom correspondence")
    report = {"moves": [], "skipped": [], "unresolved_maps": unresolved,
              "chemical_validation": "unassessed",
              "status": "partial_diagnostic" if unresolved else "diagnostic_geometry"}
    for mv in moves:
        moved = map_to_pdb.get(mv.moved_map)
        center = map_to_pdb.get(mv.center_map)
        if moved is None or center is None:
            report["skipped"].append(
                {"moved_map": mv.moved_map, "center_map": mv.center_map,
                 "reason": "map id not resolved to a PDB atom"}
            )
            continue
        occ = [map_to_pdb[o].xyz for o in mv.occupied_maps if o in map_to_pdb]
        # A-P2: breaking-partner R-positions (those the moved atom
        # dissociates from) feed the anti-overshoot guard inside place_atom.
        # `old_partner_maps` is the AAM-map ids of atoms the moved atom
        # broke a bond with; resolve through map_to_pdb (silently skip
        # unresolved ones — guard activation is best-effort, never blocks
        # placement).
        broken_xyz = [
            np.array(map_to_pdb[o].xyz)
            for o in getattr(mv, "old_partner_maps", ())
            if o in map_to_pdb
        ]
        new_xyz = place_atom(
            np.array(center.xyz), [np.array(o) for o in occ], mv.bond_length,
            approach_xyz=np.array(by_line[moved.line_idx]),
            breaking_partner_xyzs=broken_xyz or None,
        )
        old = np.array(by_line[moved.line_idx])
        xyz_by_line[moved.line_idx] = tuple(float(c) for c in new_xyz)
        report["moves"].append({
            "moved_map": mv.moved_map, "center_map": mv.center_map,
            "atom": f"{moved.resname}/{moved.name}",
            "center": f"{center.resname}/{center.name}",
            "n_occupied": len(occ),
            "bond_length": round(mv.bond_length, 3),
            "displacement_a": round(float(np.linalg.norm(new_xyz - old)), 3),
        })

    out_lines = []
    for i, line in enumerate(raw):
        if i in xyz_by_line:
            x, y, z = xyz_by_line[i]
            out_lines.append(
                line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
            )
        else:
            out_lines.append(line if not line.startswith("CONECT") else None)
    out_lines = [ln for ln in out_lines if ln is not None]
    Path(out_pdb).write_text("\n".join(out_lines) + "\n")
    report["out_pdb"] = str(out_pdb)
    report["n_moved"] = len(report["moves"])
    return report


# ---------------------------------------------------------------------------
# Ground-truth reconciliation (the chemistry gate the ensemble vote is NOT)
# ---------------------------------------------------------------------------

@dataclass
class OracleReconciliation:
    kept: list[AtomMove]
    dropped: list[dict]          # spurious moves with the reason
    uncovered_oracle_bonds: list[tuple[str, str]]  # true forming bonds not modelled
    oracle_forming: list[tuple[str, str]]


def reconcile_moves_with_oracle(
    moves: list[AtomMove],
    map_to_pdb: dict[int, _PdbAtom],
    oracle_a_pdb: Path,
    oracle_b_pdb: Path,
) -> OracleReconciliation:
    """Keep only moves whose forming bond is a real reaction event.

    An atom-mapper (even a unanimous 3-backend ensemble) minimises graph
    edits, not chemistry: on a poly-methyl substrate it "explains" an added
    cofactor methyl by reshuffling existing methyls, fabricating a 1,2-shift
    that the QM/MM oracle does not contain. We treat the oracle's heavy-atom
    forming set (resname, canonical-name keyed, same convention as the Level1
    metric) as ground truth and drop every derived move whose forming bond is
    not in it. A true forming bond that *no* kept move reproduces is reported
    in ``uncovered_oracle_bonds`` (loudly — the projection would miss a real
    reaction step, never silently pass).
    """
    from ..validation.qmmm_oracle import (
        infer_reaction_center,
        parse_pdb,
        select_reactive_block,
    )
    from ..validation.reaction_success import _canon_name

    oa = parse_pdb(oracle_a_pdb)
    ob = parse_pdb(oracle_b_pdb)
    block = select_reactive_block(oa)
    bonds = infer_reaction_center(oa, ob, indices=block)

    def okey(atom) -> tuple[str, str]:
        return (atom.resname, _canon_name(atom.name))

    oracle_forming: set[frozenset] = set()
    for bc in bonds:
        if bc.kind == "forming":
            oracle_forming.add(
                frozenset((okey(oa.atoms[bc.atom_i]), okey(oa.atoms[bc.atom_j])))
            )

    kept: list[AtomMove] = []
    dropped: list[dict] = []
    covered: set[frozenset] = set()
    for mv in moves:
        a = map_to_pdb.get(mv.moved_map)
        b = map_to_pdb.get(mv.center_map)
        if a is None or b is None:
            dropped.append({"moved_map": mv.moved_map, "center_map": mv.center_map,
                            "reason": "move atoms unresolved to PDB"})
            continue
        pair = frozenset((okey(a), okey(b)))
        if pair in oracle_forming:
            kept.append(mv)
            covered.add(pair)
        else:
            dropped.append({
                "moved_map": mv.moved_map, "center_map": mv.center_map,
                "forming": sorted(tuple(x) for x in pair),
                "reason": "forming bond absent from QM/MM oracle reaction "
                          "centre — spurious atom-mapper artefact",
            })

    uncovered = [
        tuple(sorted(f"{r}/{n}" for r, n in fb))
        for fb in oracle_forming
        if fb not in covered
    ]
    return OracleReconciliation(
        kept=kept,
        dropped=dropped,
        uncovered_oracle_bonds=uncovered,
        oracle_forming=sorted(
            tuple(sorted(f"{r}/{n}" for r, n in fb)) for fb in oracle_forming
        ),
    )


# ---------------------------------------------------------------------------
# Canonicalise a docked ligand: generic UNL/element names -> proper resname
# + atom names. Generalises phase16 build_rp_pair RCSB rename (no per-ligand
# hard-coded dict): the name authority is a reference PDB (CCD template or
# QM/MM oracle) whose atom names transfer through an SDF graph bridge; the
# deterministic element-index scheme is the no-reference fallback.
# ---------------------------------------------------------------------------

def _fmt_atom_name(name: str, elem: str) -> str:
    """PDB cols 13-16 atom-name field (1-3 char single-element names start col 14)."""
    if len(name) <= 3 and len(elem) == 1:
        return f" {name:<3}"
    return f"{name:<4}"


def canonicalize_ligand_names(
    complex_pdb: Path,
    sdf_mol: "object",
    out_pdb: Path,
    *,
    target_resname: str,
    src_resname: str = "UNL",
    ref_pdb: Path | None = None,
    ref_resname: str | None = None,
) -> dict:
    """Rename a docked ligand residue to ``target_resname`` with proper atom
    names so (resname, name)-keyed resolve/reconcile/oracle steps work on raw
    gnina output (which emits resname ``UNL`` + element-only names).

    Name authority:
      * ``ref_pdb`` given -> transfer the reference ligand's atom names through
        an SDF single-bond graph match (``ref_resname`` ligand). Works for any
        system with a CCD/crystal/oracle template; no per-ligand dict.
      * else -> deterministic ``<elem><per-elem-index>`` in SDF heavy order.
    """
    atoms, raw = _parse_pdb(complex_pdb)
    src_heavy = [a for a in atoms if a.resname == src_resname and a.elem != "H"]
    src_h = [a for a in atoms if a.resname == src_resname and a.elem == "H"]
    if not src_heavy:
        raise ValueError(
            f"canonicalize: no heavy atoms with resname {src_resname!r} in {complex_pdb}"
        )
    sdf_to_cpx = _sdf_to_pdb_rows(sdf_mol, src_heavy)
    if sdf_to_cpx is None:
        raise ValueError("canonicalize: SDF<->docked-ligand graph match failed")

    name_by_line: dict[int, str] = {}
    if ref_pdb is not None:
        ref_atoms, _ = _parse_pdb(ref_pdb)
        rr = ref_resname or target_resname
        ref_heavy = [a for a in ref_atoms if a.resname == rr and a.elem != "H"]
        sdf_to_ref = _sdf_to_pdb_rows(sdf_mol, ref_heavy) if ref_heavy else None
        if not sdf_to_ref:
            raise ValueError(
                f"canonicalize: SDF<->reference graph match failed (ref_resname={rr!r})"
            )
        name_source = "reference"
        for row, cpx_atom in sdf_to_cpx.items():
            ref_atom = sdf_to_ref.get(row)
            if ref_atom is not None:
                name_by_line[cpx_atom.line_idx] = ref_atom.name
    else:
        name_source = "deterministic"
        from collections import Counter
        ctr: Counter = Counter()
        for row in sorted(sdf_to_cpx):
            a = sdf_to_cpx[row]
            ctr[a.elem] += 1
            name_by_line[a.line_idx] = f"{a.elem}{ctr[a.elem]}"
    # leftover H atoms (rare in gnina heavy-only output): element-index
    from collections import Counter as _C
    hc: _C = _C()
    for a in src_h:
        hc["H"] += 1
        name_by_line[a.line_idx] = f"H{hc['H']}"

    renamed = 0
    out = []
    for i, line in enumerate(raw):
        if i in name_by_line and line.startswith(("ATOM", "HETATM")):
            elem = (line[76:78].strip() or name_by_line[i][:1]).upper()
            nm = _fmt_atom_name(name_by_line[i], elem)
            line = line[:12] + nm + line[16:17] + f"{target_resname:<3}" + line[20:]
            renamed += 1
        out.append(line)
    Path(out_pdb).write_text("\n".join(out) + "\n")
    return {
        "out_pdb": str(out_pdb),
        "renamed": renamed,
        "n_src_heavy": len(src_heavy),
        "name_source": name_source,
        "unmapped": len(src_heavy) - sum(
            1 for a in src_heavy if a.line_idx in name_by_line
        ),
    }


# ---------------------------------------------------------------------------
# Robust per-residue ligand extraction from a QM/MM oracle PDB.
# sanitize=True / removeHs=True collapse on TS-distorted QM/MM geometry
# (degenerate 1-atom mol); the working recipe is sanitize=False +
# proximityBonding, then rdDetermineBonds for orders, then strip H. This is
# the generalization unlock: non-bezA systems have no curated SDF, only the
# oracle stationary-point PDBs.
# ---------------------------------------------------------------------------
# Implementation: OpenBabel 3D->SMILES per residue (fast, robust on metals /
# charged cofactors / TS-distorted geometry). rdkit DetermineBondOrders with a
# charge sweep HANGS on large charged cofactors (SAM/PLP) — TRIED_REJECTED.
# ---------------------------------------------------------------------------

_METALS = frozenset({"MG", "ZN", "FE", "MN", "CA", "NA", "K", "CU", "NI", "CO"})


def extract_ligand_from_pdb(
    pdb_path: Path,
    resname: str,
    *,
    want_smiles: bool = True,
    obabel_timeout_s: int = 25,
) -> tuple[str | None, int, str]:
    """Return ``(smiles_or_None, n_heavy, status)`` for one residue of a
    QM/MM oracle PDB.

    OpenBabel converts the residue's 3D block to SMILES (fast, handles
    charged / metal / TS-distorted ligands where rdkit DetermineBondOrders
    hangs). Single-atom metals short-circuit to their element. ``status`` is
    one of ``ok`` / ``metal`` / ``empty`` / ``timeout`` / ``no_obabel``.
    """
    import shutil
    import subprocess
    import tempfile

    lines = [
        ln for ln in Path(pdb_path).read_text().splitlines()
        if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == resname
    ]
    if not lines:
        return None, 0, "empty"
    n_heavy = sum(
        1 for ln in lines
        if (ln[76:78].strip() or ln[12:16].strip()[:1]).strip().upper() != "H"
    )
    if len(lines) == 1 or resname.upper().rstrip("0123456789+-") in _METALS:
        el = (lines[0][76:78].strip() or lines[0][12:16].strip()[:2]).strip()
        return f"[{el.capitalize()}]", n_heavy, "metal"

    obabel = shutil.which("obabel")
    if obabel is None:
        return None, n_heavy, "no_obabel"
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
        fh.write("".join(ln + "\n" for ln in lines) + "END\n")
        tmp = fh.name
    try:
        out = subprocess.run(
            [obabel, "-ipdb", tmp, "-osmi"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=obabel_timeout_s,
        )
        txt = out.stdout.decode().strip()
        smi = txt.split("\t")[0].split()[0] if txt else None
    except subprocess.TimeoutExpired:
        return None, n_heavy, "timeout"
    finally:
        Path(tmp).unlink(missing_ok=True)
    if not smi:
        return None, n_heavy, "empty"
    fixed = _obabel_smiles_to_rdkit_valid(smi)
    if fixed is None:
        return None, n_heavy, "unparseable"
    return (fixed if want_smiles else None), n_heavy, "ok"


def _obabel_smiles_to_rdkit_valid(smi: str) -> str | None:
    """Repair OpenBabel SMILES so RDKit / RXNMapper can parse it.

    OpenBabel perceives connectivity from 3D but leaves hypervalent neutral
    N/O/S (``[NH3]`` on a zwitterion amine, sulfonium S) which RDKit rejects
    ("explicit valence greater than permitted"). Parse unsanitised, assign
    the missing formal charge from the over-valence, re-sanitise, keep
    fragments with >=2 heavy atoms (drops ``[HH]`` / lone-ion salt
    artefacts). Returns a canonical RDKit SMILES or None.
    """
    from rdkit import Chem
    from rdkit.Chem import SanitizeFlags as SF

    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m, sanitizeOps=SF.SANITIZE_ALL ^ SF.SANITIZE_PROPERTIES)
    except Exception as exc:
        # Expected: the very hypervalence we are about to charge-correct can
        # trip even property-skipped sanitisation. Continue to the charge fix
        # (a still-broken mol fails the final SanitizeMol below and returns
        # None) rather than abort here.
        log.debug("pre-charge sanitize skipped (%s)", type(exc).__name__)
    for a in m.GetAtoms():
        if a.GetFormalCharge() != 0:
            continue
        s, ev = a.GetSymbol(), a.GetExplicitValence()
        if s == "N" and ev == 4:
            a.SetFormalCharge(1)
        elif s == "O" and ev == 3:
            a.SetFormalCharge(1)
        elif s == "S" and ev in (3, 5):
            a.SetFormalCharge(1)
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m)
    except Exception as exc:
        log.debug("post-charge sanitize failed (%s): unparseable ligand",
                  type(exc).__name__)
        return None
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    # E-P4: drop the `or list(frags)` empty-fallback. For an obabel output
    # that survives sanitisation but has no >=2-heavy-atom fragment (a
    # whitespace-only / sanitises-to-dummy-atom case) the fallback used
    # to return `""` which the caller stamped status="ok" — a silent-
    # success-on-empty path that fed an empty SMILES to RXNMapper. A
    # legitimate 1-heavy-atom ligand is already short-circuited upstream
    # in extract_ligand_from_pdb (metals via _METALS / len(lines)==1), so
    # returning None here is correct: it is not a reaction participant.
    keep = [
        f for f in frags
        if sum(1 for a in f.GetAtoms() if a.GetSymbol() != "H") >= 2
    ]
    if not keep:
        return None
    try:
        smi_out = ".".join(Chem.MolToSmiles(f) for f in keep)
    except Exception as exc:
        log.debug("canonical SMILES emit failed (%s)", type(exc).__name__)
        return None
    return smi_out or None


# ---------------------------------------------------------------------------
# Oracle-direct move derivation. For QM/MM oracle systems atom identity is
# preserved across R/P, so infer_reaction_center IS the ground-truth move
# set — the auto-map / RXNMapper proposer is redundant and RC3-limited
# there. This path builds AtomMoves straight from the oracle geometry,
# generalising the canonical projection to every oracle system / reaction
# type with no SMILES extraction or token limit.
# ---------------------------------------------------------------------------

def moves_from_oracle(
    oracle_a_pdb: Path,
    oracle_b_pdb: Path,
    *,
    catalytic_water_contact_aa: float | None = 3.5,
    include_h: bool = False,
    bond_aa: float = 1.8,
) -> tuple[list["AtomMove"], dict, dict]:
    """Derive projection moves directly from the QM/MM oracle (no auto-map).

    A migrating atom = one in both a breaking and a forming oracle bond; it
    is repositioned bonded to its forming partner. Returns
    ``(moves, map_to_pdb, report)``; ``map_to_pdb`` is keyed by oracle-A
    atom index and is ready to pass straight to ``project_state``.
    """
    from ..validation.qmmm_oracle import (
        infer_reaction_center,
        parse_pdb,
        select_reactive_block,
    )

    A = parse_pdb(oracle_a_pdb)
    B = parse_pdb(oracle_b_pdb)
    pa_list, _ = _parse_pdb(oracle_a_pdb)
    if len(pa_list) != len(A.atoms):
        # parser atom-sequence mismatch -> cannot index-align safely
        return [], {}, {"n_moves": 0,
                        "skipped_reason": "parser atom-count mismatch"}
    blk = select_reactive_block(
        A, catalytic_water_contact_aa=catalytic_water_contact_aa,
        include_h=include_h)
    bonds = infer_reaction_center(A, B, indices=blk,
                                  include_hydrogen=include_h)
    broke: dict[int, list[int]] = {}
    formed: dict[int, list[int]] = {}
    for bc in bonds:
        (formed if bc.kind == "forming" else broke).setdefault(
            bc.atom_i, []).append(bc.atom_j)
        (formed if bc.kind == "forming" else broke).setdefault(
            bc.atom_j, []).append(bc.atom_i)

    import numpy as _np
    bcoords = _np.array([[a.x, a.y, a.z] for a in B.atoms])
    moves: list[AtomMove] = []
    referenced: set[int] = set()
    for m in sorted(set(broke) & set(formed)):
        fp = formed[m]
        if len(fp) != 1:
            continue
        b = fp[0]
        # occupied = B-geometry neighbours of the new centre, excluding m
        bp = bcoords[b]
        occ = tuple(
            j for j in range(len(B.atoms))
            if j != b and j != m
            and float(_np.linalg.norm(bcoords[j] - bp)) <= bond_aa
        )
        em = A.atoms[m].element.strip() or "C"
        eb = A.atoms[b].element.strip() or "C"
        # A-P3: prefer the oracle-measured product forming-bond distance
        # over the covalent-radius ideal. For carbonyl-forming / acyl-
        # hydrolysis chemistry the ideal (single-bond) systematically
        # overshoots the true partial-double-bond length (VIM1 nascent
        # C-O: 1.43 ideal vs 1.34 oracle). Clamp to [0.9, 2.2] A to
        # reject TS-distorted artefacts -> fall back to ideal. The
        # heuristic auto-map path (derive_atom_moves) is unchanged.
        d_oracle = float(_np.linalg.norm(bcoords[b] - bcoords[m]))
        if 0.9 <= d_oracle <= 2.2:
            blen = d_oracle
        else:
            blen = ideal_bond_length(em, eb)
        moves.append(AtomMove(
            moved_map=m, center_map=b, occupied_maps=occ,
            bond_length=blen,
            moved_elem=em, center_elem=eb,
            old_partner_maps=tuple(sorted(broke.get(m, []))),
        ))
        referenced.update({m, b, *occ})
    map_to_pdb = {i: pa_list[i] for i in referenced if i < len(pa_list)}
    report = {
        "n_moves": len(moves),
        "moves": [
            f"{A.atoms[mv.moved_map].resname}/{A.atoms[mv.moved_map].name}"
            f"->{A.atoms[mv.center_map].resname}/{A.atoms[mv.center_map].name}"
            for mv in moves
        ],
    }
    return moves, map_to_pdb, report


# ---------------------------------------------------------------------------
# Post-dock metal-ion placement. AF3/Boltz receptors are metal-free; the
# catalytic metal (Mg/Zn/Ca, mono- or multi-nuclear) must be placed back
# before downstream QM/MM. Position is anchored on the DOCKED complex's own
# chemistry (substrate phosphate/carboxyl O + active-site donor side chains)
# — NOT a cross-structure CA-transfer (sequential-CA superposition between an
# AF3 model and a QM/MM/crystal source is unreliable: bezA mis-placed Mg by
# 20 A that way). The supplied source (template / holo / homologue /
# analogue / literature) provides only the *coordination identity* — which
# (resname, atom-name) donors and how many metals / which element — and the
# coordinates are recomputed from the docked complex (frame-correct, since
# the docked substrate is already correctly placed). No UFF / relax here:
# first-shell relaxation is the downstream pre-opt's job (EnzyRxPair scope
# = initial structure only).
# ---------------------------------------------------------------------------

_METAL_ELEMENTS = frozenset({
    "MG", "ZN", "CA", "MN", "FE", "NA", "K", "CU", "NI", "CO",
})


def _canon(name: str) -> str:
    return name.strip().replace("*", "'").upper()

_AA_RES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
    "TYR", "VAL", "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX",
    "CYM", "ASH", "GLH", "LYN", "ACE", "NME", "NHE",
})


def place_metals(
    complex_pdb: Path,
    metal_source_pdb: Path | None,
    out_pdb: Path,
    *,
    spec: list | None = None,
    shell_cutoff_aa: float = 2.8,
    cluster_tol_aa: float = 3.0,
) -> dict:
    """Append catalytic metal ion(s) to a metal-free docked complex.

    Coordination *identity* comes from one of (frame-independent):
      * ``metal_source_pdb`` — a metal-bound PDB (holo / homologue /
        analogue / QM-MM oracle); each metal's first-shell donors within
        ``shell_cutoff_aa`` are read.
      * ``spec`` — an explicit list, e.g. derived by the agent from a
        SUPPLIED reference (literature):
        ``[{"element":"MG","name":"MG","resname":"MG",
            "donor_atoms":[["GPP","O1B"],["GPP","O2A"],["ASP","OD1"]]}]``

    Position = centroid, in the docked ``complex_pdb`` frame, of the
    substrate/cofactor donors (unique resname → reliable anchor); protein
    side-chain donors only *spatially* refine within 3.5 A of that seed
    (their (resname,atom) identity is non-unique — global match mis-placed
    bezA Mg by 18 A; cross-structure CA transfer mis-placed it by 20 A —
    both forbidden). One donor set per metal (multi-nuclear). No relax
    (downstream pre-opt's job). Returns a per-metal report.
    """
    import numpy as np

    cx_atoms, cx_raw = _parse_pdb(complex_pdb)
    cx_donor: dict[tuple[str, str], list] = {}
    for a in cx_atoms:
        if a.elem.strip().upper() in ("O", "N", "S") and a.resname not in (
            "HOH", "WAT",
        ):
            cx_donor.setdefault(
                (a.resname.strip(), _canon(a.name)), []).append(np.array(a.xyz))

    # jobs = [(element, name, resname, sub_ids[(resn,canon)], n_prot_donors)]
    jobs: list[tuple] = []
    if spec is not None:
        for e in spec:
            # E-P3: validate spec entry up-front. Without these checks an
            # agent-supplied spec with a missing/typo `element` silently
            # emits HETATM with a blank 2-char element field (invalid PDB)
            # and `status="unresolved"`, and a spec with no donors silently
            # produces no anchor and falls through. Both are
            # honest-error-not-silent-pass conditions.
            el = e.get("element", "").strip().upper()
            if el not in _METAL_ELEMENTS:
                raise ValueError(
                    f"place_metals: spec entry element {el!r} not in the "
                    f"supported metal set {sorted(_METAL_ELEMENTS)}"
                )
            if not e.get("donor_atoms"):
                raise ValueError(
                    f"place_metals: spec metal {el!r} has no donor_atoms; "
                    "supply >=1 substrate/cofactor coordinating atom "
                    "(see SKILL.md `enzyrxpair-metal-placement`)"
                )
            sub, npr = [], 0
            for rn, an in e["donor_atoms"]:
                if rn.strip() in _AA_RES:
                    npr += 1
                elif rn.strip() not in ("HOH", "WAT"):
                    sub.append((rn.strip(), _canon(an)))
            jobs.append((el, e.get("name", el).strip() or el,
                         e.get("resname", el).strip() or el, sub, npr))
    else:
        if metal_source_pdb is None:
            raise ValueError("place_metals: give metal_source_pdb or spec")
        s_atoms, _ = _parse_pdb(metal_source_pdb)
        s_xyz = {i: np.array(a.xyz) for i, a in enumerate(s_atoms)}
        for i, m in enumerate(s_atoms):
            if not (m.elem.strip().upper() in _METAL_ELEMENTS
                    or m.resname.strip().upper().rstrip("0123456789+-")
                    in _METAL_ELEMENTS):
                continue
            sub, npr = [], 0
            for j, b in enumerate(s_atoms):
                if j == i or b.elem.strip().upper() not in ("O", "N", "S"):
                    continue
                if b.resname in ("HOH", "WAT"):
                    continue
                if float(np.linalg.norm(s_xyz[j] - s_xyz[i])) > shell_cutoff_aa:
                    continue
                if b.resname.strip() in _AA_RES:
                    npr += 1
                else:
                    sub.append((b.resname.strip(), _canon(b.name)))
            el = (m.elem.strip() or m.resname.strip()[:2]).upper()
            jobs.append((el, m.name.strip() or el, m.resname.strip(), sub, npr))

    if not jobs:
        Path(out_pdb).write_text("\n".join(cx_raw) + "\n")
        return {"placed": 0, "note": "no metal in source/spec", "metals": []}

    report = {"placed": 0, "metals": []}
    new_lines: list[str] = []
    serial = max((int(ln[6:11]) for ln in cx_raw
                  if ln.startswith(("ATOM", "HETATM")) and ln[6:11].strip()),
                 default=0)
    for el, nm, resn, sub_ids, n_prot in jobs:
        anchor, matched = [], []
        for key in sub_ids:
            cand = cx_donor.get(key)
            if not cand:
                continue
            ref = np.mean(anchor, axis=0) if anchor else cand[0]
            anchor.append(min(cand, key=lambda c: float(np.linalg.norm(c - ref))))
            matched.append(f"{key[0]}/{key[1]}")
        if not anchor:
            status, pos, consistency = "unresolved", None, None
        else:
            pos0 = np.mean(anchor, axis=0)
            near_prot = [
                np.array(a.xyz) for a in cx_atoms
                if a.resname.strip() in _AA_RES
                and a.elem.strip().upper() in ("O", "N", "S")
                and float(np.linalg.norm(np.array(a.xyz) - pos0)) <= 3.5
            ]
            pos = np.mean(anchor + near_prot, axis=0)
            consistency = float(np.linalg.norm(pos - pos0))
            status = "ok" if consistency <= cluster_tol_aa else "uncertain"
        serial += 1
        entry = {
            "resname": resn, "name": nm,
            "n_substrate_donors": len(sub_ids),
            "n_anchored": len(matched),
            "prot_donors_in_spec_or_shell": n_prot,
            "anchored": matched[:8],
            "substrate_vs_refined_aa": (round(consistency, 2)
                                        if consistency is not None else None),
            "status": status,
        }
        if pos is not None:
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            new_lines.append(
                f"HETATM{serial:>5} {nm:<4} {resn:<3} M{serial % 10000:>4}"
                f"    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2}"
            )
            entry["xyz"] = [round(x, 3), round(y, 3), round(z, 3)]
            report["placed"] += 1
        report["metals"].append(entry)

    out = [ln for ln in cx_raw if ln.strip() not in ("END", "ENDMDL")]
    out.extend(new_lines)
    out.append("END")
    Path(out_pdb).write_text("\n".join(out) + "\n")
    report["out_pdb"] = str(out_pdb)
    return report
