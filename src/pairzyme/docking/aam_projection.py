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
    """Use a trusted automatic mapping or fall back to a curated mapping.

    A backend is consistent when its full and fragment mappings describe the
    same correspondence. Projection requires two consistent backends or a
    curated or reference-based check.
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

        from ..aam.auto_mapper import _mapping_key

        seen: set[tuple] = set()

        def _add_candidate(rxn: str | None, src: str, mode: str,
                           extra: dict | None = None) -> None:
            if not rxn:
                return
            try:
                signature = _mapping_key(rxn)
                if signature in seen:
                    return
                seen.add(signature)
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
            if _is_intermolecular_transfer(raw):
                diagnostics.append(
                    "self-consistency UNDEFINED (intermolecular transfer): "
                    "per-fragment leg cannot represent a fragment-crossing "
                    "event — distrust here is the absence of an applicable "
                    "consistency check, NOT a positive 'inconsistent' verdict"
                )
            for pb in getattr(r, "per_backend", []) or []:
                err = (pb.get("error") if isinstance(pb, dict)
                       else getattr(pb, "error", None)) or ""
                if "RxnTooLongForRxnmapper" in err or (
                        "token" in err.lower() and "512" in err):
                    diagnostics.append(
                        "RXNMapper skipped: "
                        "reaction SMILES exceeds 512 tokens. "
                        "Check the remaining mappings against the reference or supply a curated mapping."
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
    are reported in ``warnings`` and skipped (single-atom projection).
    """
    from ..aam.bond_changes import _atom_neighbors_by_map, _read_mapped_smiles

    if ">>" not in mapped_rxn_smiles:
        raise ValueError("expected a reaction SMILES with a `>>` separator")
    react_smi, prod_smi = mapped_rxn_smiles.split(">>", 1)
    rmol = _read_mapped_smiles(react_smi.split(">")[0], ignore_h)
    pmol = _read_mapped_smiles(prod_smi, ignore_h)
    if rmol is None or pmol is None:
        raise ValueError(f"failed to parse mapped SMILES: {mapped_rxn_smiles!r}")
    r_nb, _ = _atom_neighbors_by_map(rmol, ignore_h)
    p_nb, p_sy = _atom_neighbors_by_map(pmol, ignore_h)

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
                f"({new_partners}); projection requires one new partner per moved atom"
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
    # Each forming bond needs at least one moved endpoint.
    for i, j in sorted(forming):
        if i not in migrating and j not in migrating:
            warnings.append(
                f"forming bond ({i},{j}) joins two non-migrating atoms; "
                "single-atom projection requires a migrating endpoint"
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
    icode: str = ""

    @property
    def residue_key(self) -> tuple[str, int, str]:
        return self.chain.strip(), int(self.resseq), self.icode


def _parse_pdb(path: Path) -> tuple[list[_PdbAtom], list[str]]:
    from ..validation.qmmm_oracle import _guess_element
    from ..validation.structure_io import decode_pdb_number, read_with_chain_names, require_single_model

    text, renamed = read_with_chain_names(path)
    require_single_model(text, Path(path).name)
    original = {short: full for full, short in renamed.items()}
    raw = text.splitlines()
    atoms = []
    for i, line in enumerate(raw):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            xyz = tuple(float(line[j:j + 8]) for j in (30, 38, 46))
        except ValueError:
            continue
        name = line[12:16].strip()
        atoms.append(_PdbAtom(
            i, name, line[17:20].strip(), original.get(line[21:22], line[21:22]),
            str(decode_pdb_number(line[22:26])), line[76:78].strip().upper() or _guess_element(name),
            xyz, line[26:27].strip(),
        ))
    return atoms, raw


def _residue_rows(atoms, selector: str):
    from ..validation.qmmm_oracle import parse_residue_id

    if ":" in selector:
        key = parse_residue_id(selector)
        return [a for a in atoms if a.residue_key == key]
    return [a for a in atoms if a.resname == selector]


def pair_mapped_fragments(side_mapped_smiles: str, sdfs: list, *, require_all: bool = True) -> list:
    """Assign each SDF one complete, chemically matching SMILES fragment."""
    from rdkit import Chem

    from ..aam.mapping import _molecular_matches

    mol = Chem.MolFromSmiles(side_mapped_smiles)
    if mol is None:
        raise ValueError("write a valid mapped SMILES for this reaction side")
    frags = list(Chem.GetMolFrags(mol, asMols=True))
    if require_all and len(frags) != len(sdfs):
        raise ValueError("supply one SDF for each molecule in the mapped SMILES")

    heavy_sdfs = [Chem.RemoveHs(m) for m in sdfs]
    heavy_frags = [Chem.RemoveHs(m) for m in frags]
    choices = [[j for j, frag in enumerate(heavy_frags)
                if _molecular_matches(frag, sdf, max_matches=1)] for sdf in heavy_sdfs]
    owners = {}

    def assign(i, seen):
        for j in choices[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or assign(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in reversed(range(len(sdfs))):
        if not assign(i, set()):
            raise ValueError("SDF molecules do not match the mapped SMILES elements, bonds, charges or stereochemistry")
    by_sdf = {i: frags[j] for j, i in owners.items()}
    return [by_sdf[i] for i in range(len(sdfs))]


def resolve_map_to_pdb(
    ref_pdb: Path,
    residue_sdf: dict[str, "object"],
    side_mapped_smiles: str,
    *,
    symmetry_strategy: str = "auto",
) -> dict[int, _PdbAtom]:
    """Resolve mapped SMILES atoms to PDB atoms through their SDF graphs."""
    from ..aam.mapping import atom_map_to_idx, bridge_smiles_to_sdf

    pdb_atoms, _ = _parse_pdb(ref_pdb)
    frags = pair_mapped_fragments(side_mapped_smiles, list(residue_sdf.values()), require_all=False)
    out = {}
    for (selector, sdf_mol), frag in zip(residue_sdf.items(), frags):
        heavy = [a for a in _residue_rows(pdb_atoms, selector) if a.elem not in {"H", "D", "T"}]
        if len({a.residue_key for a in heavy}) > 1:
            raise ValueError(f"residue {selector} occurs more than once; use CHAIN:RESSEQ with the insertion code")
        if not heavy:
            continue
        smi_to_sdf = bridge_smiles_to_sdf(frag, sdf_mol, symmetry_strategy=symmetry_strategy)
        sdf_to_pdb = _sdf_to_pdb_rows(sdf_mol, heavy)
        if sdf_to_pdb is None:
            log.warning("resolve_map_to_pdb: %s SDF does not match the PDB atoms", selector)
            continue
        for map_id, idx in atom_map_to_idx(frag).items():
            pa = sdf_to_pdb.get(smi_to_sdf.get(idx))
            if pa is not None:
                out[map_id] = pa
    return out


def _sdf_to_pdb_rows(sdf_mol, pdb_heavy: list[_PdbAtom]):
    """Map SDF heavy-row index -> _PdbAtom via element-only graph match."""
    from rdkit import Chem

    from ..aam.mapping import _heavy_view_with_orig_idx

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
    tagged = _heavy_view_with_orig_idx(sdf_mol)
    removal = Chem.RemoveHsParameters()
    removal.removeIsotopes = True
    sdf_heavy = Chem.RemoveHs(tagged, removal)
    sc = Chem.RWMol(sdf_heavy)
    for b in sc.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    dc = Chem.RWMol(dock_mol)
    for b in dc.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    sdf_q, dock_h = sc.GetMol(), dc.GetMol()
    # Try sdf-as-query first; fall back to dock-as-query (proximity-bonding ring
    # perception under sanitize=False can make one direction's subgraph search
    # fail while the reverse succeeds).
    rows = [a.GetIntProp("orig_idx") for a in sdf_heavy.GetAtoms()]
    if len(rows) != len(pdb_heavy):
        return None
    matches = dock_h.GetSubstructMatches(sdf_q, uniquify=False)
    if matches:
        m = matches[0]  # m[sdf_row] = pdb_heavy index
        return {rows[i]: pdb_heavy[j] for i, j in enumerate(m)}
    rev = sdf_q.GetSubstructMatches(dock_h, uniquify=False)
    if rev:
        m = rev[0]  # m[pdb_heavy index] = sdf_row
        return {rows[i]: pdb_heavy[j] for j, i in enumerate(m)}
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
    """Translate residues, drop or rename atoms and update PDB connection records."""
    from dataclasses import replace

    atoms, raw = _parse_pdb(ref_pdb)

    def resolve(res: str, name: str, option: str, rows=atoms) -> int | None:
        matches = [a for a in _residue_rows(rows, res) if a.name == name]
        if len(matches) > 1 or (matches and raw[matches[0].line_idx][16:17].strip()):
            raise ValueError(f"{option}: ambiguous atom selection {res}/{name}; use a unique CHAIN:RESSEQ/ATOM")
        return matches[0].line_idx if matches else None

    by_res = {}
    residue_ids = {}
    for atom in atoms:
        residue_ids[atom.line_idx] = atom.residue_key
        by_res.setdefault(atom.residue_key, []).append(atom.line_idx)

    def xyz(line):
        return np.array([float(line[i:i + 8]) for i in (30, 38, 46)])

    def set_xyz(line, coords):
        return line[:30] + "".join(f"{v:8.3f}" for v in coords) + line[54:]

    report: dict = {
        "n_form": 0, "n_break": len(break_bonds or []),
        "n_drop": 0, "n_rename": 0,
        "translation_per_form": [],
        "warnings": [],
        "chemical_validation": "unassessed",
    }
    new_raw = list(raw)
    targets: list[tuple[int, int, float]] = []
    broken = set()
    for r1, a1, r2, a2 in break_bonds or []:
        i1, i2 = resolve(r1, a1, "break_bonds"), resolve(r2, a2, "break_bonds")
        if i1 is None or i2 is None:
            report["warnings"].append(f"break_bonds: use existing CHAIN:RESSEQ/ATOM ({r1}/{a1}, {r2}/{a2})")
        else:
            broken.add(frozenset((i1, i2)))

    # 1. Apply form_bonds (rigid translation of resname1 residues so
    #    atom1 lands at distance `length` from atom2). Sequential.
    for r1, a1, r2, a2, length in form_bonds or []:
        i1 = resolve(r1, a1, "form_bonds")
        i2 = resolve(r2, a2, "form_bonds")
        if i1 is None or i2 is None:
            report["warnings"].append(
                f"form_bonds: use existing CHAIN:RESSEQ/ATOM "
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
        x1, x2 = xyz(ln1), xyz(ln2)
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
            new_raw[j] = set_xyz(new_raw[j], xyz(new_raw[j]) + translation)
        report["translation_per_form"].append(
            tuple(float(c) for c in translation)
        )
        report["n_form"] += 1
        targets.append((i1, i2, length))

    # 2. Rename atoms (resname / atom_name rewriting on existing lines).
    for old_res, old_name, new_res, new_name in rename_atoms or []:
        i = resolve(old_res, old_name, "rename_atoms")
        if i is None:
            report["warnings"].append(
                f"rename_atoms: use an existing CHAIN:RESSEQ/ATOM ({old_res}/{old_name})"
            )
            continue
        ln = new_raw[i]
        # Atom name column is [12:16], resname is [17:20].
        if not (0 < len(new_name) <= 4 and 0 < len(new_res) <= 3):
            raise ValueError("rename_atoms: use at most four characters for the atom and three for the residue name")
        nm = _fmt_atom_name(new_name, ln[76:78].strip())
        rn = f"{new_res:>3s}"
        new_raw[i] = ln[:12] + nm + ln[16:17] + rn + ln[20:]
        report["n_rename"] += 1

    renamed = [replace(a, resname=new_raw[a.line_idx][17:20].strip(),
                       name=new_raw[a.line_idx][12:16].strip()) for a in atoms]
    drop_line_idx: set[int] = set()
    for res, name in drop_atoms or []:
        i = resolve(res, name, "drop_atoms", renamed)
        if i is not None:
            drop_line_idx.add(i)
        else:
            report["warnings"].append(f"drop_atoms: use an existing CHAIN:RESSEQ/ATOM ({res}/{name})")
    report["n_drop"] = len(drop_line_idx)
    for i1, i2, length in targets:
        if i1 in drop_line_idx or i2 in drop_line_idx:
            raise ValueError("form_bonds: keep both distance endpoints in the output")
        distance = float(np.linalg.norm(xyz(new_raw[i1]) - xyz(new_raw[i2])))
        if not np.isclose(distance, length, rtol=0, atol=np.sqrt(3) * 0.001):
            raise ValueError(f"final form_bond distance {distance} differs from requested {length}")
    if strict and report["warnings"]:
        raise ValueError("incomplete curated projection: " + "; ".join(report["warnings"]))
    new_raw = _update_connections(raw, new_raw, drop_line_idx, broken)
    report["status"] = "partial_diagnostic" if report["warnings"] else "diagnostic_geometry"

    # 4. Emit.
    Path(out_pdb).write_text("\n".join(new_raw) + "\n")
    report["out_pdb"] = str(out_pdb)
    return report


def _update_connections(raw, updated, dropped, broken):
    """Keep surviving connections and rewrite atom identities after a rename."""
    def key(field):
        return field[:4].strip(), field[4:5], field[5:8].strip(), field.ljust(15)[9:15]

    atoms = {key(line[12:27]): i for i, line in enumerate(raw)
             if line.startswith(("ATOM", "HETATM"))}
    serials = {raw[i][6:11]: i for i in atoms.values()}

    def keep(a, b):
        return a not in dropped and b not in dropped and frozenset((a, b)) not in broken

    result = []
    for i, line in enumerate(updated):
        if i in dropped:
            continue
        if line.startswith("CONECT"):
            source = serials.get(line[6:11])
            neighbors = [line[j:j + 5] for j in range(11, len(line), 5)
                         if line[j:j + 5].strip() and keep(source, serials.get(line[j:j + 5]))]
            if neighbors:
                result.append(line[:11] + "".join(neighbors))
            continue
        if line.startswith("LINK"):
            a, b = line[12:27], line[42:57]
        elif line.startswith("SSBOND"):
            a = " SG  " + line[11:14] + " " + line[15:16] + line[17:22]
            b = " SG  " + line[25:28] + " " + line[29:30] + line[31:36]
        else:
            result.append(line)
            continue
        j, k = atoms.get(key(a)), atoms.get(key(b))
        if not keep(j, k):
            continue
        new_a = updated[j][12:27] if j is not None else a
        new_b = updated[k][12:27] if k is not None else b
        if key(new_a) == key(a) and key(new_b) == key(b):
            result.append(line)
        elif line.startswith("SSBOND") and key(new_a)[0] == key(new_b)[0] == "SG":
            result.append(line[:11] + new_a[5:8] + line[14:25] + new_b[5:8] + line[28:])
        else:
            result.append("LINK        " + new_a + " " * 15 + new_b + "  " + line[59:])
    return result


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
    atoms, raw = _parse_pdb(ref_pdb)
    xyz_by_line: dict[int, np.ndarray] = {}
    by_line = {a.line_idx: np.array(a.xyz) for a in atoms}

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
    moves_by_atom = {move.moved_map: move for move in moves}
    valid = {}
    for mv in moves:
        moved = map_to_pdb.get(mv.moved_map)
        center = map_to_pdb.get(mv.center_map)
        if moved is None or center is None:
            report["skipped"].append(
                {"moved_map": mv.moved_map, "center_map": mv.center_map,
                 "reason": "map id not resolved to a PDB atom"}
            )
            continue
        valid[mv.moved_map, mv.center_map] = mv
        reverse = moves_by_atom.get(mv.center_map)
        if reverse is not None and reverse.center_map == mv.moved_map:
            if moved.line_idx in xyz_by_line:
                continue
            # Place the pair together around its original midpoint.
            delta = by_line[moved.line_idx] - by_line[center.line_idx]
            norm = np.linalg.norm(delta)
            axis = delta / norm if norm else np.array([1.0, 0.0, 0.0])
            midpoint = (by_line[moved.line_idx] + by_line[center.line_idx]) / 2
            xyz_by_line[moved.line_idx] = midpoint + axis * mv.bond_length / 2
            xyz_by_line[center.line_idx] = midpoint - axis * mv.bond_length / 2
        else:
            occ = [by_line[map_to_pdb[o].line_idx] for o in mv.occupied_maps if o in map_to_pdb]
            broken = [by_line[map_to_pdb[o].line_idx] for o in mv.old_partner_maps if o in map_to_pdb]
            xyz_by_line[moved.line_idx] = place_atom(
                xyz_by_line.get(center.line_idx, by_line[center.line_idx]), occ, mv.bond_length,
                approach_xyz=by_line[moved.line_idx], breaking_partner_xyzs=broken or None,
            )

    out_lines = []
    for i, line in enumerate(raw):
        if i in xyz_by_line:
            x, y, z = xyz_by_line[i]
            out_lines.append(
                line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
            )
        else:
            out_lines.append(line if not line.startswith("CONECT") else None)
    warnings = []
    for (m, c), move in valid.items():
        moved, center = map_to_pdb[m], map_to_pdb[c]
        # Read the emitted coordinate fields to include PDB rounding.
        def point(atom):
            line = out_lines[atom.line_idx]
            return np.array([float(line[i:i + 8]) for i in (30, 38, 46)])

        final_xyz = point(moved)
        distance = float(np.linalg.norm(final_xyz - point(center)))
        if not np.isfinite(distance) or abs(distance - move.bond_length) > 0.1:
            warnings.append(f"forming bond {m}-{c}: expected {move.bond_length:.3f} A, got {distance:.3f} A")
        report["moves"].append({
            "moved_map": m, "center_map": c,
            "atom": f"{moved.resname}/{moved.name}", "center": f"{center.resname}/{center.name}",
            "n_occupied": sum(o in map_to_pdb for o in move.occupied_maps),
            "bond_length": round(move.bond_length, 3), "final_distance_a": round(distance, 3),
            "displacement_a": round(float(np.linalg.norm(final_xyz - by_line[moved.line_idx])), 3),
        })
    if warnings:
        if strict:
            raise ValueError("; ".join(warnings))
        report.update(status="partial_diagnostic", warnings=warnings)
        for warning in warnings:
            log.warning("%s", warning)

    Path(out_pdb).write_text("\n".join(line for line in out_lines if line is not None) + "\n")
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
# Open Babel assigns bonds for multi-atom residues from their coordinates.

_ION_CHARGES = {
    **dict.fromkeys(("LI", "NA", "K", "RB", "CS", "AG"), 1),
    **dict.fromkeys(("BE", "MG", "CA", "SR", "BA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG"), 2),
    **dict.fromkeys(("AL", "GA"), 3),
    **dict.fromkeys(("F", "CL", "BR", "I"), -1),
}


def extract_ligand_from_pdb(
    pdb_path: Path,
    resname: str,
    *,
    want_smiles: bool = True,
    obabel_timeout_s: int = 25,
) -> tuple[str | None, int, str]:
    """Extract SMILES and a heavy-atom count from one residue."""
    import re
    import shutil
    import subprocess
    import tempfile

    import gemmi

    from ..validation.qmmm_oracle import WATER_RESNAMES

    atoms, raw = _parse_pdb(pdb_path)
    rows = _residue_rows(atoms, resname)
    if not rows:
        return None, 0, "empty"
    if len({a.residue_key for a in rows}) > 1:
        raise ValueError(f"residue {resname} occurs more than once; use CHAIN:RESSEQ")
    lines = [raw[a.line_idx] for a in rows]
    n_heavy = sum(a.elem not in {"H", "D", "T"} for a in rows)
    if len(rows) == 1:
        atom = rows[0]
        if atom.elem == "O" and atom.resname in WATER_RESNAMES:
            return ("O" if want_smiles else None), n_heavy, "ok"
        el = atom.elem
        res = atom.resname.upper()
        ion_name = res.rstrip("0123456789+-")
        if not lines[0][76:78].strip() and ion_name in _ION_CHARGES:
            el = ion_name
        field = lines[0][78:80].strip()
        if field:
            if not re.fullmatch(r"[0-9][+-]", field):
                raise ValueError("write the formal charge in PDB columns 79–80, such as 2+")
            charge = int(field[0]) * (1 if field[1] == "+" else -1)
        elif res.startswith(el) and re.fullmatch(r"[0-9][+-]", res[len(el):]):
            charge = int(res[len(el)]) * (1 if res[-1] == "+" else -1)
        elif ion_name == el:
            charge = _ION_CHARGES.get(el, 0)
        else:
            charge = 0
        suffix = f"{charge:+d}" if charge else ""
        isotope = {"D": "2", "T": "3"}.get(el, "")
        symbol = "H" if isotope else el.capitalize()
        status = "metal" if gemmi.Element(el).is_metal else "ok"
        return (f"[{isotope}{symbol}{suffix}]" if want_smiles else None), n_heavy, status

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
    # in extract_ligand_from_pdb, so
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
# Place metals from donor coordinates in the docked complex.

def _canon(name: str) -> str:
    return name.strip().replace("*", "'").upper()

def place_metals(
    complex_pdb: Path,
    metal_source_pdb: Path | None,
    out_pdb: Path,
    *,
    spec: list | None = None,
    shell_cutoff_aa: float = 2.8,
    cluster_tol_aa: float = 3.0,
) -> dict:
    """Position each metal at the centroid of its specified or inferred donors."""
    import gemmi

    from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES
    from ..validation.structure_io import decode_pdb_number, encode_pdb_number

    cx_atoms, cx_raw = _parse_pdb(complex_pdb)
    cx_donor: dict[tuple[str, str], list] = {}
    for a in cx_atoms:
        if a.elem.strip().upper() in ("O", "N", "S") and a.resname not in WATER_RESNAMES:
            cx_donor.setdefault(
                (a.resname.strip(), _canon(a.name)), []).append(np.array(a.xyz))

    jobs = []
    if spec is not None:
        for entry in spec:
            el = entry.get("element", "").strip().upper()
            if not gemmi.Element(el).is_metal or gemmi.Element(el).name.upper() != el:
                raise ValueError("--metal-spec: element must be a symbol from the supported metal set")
            if not entry.get("donor_atoms"):
                raise ValueError("--metal-spec: no donor_atoms; give [[CHAIN:RESSEQ, ATOM], ...]")
            donors = {}
            for res, name in entry["donor_atoms"]:
                matches = [a for a in _residue_rows(cx_atoms, res.strip()) if _canon(a.name) == _canon(name)]
                if len(matches) != 1:
                    raise ValueError(
                        f"--metal-spec donor_atoms: {res}/{name} has {len(matches)} matches; "
                        "use an existing CHAIN:RESSEQ and atom name"
                    )
                atom = matches[0]
                if atom.line_idx in donors:
                    raise ValueError(f"--metal-spec donor_atoms: list {res}/{name} only once")
                donors[atom.line_idx] = atom
            name = entry.get("name", el).strip() or el
            resname = entry.get("resname", el).strip() or el
            if len(name) > 4 or len(resname) > 3:
                raise ValueError("--metal-spec: use at most four characters for name and three for resname")
            jobs.append((el, name, resname, list(donors.values()), 0))
    else:
        if metal_source_pdb is None:
            raise ValueError("place_metals: give metal_source_pdb or spec")
        s_atoms, _ = _parse_pdb(metal_source_pdb)
        s_xyz = {i: np.array(a.xyz) for i, a in enumerate(s_atoms)}
        for i, m in enumerate(s_atoms):
            if not gemmi.Element(m.elem).is_metal:
                continue
            sub, npr = [], 0
            for j, b in enumerate(s_atoms):
                if j == i or b.elem.strip().upper() not in ("O", "N", "S"):
                    continue
                if b.resname in WATER_RESNAMES:
                    continue
                if float(np.linalg.norm(s_xyz[j] - s_xyz[i])) > shell_cutoff_aa:
                    continue
                if b.resname.strip() in STANDARD_AMINO_ACIDS:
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
    serial = max((decode_pdb_number(cx_raw[a.line_idx][6:11]) for a in cx_atoms), default=0)

    occupied = {a.residue_key for a in cx_atoms}
    residue_number = 1
    for el, nm, resn, sub_ids, n_prot in jobs:
        if spec is not None:
            anchor = [np.array(a.xyz) for a in sub_ids]
            matched = [f"{a.chain.strip()}:{a.resseq}{a.icode}/{a.name}" for a in sub_ids]
            n_prot = sum(a.resname in STANDARD_AMINO_ACIDS for a in sub_ids)
            n_substrate = len(anchor) - n_prot
            status, pos, consistency = "ok", np.mean(anchor, axis=0), 0.0
        else:
            n_substrate = len(sub_ids)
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
                    if a.resname in STANDARD_AMINO_ACIDS
                    and a.elem in ("O", "N", "S")
                    and float(np.linalg.norm(np.array(a.xyz) - pos0)) <= 3.5
                ]
                pos = np.mean(anchor + near_prot, axis=0)
                consistency = float(np.linalg.norm(pos - pos0))
                status = "ok" if consistency <= cluster_tol_aa else "uncertain"
        serial += 1
        entry = {
            "resname": resn, "name": nm,
            "n_substrate_donors": n_substrate,
            "n_anchored": len(matched),
            "prot_donors_in_spec_or_shell": n_prot,
            "anchored": matched[:8],
            "substrate_vs_refined_aa": (round(consistency, 2)
                                        if consistency is not None else None),
            "status": status,
        }
        if pos is not None:
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            while ("M", residue_number, "") in occupied:
                residue_number += 1
            new_lines.append(
                f"HETATM{encode_pdb_number(serial, 5)} {nm:<4} {resn:<3} M{encode_pdb_number(residue_number, 4)}"
                f"    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2}"
            )
            residue_number += 1
            entry["xyz"] = [round(x, 3), round(y, 3), round(z, 3)]
            report["placed"] += 1
        report["metals"].append(entry)

    out = [ln for ln in cx_raw if ln.strip() not in ("END", "ENDMDL")]
    out.extend(new_lines)
    out.append("END")
    Path(out_pdb).write_text("\n".join(out) + "\n")
    report["out_pdb"] = str(out_pdb)
    return report
