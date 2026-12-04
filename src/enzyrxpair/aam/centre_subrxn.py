"""D-P1: reaction-centre coupled sub-SMILES.

`_split_per_fragment_pairs` (auto_mapper.py) destroys intermolecular
group-transfer reactions: the per-fragment leg sees only one half of the
donor/acceptor coupling and either (a) fabricates a topology that the
multi leg never agrees with (-> self-inconsistent backend) or
(b) hits the RXNMapper 512-token cap when both halves of a big-cofactor
pair are forced into one string.

This module provides an alternative compaction: for each matched
(R_frag, P_frag) pair compute a heavy-atom MCS, keep only the fragments
that have unmapped (reacting) atoms, and within those keep atoms within
`radius` bonds of any unmapped atom. The cross-fragment "." is preserved
so donor and acceptor stay in ONE coupled reaction string -- compact
enough to fit RXNMapper's tokeniser, complete enough that the migrating
atom is in scope on both sides.

The function is candidate-only: wire as an opt-in 4th pseudo-backend in
``map_reaction_auto(mappers=(...,"centre"))`` so the existing 3-backend
vote / `_flow_signature` / `n_backends_consistent` / `select_reaction_moves`
distrust gate stay byte-identical when not opted in. bezA / COMT / VIM1
validated paths are unaffected by import alone.
"""

from __future__ import annotations

import logging
from collections import Counter

log = logging.getLogger(__name__)


def reaction_centre_subrxn(
    reaction_smiles: str, *, radius: int = 3
) -> str | None:
    """Compact a multi-fragment reaction SMILES to just the reaction-centre
    neighbourhood while keeping donor and acceptor in one coupled string.

    Returns
    -------
    str | None
        ``"Rsub>>Psub"`` where each side preserves the cross-fragment "."
        boundary, or None on any of:
          - malformed input (no '>>', unparseable side)
          - no fragment pair has a non-empty reacting subset
          - kept heavy-atom multiset mismatch (cannot guarantee mass
            balance on the kept subgraph)
          - bond-collection failure (e.g. isolated kept atom with no
            internal bonds in the frag)

    Notes
    -----
    - Heavy-atom only (Hs are dropped per the MCS pairing convention).
    - The fragment pairing reuses `mcs_mapper._pair_fragments` for
      identity with the deterministic MCS backend.
    - `radius` measures bond-distance from any unmapped atom; default 3
      captures the donor + the migrating atom + the leaving partner for
      a typical methyl- / acyl- / prenyl-transfer.
    """
    if ">>" not in reaction_smiles:
        return None

    from rdkit import Chem

    r_smi, p_smi = reaction_smiles.split(">>", 1)
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        return None
    # Heavy-only to match _pair_fragments convention.
    r_mol = Chem.RemoveHs(r_mol)
    p_mol = Chem.RemoveHs(p_mol)
    if r_mol.GetNumAtoms() == 0 or p_mol.GetNumAtoms() == 0:
        return None

    r_frag_idx = list(Chem.GetMolFrags(r_mol))
    p_frag_idx = list(Chem.GetMolFrags(p_mol))
    r_frag_mols = list(Chem.GetMolFrags(r_mol, asMols=True))
    p_frag_mols = list(Chem.GetMolFrags(p_mol, asMols=True))

    from .mcs_mapper import _pair_fragments
    pairs = _pair_fragments(
        list(zip(r_frag_idx, r_frag_mols)),
        list(zip(p_frag_idx, p_frag_mols)),
    )
    if not pairs:
        return None

    # Collect kept atom indices in the ORIGINAL r_mol / p_mol indexing.
    # For each paired (R_frag, P_frag), seed the kept set with unmapped
    # atoms on each side, expand by `radius` bond-neighbourhood, THEN
    # close under the MCS pairing -- for every MCS atom kept on one
    # side, keep its counterpart on the other side, so the kept subset
    # is mass-balanced (the migrating-group heavy multiset matches on
    # both sides by construction).
    keep_r_by_frag: list[set[int]] = []
    keep_p_by_frag: list[set[int]] = []
    for ri, pi, r_orig_indices, p_orig_indices, smarts, n_mcs in pairs:
        rf = r_frag_mols[ri]
        pf = p_frag_mols[pi]
        pat = Chem.MolFromSmarts(smarts) if smarts else None
        if pat is None:
            return None
        r_match_local = list(rf.GetSubstructMatch(pat))
        p_match_local = list(pf.GetSubstructMatch(pat))
        # MCS pairing maps in this frag's local indexing.
        r2p_local = dict(zip(r_match_local, p_match_local))
        p2r_local = dict(zip(p_match_local, r_match_local))
        r_unmapped_local = [
            i for i in range(rf.GetNumAtoms()) if i not in r_match_local
        ]
        p_unmapped_local = [
            i for i in range(pf.GetNumAtoms()) if i not in p_match_local
        ]
        if not r_unmapped_local and not p_unmapped_local:
            # Spectator fragment pair (no reaction-centre atom on either
            # side) -> drop it from the compacted output.
            continue
        r_keep = _neighbourhood_atoms(rf, r_unmapped_local, radius)
        p_keep = _neighbourhood_atoms(pf, p_unmapped_local, radius)
        # Aromatic-ring closure: if any kept atom sits in an aromatic
        # ring, keep the entire ring. A partially-included aromatic ring
        # produces "non-ring atom marked aromatic" SMILES that does not
        # round-trip -- the compacted output would be syntactically
        # broken even when mass-balanced.
        r_keep = _close_aromatic_rings(rf, r_keep)
        p_keep = _close_aromatic_rings(pf, p_keep)
        # Close under MCS pairing so every kept MCS atom on one side has
        # its counterpart kept on the other -- preserves mass balance
        # (each transferred-group heavy atom has a counterpart on the
        # other side via MCS). Multiple sweeps to converge after the
        # aromatic closure may have added new MCS atoms.
        for _ in range(3):
            grew = False
            for ra in list(r_keep):
                if ra in r2p_local and r2p_local[ra] not in p_keep:
                    p_keep.add(r2p_local[ra])
                    grew = True
            for pa in list(p_keep):
                if pa in p2r_local and p2r_local[pa] not in r_keep:
                    r_keep.add(p2r_local[pa])
                    grew = True
            # Aromatic re-closure after MCS pairing may have brought new
            # ring atoms in.
            r_keep_new = _close_aromatic_rings(rf, r_keep)
            p_keep_new = _close_aromatic_rings(pf, p_keep)
            grew = grew or (r_keep_new != r_keep) or (p_keep_new != p_keep)
            r_keep, p_keep = r_keep_new, p_keep_new
            if not grew:
                break
        # Translate to ORIGINAL r_mol / p_mol indices.
        keep_r_by_frag.append({r_orig_indices[i] for i in r_keep})
        keep_p_by_frag.append({p_orig_indices[i] for i in p_keep})

    if not keep_r_by_frag or not keep_p_by_frag:
        return None

    # Mass-balance check on the kept heavy-atom multiset. The kept
    # subgraph is a sub-reaction; if its heavy-atom counts differ we
    # cannot guarantee a faithful "mini reaction" for the downstream
    # mapper (the missing atoms would create a fake imbalance the
    # mapper has to invent atoms to reconcile).
    r_kept_total = {i for s in keep_r_by_frag for i in s}
    p_kept_total = {i for s in keep_p_by_frag for i in s}
    r_formula = Counter(
        r_mol.GetAtomWithIdx(i).GetSymbol() for i in r_kept_total
    )
    p_formula = Counter(
        p_mol.GetAtomWithIdx(i).GetSymbol() for i in p_kept_total
    )
    if r_formula != p_formula:
        log.debug(
            "centre_subrxn: kept heavy multiset mismatch r=%s p=%s; refusing",
            dict(r_formula), dict(p_formula),
        )
        return None

    # Build the side SMILES one frag at a time so the "." boundaries are
    # preserved (`PathToSubmol` collapses a multi-frag set into one Mol,
    # but keeps the disconnected components -- and `MolToSmiles` then
    # renders them with ".").
    r_sub = _submol_from_atoms(r_mol, r_kept_total)
    p_sub = _submol_from_atoms(p_mol, p_kept_total)
    if r_sub is None or p_sub is None:
        return None

    try:
        r_str = Chem.MolToSmiles(r_sub)
        p_str = Chem.MolToSmiles(p_sub)
    except Exception as exc:  # noqa: BLE001
        log.debug("centre_subrxn: SMILES emit failed (%s)", type(exc).__name__)
        return None
    if not r_str or not p_str:
        return None
    # Round-trip validation: the compacted SMILES must be RDKit-parseable
    # on its own. Partially-cut aromatic rings (atoms-in-ring but ring
    # incomplete) produce "non-ring atom marked aromatic" output that
    # SMILES-emits but does not parse back -- refuse such cases so the
    # downstream mapper never sees broken input. The aromatic-ring
    # closure above should make this rare, but it is a defensive rail.
    if Chem.MolFromSmiles(r_str) is None or Chem.MolFromSmiles(p_str) is None:
        log.debug(
            "centre_subrxn: compacted SMILES does not round-trip "
            "(broken aromaticity after pruning); refusing"
        )
        return None
    return f"{r_str}>>{p_str}"


def _neighbourhood_atoms(
    frag_mol, seed_local_indices: list[int], radius: int
) -> set[int]:
    """Atoms within `radius` bonds of any seed atom, in the frag's local
    indexing. Always includes the seeds themselves.

    Note: `Chem.FindAtomEnvironmentOfRadiusN(mol, N, root)` returns
    bonds at EXACTLY radius N (not within), so we accumulate radii
    1..N to get the full within-N-hop bond set.
    """
    from rdkit import Chem

    out: set[int] = set(seed_local_indices)
    for a in seed_local_indices:
        for r in range(1, radius + 1):
            try:
                bond_ids = Chem.FindAtomEnvironmentOfRadiusN(
                    frag_mol, r, a
                )
            except Exception:  # noqa: BLE001
                continue
            for bid in bond_ids:
                bond = frag_mol.GetBondWithIdx(bid)
                out.add(bond.GetBeginAtomIdx())
                out.add(bond.GetEndAtomIdx())
    return out


def _close_aromatic_rings(mol, atom_indices: set[int]) -> set[int]:
    """Expand `atom_indices` to include every atom of any aromatic ring
    that has at least one kept atom. Without this closure a partial
    aromatic ring (e.g. 3 of a 6-membered phenyl) emits "non-ring atom
    marked aromatic" SMILES that does not round-trip."""
    if not atom_indices:
        return atom_indices
    out = set(atom_indices)
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        # Aromatic ring = all atoms aromatic.
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        if any(i in out for i in ring):
            out.update(ring)
    return out


def _submol_from_atoms(mol, atom_indices: set[int]):
    """Build a submol from the given atom indices, preserving every
    internal bond. Returns None if the result would be empty.

    Uses ``RWMol`` surgery rather than ``PathToSubmol`` because the
    latter takes BOND ids and silently drops isolated atoms (we want
    every kept atom in the output, even those that became isolated when
    their neighbours were pruned -- they encode an atom-count signal the
    downstream mapper uses).
    """
    if not atom_indices:
        return None
    from rdkit import Chem

    rw = Chem.RWMol(mol)
    # Remove atoms NOT in the kept set, in descending index order so
    # subsequent removals do not invalidate prior indices.
    drop = sorted(
        [i for i in range(mol.GetNumAtoms()) if i not in atom_indices],
        reverse=True,
    )
    for i in drop:
        rw.RemoveAtom(i)
    if rw.GetNumAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(rw)
    except Exception:  # noqa: BLE001
        # Fallback for partially-pruned valences; rdkit can render a
        # non-sanitised mol to SMILES (the downstream mapper handles
        # the parse). Skip sanitisation rather than dropping the result.
        pass
    return rw
