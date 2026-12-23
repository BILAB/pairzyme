"""Compact a reaction to the neighbourhood of its changing atoms."""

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
    pairs_by_atom: dict[int, int] = {}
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
        pairs_by_atom.update((r_orig_indices[i], p_orig_indices[j]) for i, j in r2p_local.items())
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
        (r_mol.GetAtomWithIdx(i).GetAtomicNum(), r_mol.GetAtomWithIdx(i).GetIsotope()) for i in r_kept_total
    )
    p_formula = Counter(
        (p_mol.GetAtomWithIdx(i).GetAtomicNum(), p_mol.GetAtomWithIdx(i).GetIsotope()) for i in p_kept_total
    )
    if r_formula != p_formula:
        log.debug(
            "centre_subrxn: kept heavy multiset mismatch r=%s p=%s; refusing",
            dict(r_formula), dict(p_formula),
        )
        return None

    r_caps = _cut_bond_orders(r_mol, r_kept_total)
    p_caps = _cut_bond_orders(p_mol, p_kept_total)
    if ({pairs_by_atom.get(i): cuts for i, cuts in r_caps.items()} != p_caps
            or any(i not in pairs_by_atom for i in r_caps)):
        return None
    r_sub = _submol_from_atoms(r_mol, r_kept_total, r_caps)
    p_sub = _submol_from_atoms(p_mol, p_kept_total, p_caps)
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


def _cut_bond_orders(mol, kept: set[int]) -> dict[int, list[float]]:
    cuts: dict[int, list[float]] = {}
    for i in kept:
        bonds = sorted(b.GetBondTypeAsDouble() for b in mol.GetAtomWithIdx(i).GetBonds()
                       if b.GetOtherAtomIdx(i) not in kept)
        if bonds:
            cuts[i] = bonds
    return cuts


def _submol_from_atoms(mol, kept: set[int], cuts: dict[int, list[float]]):
    """Replace cut bond valence with hydrogens and preserve charge and radical count."""
    from rdkit import Chem

    rw = Chem.RWMol(mol)
    for i, orders in cuts.items():
        if any(order not in (1, 2, 3) for order in orders):
            return None
        atom = rw.GetAtomWithIdx(i)
        atom.SetNumExplicitHs(atom.GetTotalNumHs() + int(sum(orders)))
        atom.SetNoImplicit(True)
    for i in reversed(range(mol.GetNumAtoms())):
        if i not in kept:
            rw.RemoveAtom(i)
    try:
        Chem.SanitizeMol(rw)
    except ValueError:
        return None
    for i, capped in zip(sorted(kept), rw.GetAtoms()):
        original = mol.GetAtomWithIdx(i)
        if (capped.GetNumRadicalElectrons() != original.GetNumRadicalElectrons()
                or capped.GetFormalCharge() != original.GetFormalCharge()
                or capped.GetTotalValence() != original.GetTotalValence()):
            return None
    return rw
