"""MCS-based deterministic atom mapping for multi-component reactions.

User 2026-05-12: 「移動しない atom の同一性は判定できる」=
the identity of non-moving atoms IS decidable.

Strategy:
1. Split R and P into connected fragments
2. For each (R_frag, P_frag) pair candidate (by element multiset similarity),
   find rdFMCS — maximum common substructure
3. Pair fragments greedily: largest MCS-coverage wins
4. Map MCS atoms 1:1 (= non-moving "stable backbone")
5. Unmapped atoms in R = "leaving / migrating from R"
6. Unmapped atoms in P = "arriving / migrating to P"
7. Heuristic migration: if 1 unmapped atom on each side with same element,
   they're likely the same physical atom (= group transfer)
8. Compute bond_changes by diff'ing R bond set vs P bond set
   (atoms identified by map_num assigned in step 4+7)

Output schema matches existing enzyrxpair map: {mapped_rxn, bond_changes,
mapped_smiles, confidence (= MCS coverage ratio)}.

For bezA SAM-GPP methyl transfer:
- SAM (27 heavy) ↔ SAH (26 heavy): MCS 26 (= SAH backbone)
- GPP (19 heavy) ↔ 6MGPP (20 heavy): MCS 19 (= GPP backbone)
- Unmapped in R: SAM CE
- Unmapped in P: 6MGPP new methyl
- Heuristic: SAM_CE = 6MGPP_methyl (same migrating C)
- bond_changes: (CE, SAM_SD) breaking, (CE, 6MGPP_C_attach) forming
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class MCSMapResult:
    """Output of MCS-based atom mapper."""
    mapped_rxn: str               # AAM-tagged SMILES "R>>P"
    mapped_smiles: dict[str, str]  # {"R": ..., "P": ...}
    bond_changes: list[dict]       # [{map_i, map_j, kind: forming|breaking}, ...]
    confidence: float              # MCS coverage ratio (0-1)
    migration_pairs: list[tuple[int, int]]  # [(R_map_num, P_map_num), ...]


def _frag_element_signature(mol) -> tuple:
    """Element multiset for fragment matching."""
    from collections import Counter
    return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "H").items()))


def _fragments(mol):
    """Return list of (atom_indices, sub_mol) for each connected component."""
    from rdkit import Chem
    frags_idx = Chem.GetMolFrags(mol)
    for idx_tuple in frags_idx:
        Chem.PathToSubmol(mol, list(idx_tuple)) if False else None
        # Use GetMolFrags(asMols) for actual submol
        pass
    return list(zip(Chem.GetMolFrags(mol, asMols=False), Chem.GetMolFrags(mol, asMols=True)))


def _pair_fragments(r_frags, p_frags):
    """Greedy pairing of R fragments to P fragments by MCS atom count.
    Returns list of (r_idx_in_orig, p_idx_in_orig, r_atom_indices_in_orig,
    p_atom_indices_in_orig, mcs_smarts, mcs_atoms_count).
    """
    from rdkit.Chem import rdFMCS
    pairs = []
    used_p = set()
    for ri, (r_indices, r_mol) in enumerate(r_frags):
        best_pi = None
        best_score = -1
        best_smarts = None
        for pi, (p_indices, p_mol) in enumerate(p_frags):
            if pi in used_p: continue
            try:
                res = rdFMCS.FindMCS([r_mol, p_mol], timeout=30, completeRingsOnly=False)
                score = res.numAtoms
                if score > best_score:
                    best_score = score
                    best_pi = pi
                    best_smarts = res.smartsString
            except Exception as e:
                log.warning("MCS pairing failed for R[%d] P[%d]: %s", ri, pi, e)
        if best_pi is not None and best_score > 0:
            used_p.add(best_pi)
            pairs.append((ri, best_pi, r_frags[ri][0], p_frags[best_pi][0], best_smarts, best_score))
    return pairs


def _match_mcs_atoms(r_mol, p_mol, mcs_smarts):
    """Return (r_atom_idx_list, p_atom_idx_list) of MCS match atoms."""
    from rdkit import Chem
    pat = Chem.MolFromSmarts(mcs_smarts)
    if pat is None: return [], []
    r_match = r_mol.GetSubstructMatch(pat)
    p_match = p_mol.GetSubstructMatch(pat)
    return list(r_match), list(p_match)


def map_reaction_mcs(reaction_smiles: str) -> MCSMapResult:
    """Deterministic MCS-based atom mapping for a reaction SMILES.

    Heavy-atom only (Hs implicit). Multi-component aware (uses RDKit
    fragment splitting + greedy pairing). Returns MCSMapResult.
    """
    from rdkit import Chem

    if ">>" not in reaction_smiles:
        raise ValueError(f"reaction SMILES needs '>>' separator: {reaction_smiles!r}")
    r_smi, p_smi = reaction_smiles.split(">>", 1)
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        raise ValueError(f"failed to parse reaction SMILES: {reaction_smiles!r}")

    # Strip Hs (heavy-atom mapping)
    r_mol = Chem.RemoveHs(r_mol)
    p_mol = Chem.RemoveHs(p_mol)

    # Split into fragments
    r_frag_indices = Chem.GetMolFrags(r_mol)
    r_frag_mols = Chem.GetMolFrags(r_mol, asMols=True)
    p_frag_indices = Chem.GetMolFrags(p_mol)
    p_frag_mols = Chem.GetMolFrags(p_mol, asMols=True)
    r_frags = list(zip(r_frag_indices, r_frag_mols))
    p_frags = list(zip(p_frag_indices, p_frag_mols))

    # Greedy fragment pairing by MCS
    pairs = _pair_fragments(r_frags, p_frags)

    # Assign map numbers: walking through paired MCS atoms
    next_map_num = 1
    r_idx_to_map: dict[int, int] = {}  # r_atom_idx (in original r_mol) -> map_num
    p_idx_to_map: dict[int, int] = {}
    n_mcs_total = 0
    for ri, pi, r_indices_orig, p_indices_orig, mcs_smarts, n_mcs in pairs:
        # Match MCS smarts against full mol (= using indices within the original mol)
        # Need to match against the FRAG mol, then translate back to original indices
        r_frag_mol = r_frag_mols[ri]
        p_frag_mol = p_frag_mols[pi]
        r_frag_match, p_frag_match = _match_mcs_atoms(r_frag_mol, p_frag_mol, mcs_smarts)
        # frag mol indices 0..n correspond to r_indices_orig[0..n] in original mol
        for r_local, p_local in zip(r_frag_match, p_frag_match):
            r_orig = r_indices_orig[r_local]
            p_orig = p_indices_orig[p_local]
            r_idx_to_map[r_orig] = next_map_num
            p_idx_to_map[p_orig] = next_map_num
            next_map_num += 1
            n_mcs_total += 1

    # Unmapped atoms on each side
    r_unmapped = [i for i in range(r_mol.GetNumAtoms()) if i not in r_idx_to_map]
    p_unmapped = [i for i in range(p_mol.GetNumAtoms()) if i not in p_idx_to_map]

    # Heuristic migration: match unmapped atoms with same element
    migration_pairs: list[tuple[int, int]] = []
    r_unmapped_by_el: dict[str, list[int]] = {}
    p_unmapped_by_el: dict[str, list[int]] = {}
    for i in r_unmapped:
        r_unmapped_by_el.setdefault(r_mol.GetAtomWithIdx(i).GetSymbol(), []).append(i)
    for i in p_unmapped:
        p_unmapped_by_el.setdefault(p_mol.GetAtomWithIdx(i).GetSymbol(), []).append(i)
    for el in r_unmapped_by_el:
        if el not in p_unmapped_by_el: continue
        rs = r_unmapped_by_el[el]
        ps = p_unmapped_by_el[el]
        n = min(len(rs), len(ps))
        # Greedy: first-N pairing (= no real heuristic, just assignment)
        for k in range(n):
            mp_num = next_map_num
            r_idx_to_map[rs[k]] = mp_num
            p_idx_to_map[ps[k]] = mp_num
            migration_pairs.append((mp_num, mp_num))  # both sides have same map_num
            next_map_num += 1

    # Assign map nums to mol atoms
    for a in r_mol.GetAtoms():
        a.SetAtomMapNum(r_idx_to_map.get(a.GetIdx(), 0))
    for a in p_mol.GetAtoms():
        a.SetAtomMapNum(p_idx_to_map.get(a.GetIdx(), 0))

    mapped_r_smi = Chem.MolToSmiles(r_mol)
    mapped_p_smi = Chem.MolToSmiles(p_mol)
    mapped_rxn = f"{mapped_r_smi}>>{mapped_p_smi}"

    # Compute bond_changes via map_num-based bond set diff
    def _bonds_by_mapnum(mol):
        out = set()
        for b in mol.GetBonds():
            m1 = b.GetBeginAtom().GetAtomMapNum()
            m2 = b.GetEndAtom().GetAtomMapNum()
            if m1 == 0 or m2 == 0: continue
            out.add((min(m1, m2), max(m1, m2)))
        return out
    r_bonds = _bonds_by_mapnum(r_mol)
    p_bonds = _bonds_by_mapnum(p_mol)
    forming = sorted(p_bonds - r_bonds)
    breaking = sorted(r_bonds - p_bonds)
    bond_changes = (
        [{"map_i": i, "map_j": j, "kind": "forming"} for i, j in forming] +
        [{"map_i": i, "map_j": j, "kind": "breaking"} for i, j in breaking]
    )

    total_heavy = r_mol.GetNumHeavyAtoms() + p_mol.GetNumHeavyAtoms()
    coverage = (2 * n_mcs_total) / total_heavy if total_heavy else 0.0

    return MCSMapResult(
        mapped_rxn=mapped_rxn,
        mapped_smiles={"R": mapped_r_smi, "P": mapped_p_smi},
        bond_changes=bond_changes,
        confidence=coverage,
        migration_pairs=migration_pairs,
    )


# ---------------------------------------------------------------------------
# D-P3: deterministic single-group-transfer proposer
# ---------------------------------------------------------------------------
def propose_group_transfer(reaction_smiles: str) -> MCSMapResult | None:
    """Deterministic proposer for the canonical single-group transfer.

    Returns a mapping ONLY when the reaction has, after per-fragment MCS,
    a topology consistent with a clean single-group transfer:

      - exactly ONE reactant fragment loses unmapped atoms forming a
        single connected subgraph (= the leaving group at the donor)
      - exactly ONE other reactant fragment is paired with a product
        fragment whose unmapped atoms form a single connected subgraph
        of identical heavy-atom formula (= the arriving group at the
        acceptor)
      - no other paired fragment has unmapped atoms (no spectator-
        rearrangement noise; protects against the bezA poly-methyl
        fabricated-1,2-shift class)

    For bezA (SAM.GPP -> SAH.6MGPP) this matches by construction:
    SAM loses connected {CE} (1 C), GPP gains connected {methyl} (1 C),
    identical formula, single-fragment-pair on each side -> the proposer
    surfaces ``SAM/CE -> GPP/C_acceptor`` deterministically, never the
    fabricated GPP intramolecular shift the first-N pairing currently
    emits.

    Returns
    -------
    MCSMapResult | None
        Confidence = 1.0 (deterministic by topology) when the invariant
        holds. None otherwise -- the caller must fall back to
        ``map_reaction_mcs`` / `map_reaction_auto`'s ensemble. *Never*
        guesses; over-claiming is the failure mode this guards against.

    Notes
    -----
    Candidate-only by design: not wired into ``map_reaction_auto``'s
    default backends, so the existing 3-backend vote /
    ``n_backends_consistent`` are byte-identical when this is not
    called. Use as an explicit candidate in ``MoveSelection.candidates``
    or as a ``curated_mapped_rxn`` substitute on agent judgement.
    """
    from rdkit import Chem

    if ">>" not in reaction_smiles:
        return None
    r_smi, p_smi = reaction_smiles.split(">>", 1)
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        return None
    r_mol = Chem.RemoveHs(r_mol)
    p_mol = Chem.RemoveHs(p_mol)
    if r_mol.GetNumAtoms() == 0 or p_mol.GetNumAtoms() == 0:
        return None

    r_frag_idx = list(Chem.GetMolFrags(r_mol))
    p_frag_idx = list(Chem.GetMolFrags(p_mol))
    r_frag_mols = list(Chem.GetMolFrags(r_mol, asMols=True))
    p_frag_mols = list(Chem.GetMolFrags(p_mol, asMols=True))
    if not r_frag_mols or not p_frag_mols:
        return None

    pairs = _pair_fragments(
        list(zip(r_frag_idx, r_frag_mols)),
        list(zip(p_frag_idx, p_frag_mols)),
    )
    if not pairs:
        return None

    # Per paired (R_frag, P_frag): collect unmapped atom *local* indices,
    # then check connectivity + formula match for transfer-pattern.
    donors: list[tuple] = []   # (pair_index_in_pairs, r_unmapped_local_set)
    acceptors: list[tuple] = []  # (pair_index_in_pairs, p_unmapped_local_set)
    for k, (ri, pi, r_orig, p_orig, smarts, n_mcs) in enumerate(pairs):
        rf = r_frag_mols[ri]
        pf = p_frag_mols[pi]
        pat = Chem.MolFromSmarts(smarts) if smarts else None
        if pat is None:
            return None
        r_match = set(rf.GetSubstructMatch(pat))
        p_match = set(pf.GetSubstructMatch(pat))
        r_unmapped = {i for i in range(rf.GetNumAtoms()) if i not in r_match}
        p_unmapped = {i for i in range(pf.GetNumAtoms()) if i not in p_match}
        if r_unmapped and not p_unmapped:
            donors.append((k, r_unmapped))
        elif p_unmapped and not r_unmapped:
            acceptors.append((k, p_unmapped))
        elif r_unmapped and p_unmapped:
            # Mixed: this frag pair has both leaving AND arriving atoms.
            # Not a single-direction transfer -- bail.
            return None
        # else: empty on both sides -> spectator frag pair, skip.

    if len(donors) != 1 or len(acceptors) != 1:
        return None
    (k_d, r_unmapped) = donors[0]
    (k_a, p_unmapped) = acceptors[0]
    if k_d == k_a:
        return None   # same frag pair already excluded above; defensive
    pair_d = pairs[k_d]
    pair_a = pairs[k_a]
    rf_d = r_frag_mols[pair_d[0]]
    pf_a = p_frag_mols[pair_a[1]]

    # The leaving and arriving subgraphs must each be connected.
    if not _atoms_form_connected_subgraph(rf_d, r_unmapped):
        return None
    if not _atoms_form_connected_subgraph(pf_a, p_unmapped):
        return None

    # And they must carry the same heavy-atom multiset (= the same group
    # physically migrated, not destroyed/created).
    from collections import Counter
    r_formula = Counter(
        rf_d.GetAtomWithIdx(i).GetSymbol() for i in r_unmapped
    )
    p_formula = Counter(
        pf_a.GetAtomWithIdx(i).GetSymbol() for i in p_unmapped
    )
    if r_formula != p_formula:
        return None

    # Assign map numbers:
    #   1) MCS atoms in every fragment pair get sequential map_nums (the
    #      mapper-stable backbone).
    #   2) The leaving group (donor R-unmapped) is paired 1:1 with the
    #      arriving group (acceptor P-unmapped) by element-and-degree
    #      canonical ordering, so the migrating atom keeps its identity
    #      across R->P.
    r_idx_to_map: dict[int, int] = {}
    p_idx_to_map: dict[int, int] = {}
    next_map = 1
    n_mcs_total = 0
    for (ri, pi, r_orig, p_orig, smarts, n_mcs) in pairs:
        rf = r_frag_mols[ri]
        pf = p_frag_mols[pi]
        pat = Chem.MolFromSmarts(smarts)
        if pat is None:
            return None
        r_match = list(rf.GetSubstructMatch(pat))
        p_match = list(pf.GetSubstructMatch(pat))
        for r_local, p_local in zip(r_match, p_match):
            r_idx_to_map[r_orig[r_local]] = next_map
            p_idx_to_map[p_orig[p_local]] = next_map
            next_map += 1
            n_mcs_total += 1
    # Pair the migrating group atoms by element + degree (canonical and
    # deterministic for the single-atom case bezA hits; falls back to
    # element-then-stable-index for multi-atom groups).
    r_pairing = sorted(
        r_unmapped,
        key=lambda i: (
            rf_d.GetAtomWithIdx(i).GetSymbol(),
            rf_d.GetAtomWithIdx(i).GetDegree(),
            i,
        ),
    )
    p_pairing = sorted(
        p_unmapped,
        key=lambda i: (
            pf_a.GetAtomWithIdx(i).GetSymbol(),
            pf_a.GetAtomWithIdx(i).GetDegree(),
            i,
        ),
    )
    migration_pairs: list[tuple[int, int]] = []
    for r_local, p_local in zip(r_pairing, p_pairing):
        mp = next_map
        r_idx_to_map[pair_d[2][r_local]] = mp
        p_idx_to_map[pair_a[3][p_local]] = mp
        migration_pairs.append((mp, mp))
        next_map += 1

    # Stamp map nums into the mol copies and emit AAM SMILES.
    r_copy = Chem.Mol(r_mol)
    p_copy = Chem.Mol(p_mol)
    for a in r_copy.GetAtoms():
        a.SetAtomMapNum(r_idx_to_map.get(a.GetIdx(), 0))
    for a in p_copy.GetAtoms():
        a.SetAtomMapNum(p_idx_to_map.get(a.GetIdx(), 0))
    mapped_r_smi = Chem.MolToSmiles(r_copy)
    mapped_p_smi = Chem.MolToSmiles(p_copy)

    # bond_changes via map-num-keyed bond set diff (same convention as
    # map_reaction_mcs).
    def _bonds(mol):
        out = set()
        for b in mol.GetBonds():
            m1 = b.GetBeginAtom().GetAtomMapNum()
            m2 = b.GetEndAtom().GetAtomMapNum()
            if m1 == 0 or m2 == 0:
                continue
            out.add((min(m1, m2), max(m1, m2)))
        return out
    rb = _bonds(r_copy)
    pb = _bonds(p_copy)
    forming = sorted(pb - rb)
    breaking = sorted(rb - pb)
    bond_changes = (
        [{"map_i": i, "map_j": j, "kind": "forming"} for i, j in forming]
        + [{"map_i": i, "map_j": j, "kind": "breaking"} for i, j in breaking]
    )

    return MCSMapResult(
        mapped_rxn=f"{mapped_r_smi}>>{mapped_p_smi}",
        mapped_smiles={"R": mapped_r_smi, "P": mapped_p_smi},
        bond_changes=bond_changes,
        # Deterministic by topology -- the invariants above are strong
        # enough that the result is "correct by construction" for the
        # single-group-transfer class. Caller should still reconcile
        # against an oracle / curated map per skill Step 8.
        confidence=1.0,
        migration_pairs=migration_pairs,
    )


def _atoms_form_connected_subgraph(mol, atom_idx_set) -> bool:
    """True if the atoms in `atom_idx_set` are connected to each other
    through bonds that stay inside the set (= induced subgraph is one
    connected component). Empty set returns False (no group to
    transfer)."""
    if not atom_idx_set:
        return False
    if len(atom_idx_set) == 1:
        return True
    # BFS from any seed using only edges inside the set.
    seed = next(iter(atom_idx_set))
    seen = {seed}
    stack = [seed]
    while stack:
        a = stack.pop()
        for b in mol.GetAtomWithIdx(a).GetNeighbors():
            j = b.GetIdx()
            if j in atom_idx_set and j not in seen:
                seen.add(j)
                stack.append(j)
    return seen == atom_idx_set
