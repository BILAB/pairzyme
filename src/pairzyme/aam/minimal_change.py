"""Atom mapping with the fewest broken and formed bonds.

The whole reactant side is compared with the whole product side: the maximum
common edge subgraph (RDKit RascalMCES), which may be spread over several
molecules, leaves the smallest number of bonds that differ. Molecules are not
paired first, so condensations, cleavages and group transfers need no special
treatment. This is the principle of minimal chemical distance (Jochum,
Gasteiger, Ugi 1980, doi:10.1002/anie.198004953).

Among mappings with the same number of bonds changed, the one with the smaller
change in hydrogens, bond orders and charges is taken. ``n_equivalent`` counts
the different sets of changed bonds of that smallest number that need about as
few of these changes. Above 1, the structures alone do not decide the mechanism (which of two hydroxyls reacts,
which oxygen leaves as water), and ``alternatives`` lists the others.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from time import monotonic

log = logging.getLogger(__name__)

# larger reactions than RascalMCES accepts by default (1000)
_MAX_BOND_PAIRS = 20000
# a mapping counts as an alternative if it moves at most one hydrogen more than the best one
# (2 for the atom that loses it and 2 for the atom that takes it, see _cost)
_COST_MARGIN = 4


@dataclass
class MinimalChangeResult:
    mapped_rxn: str
    n_bonds_changed: int
    n_equivalent: int       # sets of changed bonds that are as good, including this one
    n_unmapped: int         # heavy atoms without a partner (unbalanced reaction)
    confidence: float       # 1 / n_equivalent for a balanced reaction and a finished search, else 0
    alternatives: list[str]  # other mappings with as few changes, best first
    n_unmapped_h: int = 0   # atoms such as H+ that are not found as an atom of their own on the other side


def _side(smiles: str):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot parse {smiles!r}")
    mol = Chem.RemoveHs(mol)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return mol


def _skeleton(mol):
    """Same atoms (element and isotope) and bonds, all single and uncharged."""
    from rdkit import Chem

    rw = Chem.RWMol()
    for a in mol.GetAtoms():
        b = Chem.Atom(a.GetAtomicNum())
        b.SetNoImplicit(True)
        b.SetIsotope(a.GetIsotope())
        rw.AddAtom(b)
    for b in mol.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(out)
    return out


def _common_edges(r, p, deadline: float, strict: bool, floor: float = 0.0) -> tuple[list[dict[int, int]], float]:
    """Atom matches {r: p} of the maximum common edge subgraphs found, and their similarity.

    ``strict`` keeps bond orders and aromaticity apart. The search does not
    return every equally large subgraph, and the strict one finds those that
    keep the double bonds in place.

    The two sides of a reaction are nearly the same, and a search that may drop
    every branch below a similarity ends in a fraction of a second where an
    unlimited one takes minutes. The limit is lowered until something is found,
    so the subgraph is still the largest one. ``floor`` is a similarity that is
    known to be reached.
    """
    from rdkit.Chem import rdRascalMCES

    if not r.GetNumBonds() or not p.GetNumBonds():
        return [{}], 0.0
    opts = rdRascalMCES.RascalOptions()
    opts.returnEmptyMCES = True
    opts.allBestMCESs = True
    opts.maxBestMCESs = 200
    opts.maxBondMatchPairs = _MAX_BOND_PAIRS
    opts.ignoreAtomAromaticity = not strict
    opts.ignoreBondOrders = not strict
    opts.ringMatchesRingOnly = False
    opts.completeAromaticRings = False
    opts.minFragSize = 1
    for limit in [*(x for x in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1) if x > floor), floor]:
        opts.similarityThreshold = limit
        opts.timeout = max(1, round(deadline - monotonic()))
        found = rdRascalMCES.FindMCES(r, p, opts)
        if any(f.timedOut for f in found):
            raise TimeoutError("the common subgraph search did not finish in time")
        found = [f for f in found if f.bondMatches()]
        if found:
            return [_one_to_one(f.atomMatches(), r, p) for f in found], found[0].similarity
    return [{}], 0.0


def _one_to_one(matches, r, p) -> dict[int, int]:
    """Atom pairs of a common subgraph, without the ones that cannot stand together.

    Equal edges do not guarantee equal atoms: a three-membered ring and a
    branching atom have the same line graph, and RascalMCES does not compare
    isotopes. Atoms left out are paired afterwards.
    """
    from collections import Counter

    matches = [(int(i), int(j)) for i, j in matches
               if r.GetAtomWithIdx(int(i)).GetIsotope() == p.GetAtomWithIdx(int(j)).GetIsotope()]
    left, right = Counter(i for i, _ in matches), Counter(j for _, j in matches)
    return {i: j for i, j in matches if left[i] == right[j] == 1}


def _symmetries(mol, rows: list[int]) -> list[dict[int, int]]:
    """Exchanges of atoms that the skeleton allows but the molecule tells apart.

    RascalMCES reports common subgraphs of the same shape once. Two substrates
    with the same skeleton (dimethylallyl and isopentenyl diphosphate) could
    then only be read in one of their two roles.
    """
    from rdkit import Chem

    skel = _part(mol, rows, False)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    out: dict[tuple, dict[int, int]] = {}
    for match in skel.GetSubstructMatches(skel, uniquify=False, maxMatches=20000):
        out.setdefault(tuple(ranks[rows[j]] for j in match), dict(enumerate(match)))
        if len(out) >= 200:
            break
    return list(out.values()) or [{i: i for i in range(len(rows))}]


def _part(mol, rows: list[int], strict: bool):
    """The atoms ``rows`` of ``mol`` (whole molecules), as they are or as a skeleton; atom order is that of ``rows``."""
    from rdkit import Chem

    rw = Chem.RWMol(mol if strict else _skeleton(mol))
    for i in sorted(set(range(mol.GetNumAtoms())) - set(rows), reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(out)
    return out


def _same_molecules(r, p) -> dict[int, int]:
    """Pair molecules that have the same skeleton on both sides, if the choice is unique."""
    from rdkit import Chem

    def table(mol):
        out = defaultdict(list)
        skel = _skeleton(mol)
        for idx, frag in zip(Chem.GetMolFrags(skel), Chem.GetMolFrags(skel, asMols=True, sanitizeFrags=False)):
            out[Chem.MolToSmiles(frag)].append((idx, frag))
        return out
    a, b = table(r), table(p)
    pairs: dict[int, int] = {}
    for key, left in a.items():
        right = b.get(key, [])
        if len(left) == len(right) == 1 and left[0][1].GetNumAtoms() > 1:
            (ri, rf), (pi, pf) = left[0], right[0]
            best = min(rf.GetSubstructMatches(pf, uniquify=False, maxMatches=2000),
                       key=lambda m: _cost(r, p, {ri[x]: pi[y] for y, x in enumerate(m)}))
            pairs.update({ri[x]: pi[y] for y, x in enumerate(best)})
    return pairs


def _cost(r, p, pairs: dict[int, int]) -> int:
    """Change in hydrogens, charges and bond orders of the paired atoms."""
    cost = 0
    for i, j in pairs.items():
        a, b = r.GetAtomWithIdx(i), p.GetAtomWithIdx(j)
        cost += 2 * abs(a.GetTotalNumHs() - b.GetTotalNumHs()) + 2 * abs(a.GetFormalCharge() - b.GetFormalCharge())
        cost += 6 * (a.GetChiralTag() != b.GetChiralTag() and a.GetDegree() == b.GetDegree() == 4)
    for bond in r.GetBonds():
        i, j = pairs.get(bond.GetBeginAtomIdx()), pairs.get(bond.GetEndAtomIdx())
        other = p.GetBondBetweenAtoms(i, j) if i is not None and j is not None else None
        if other is not None:
            cost += round(2 * abs(bond.GetBondTypeAsDouble() - other.GetBondTypeAsDouble()))
    return cost


def _pair_rest(r, p, pairs: dict[int, int], limit: int = 200) -> list[dict[int, int]]:
    """Ways to pair the atoms outside the common subgraph: same element and isotope, best first.

    All ways are listed if they are few; otherwise only the one with the least
    change in hydrogens and charge.
    """
    from itertools import permutations, product
    from math import perm

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    used = set(pairs.values())
    left, right = defaultdict(list), defaultdict(list)
    for a in r.GetAtoms():
        if a.GetIdx() not in pairs:
            left[a.GetAtomicNum(), a.GetIsotope()].append(a)
    for b in p.GetAtoms():
        if b.GetIdx() not in used:
            right[b.GetAtomicNum(), b.GetIsotope()].append(b)
    groups, count = [], 1
    for number, atoms in left.items():
        if right.get(number):
            groups.append((atoms, right[number]))
            count *= perm(max(len(atoms), len(right[number])), min(len(atoms), len(right[number])))
    if count > limit and len(groups) == 1 and count <= 5040:
        limit = count               # one kind of atom only: still few enough to try all
    if count > limit:
        out = dict(pairs)
        for atoms, others in groups:
            cost = np.array([[abs(a.GetTotalNumHs() - b.GetTotalNumHs())
                              + abs(a.GetFormalCharge() - b.GetFormalCharge()) for b in others] for a in atoms])
            for i, j in zip(*linear_sum_assignment(cost)):
                out[atoms[i].GetIdx()] = others[j].GetIdx()
        return [out]
    ways = []
    for atoms, others in groups:
        a, b = [x.GetIdx() for x in atoms], [x.GetIdx() for x in others]
        ways.append([dict(zip(a, q)) for q in permutations(b, len(a))] if len(a) <= len(b)
                    else [dict(zip(q, b)) for q in permutations(a, len(b))])
    return [{**pairs, **{k: v for part in combo for k, v in part.items()}} for combo in product(*ways)]


def _changes(r, p, pairs: dict[int, int]) -> tuple[set, set]:
    back = {j: i for i, j in pairs.items()}
    bonds_r = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in r.GetBonds()}
    bonds_p = {tuple(sorted((back.get(b.GetBeginAtomIdx(), -1 - b.GetBeginAtomIdx()),
                             back.get(b.GetEndAtomIdx(), -1 - b.GetEndAtomIdx())))) for b in p.GetBonds()}
    return bonds_r - bonds_p, bonds_p - bonds_r


def map_minimal_change(reaction_smiles: str, *, timeout: int = 60) -> MinimalChangeResult:
    """Map ``reactants>>products`` so that the fewest bonds between heavy atoms change."""
    from rdkit import Chem

    if ">>" not in reaction_smiles:
        raise ValueError(f"reaction SMILES needs '>>': {reaction_smiles!r}")
    r, p = (_side(s) for s in reaction_smiles.split(">>", 1))
    kept = _same_molecules(r, p)
    rest_r = [i for i in range(r.GetNumAtoms()) if i not in kept]
    rest_p = [j for j in range(p.GetNumAtoms()) if j not in set(kept.values())]

    ranks = list(Chem.CanonicalRankAtoms(r, breakTies=False))
    ranks_p = list(Chem.CanonicalRankAtoms(p, breakTies=False))
    options, exact = [{}], True
    if rest_r and rest_p:
        deadline = monotonic() + timeout
        matches, similarity = _common_edges(_part(r, rest_r, True), _part(p, rest_p, True), deadline, True)
        try:
            # without bond orders at least as much is common
            matches += _common_edges(_part(r, rest_r, False), _part(p, rest_p, False), deadline, False,
                                     max(0.0, similarity - 0.001))[0]
        except TimeoutError:
            if not any(matches):
                raise
            exact = False
            log.warning("the search for the fewest bond changes did not finish in %d s; the mapping keeps the "
                        "most bonds with their orders, and fewer changes may be possible", timeout)
        found = {tuple(sorted(m.items())) for m in matches}
        most = max(len(m) for m in found)
        left, right = [ranks[i] for i in rest_r], [ranks_p[j] for j in rest_p]
        swaps_r, swaps_p = _symmetries(r, rest_r), _symmetries(p, rest_p)
        distinct: dict[tuple, dict[int, int]] = {}
        for m in sorted(found, key=lambda m: (-len(m), m))[:50]:
            if len(m) < most - 4:
                continue
            for a in swaps_r:
                for b in swaps_p:
                    pairs = {a[i]: b[j] for i, j in m}
                    distinct.setdefault(tuple(sorted((left[i], right[j]) for i, j in pairs.items())), pairs)
        options = list(distinct.values())
    best: dict[tuple, tuple[int, int, dict[int, int]]] = {}     # changed bonds -> cheapest mapping
    fewest = r.GetNumBonds() + p.GetNumBonds()
    for match in options:
        for pairs in _pair_rest(r, p, {**kept, **{rest_r[i]: rest_p[j] for i, j in match.items()}}):
            broken, formed = _changes(r, p, pairs)
            n = len(broken) + len(formed)
            if n > fewest:
                continue
            fewest = n

            def label(i, pairs=pairs):
                return (ranks[i], ranks_p[pairs[i]] if i in pairs else -1) if i >= 0 else (-1, ranks_p[-1 - i])
            signature = tuple(sorted((kind, tuple(sorted(map(label, bond))))
                                     for kind, bonds in (("-", broken), ("+", formed)) for bond in bonds))
            entry = (n, _cost(r, p, pairs), pairs)
            if signature not in best or entry[:2] < best[signature][:2]:
                best[signature] = entry
    n_changed = min(v[0] for v in best.values())
    ranked = sorted(((v[1], k, v[2]) for k, v in best.items() if v[0] == n_changed), key=lambda x: x[:2])
    ranked = [x for x in ranked if x[0] <= ranked[0][0] + _COST_MARGIN]

    def written(pairs):
        a, b = Chem.Mol(r), Chem.Mol(p)
        for number, (i, j) in enumerate(sorted(pairs.items()), start=1):
            a.GetAtomWithIdx(i).SetAtomMapNum(number)
            b.GetAtomWithIdx(j).SetAtomMapNum(number)
        return f"{Chem.MolToSmiles(a)}>>{Chem.MolToSmiles(b)}"
    paired = ranked[0][2]
    alone = ([a.GetAtomicNum() for a in r.GetAtoms() if a.GetIdx() not in paired]
             + [a.GetAtomicNum() for a in p.GetAtoms() if a.GetIdx() not in set(paired.values())])
    unmapped = sum(n != 1 for n in alone)
    return MinimalChangeResult(written(ranked[0][2]), n_changed, len(ranked), unmapped,
                               0.0 if unmapped or not exact else 1.0 / len(ranked),
                               [written(x[2]) for x in ranked[1:10]], n_unmapped_h=alone.count(1))
