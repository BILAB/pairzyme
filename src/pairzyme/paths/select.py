"""The path through the states along which the substrate moves least, and runners-up that pass through other places."""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Layer:
    """Candidates of one state, all in one frame.

    ``xyz[c, k]`` is atom ``numbers[k]`` of candidate ``c``. ``same`` holds the exchanges of equal atoms as index
    lists, the identity among them. ``groups`` holds disjoint local groups of equivalent terminal atoms (e.g.
    phosphate or carboxylate oxygens) that may permute independently inside each exchange of ``same``, avoiding
    combinatorial explosion on polyphosphates. ``cost`` is added when a path takes the candidate."""

    numbers: list[str]
    xyz: np.ndarray
    same: list[tuple[int, ...]]
    cost: np.ndarray
    groups: list[tuple[int, ...]] = field(default_factory=list)


@dataclass
class Path:
    total: float                       # sum of the shifts and of the costs of the candidates
    members: list[int]                 # one candidate per state
    shifts: list[float] = field(default_factory=list)      # Å, one per step


def _squared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of the squared distances of paired atoms, for every pair of candidates."""
    x, y = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return np.maximum((x**2).sum(1)[:, None] + (y**2).sum(1)[None] - 2 * x @ y.T, 0)


def pair_shift(a: np.ndarray, b: np.ndarray, matches: list[tuple[tuple[int, int], ...]]) -> np.ndarray:
    """Smallest RMSD of every candidate of ``a`` and ``b`` over the given ways to match their atoms."""
    out = np.full((len(a), len(b)), np.inf)
    for m in matches:
        i, j = zip(*m)
        np.minimum(out, _squared(a[:, list(i)], b[:, list(j)]), out=out)
    return np.sqrt(out / len(matches[0]))


def _matches(a: Layer, b: Layer, same_a, same_b) -> list[tuple[tuple[int, int], ...]]:
    """Ways to match the atoms that two states share, without repeats."""
    there = {n: k for k, n in enumerate(b.numbers)}
    common = [(k, there[n]) for k, n in enumerate(a.numbers) if n in there]
    return list(dict.fromkeys(tuple(sorted((p[i], q[j]) for i, j in common)) for p in same_a for q in same_b))


def factored_pair_shift(a_xyz: np.ndarray, b_xyz: np.ndarray, nums_a: list[str], nums_b: list[str],
                        same_a: list[tuple[int, ...]], groups_a: list[tuple[int, ...]],
                        same_b: list[tuple[int, ...]], groups_b: list[tuple[int, ...]]) -> np.ndarray:
    """Exact minimum RMSD matrix over ``(same_a x groups_a) x (same_b x groups_b)`` by disjoint local-group factoring."""
    na, nb = len(a_xyz), len(b_xyz)
    if na == 0 or nb == 0:
        return np.empty((na, nb), float)
    there = {n: k for k, n in enumerate(nums_b)}
    common = [(k, there[n]) for k, n in enumerate(nums_a) if n in there]
    n_com = len(common)
    ga_of = {idx: gi for gi, g in enumerate(groups_a) for idx in g}
    gb_of = {idx: gi for gi, g in enumerate(groups_b) for idx in g}
    out_sq = np.full((na, nb), np.inf)
    seen = set()
    for pa in same_a:
        for pb in same_b:
            pairs = [(pa[i], pb[j]) for i, j in common]
            parent = list(range(n_com))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(x, y):
                rx, ry = find(x), find(y)
                if rx != ry:
                    parent[rx] = ry

            by_ga, by_gb = {}, {}
            for k, (ia, ib) in enumerate(pairs):
                if ia in ga_of:
                    g = ga_of[ia]
                    if g in by_ga:
                        union(k, by_ga[g])
                    else:
                        by_ga[g] = k
                if ib in gb_of:
                    g = gb_of[ib]
                    if g in by_gb:
                        union(k, by_gb[g])
                    else:
                        by_gb[g] = k
            comps: dict[int, list[tuple[int, int]]] = {}
            for k in range(n_com):
                comps.setdefault(find(k), []).append(pairs[k])

            fixed_a, fixed_b, group_comps, sig_parts = [], [], [], []
            for comp in comps.values():
                if len(comp) == 1:
                    fixed_a.append(comp[0][0])
                    fixed_b.append(comp[0][1])
                    sig_parts.append((comp[0][0], comp[0][1]))
                else:
                    as_set = tuple(sorted(x[0] for x in comp))
                    bs_set = tuple(sorted(x[1] for x in comp))
                    group_comps.append(comp)
                    sig_parts.append((as_set, bs_set))
            sig = tuple(sorted(sig_parts, key=str))
            if sig in seen:
                continue
            seen.add(sig)

            sq = _squared(a_xyz[:, fixed_a], b_xyz[:, fixed_b]) if fixed_a else np.zeros((na, nb), float)
            for comp in group_comps:
                sub_ga: dict[object, list[int]] = {}
                for ia, _ in comp:
                    sub_ga.setdefault(ga_of.get(ia, ("s", ia)), []).append(ia)
                sub_gb: dict[object, list[int]] = {}
                for _, ib in comp:
                    sub_gb.setdefault(gb_of.get(ib, ("s", ib)), []).append(ib)
                a_orders, a_keys = [], list(sub_ga.values())
                for prod in itertools.product(*(itertools.permutations(g) for g in a_keys)):
                    mp = {u: v for g_o, g_p in zip(a_keys, prod) for u, v in zip(g_o, g_p)}
                    a_orders.append(tuple(mp[ia] for ia, _ in comp))
                b_orders, b_keys = [], list(sub_gb.values())
                for prod in itertools.product(*(itertools.permutations(g) for g in b_keys)):
                    mp = {u: v for g_o, g_p in zip(b_keys, prod) for u, v in zip(g_o, g_p)}
                    b_orders.append(tuple(mp[ib] for _, ib in comp))
                bij = list(dict.fromkeys(tuple(sorted(zip(ao, bo))) for ao in a_orders for bo in b_orders))
                best_c = np.full((na, nb), np.inf)
                for m in bij:
                    ii, jj = zip(*m)
                    np.minimum(best_c, _squared(a_xyz[:, list(ii)], b_xyz[:, list(jj)]), out=best_c)
                sq += best_c
            np.minimum(out_sq, sq, out=out_sq)
    return np.sqrt(out_sq / n_com)


def _expand_groups(same: list[tuple[int, ...]], groups: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Expand ``same`` by all permutations of the given local ``groups``."""
    if not groups:
        return list(dict.fromkeys(same))
    out = []
    for m in same:
        for turn in itertools.product(*(itertools.permutations(g) for g in groups)):
            q = list(m)
            for g, t in zip(groups, turn):
                for i, j in zip(g, t):
                    q[i] = m[j]
            out.append(tuple(q))
    return list(dict.fromkeys(out))


def _middle_reads(layers: list[Layer], k: int) -> list[tuple[int, ...]]:
    """Readings for middle layer ``k`` (``0 < k < last``).

    A local group whose atom-number set is absorbed by a single local group on an endpoint neighbour (or absent
    there) needs no combinatorial expansion because the endpoint optimises over it independently; any group whose
    symmetry is broken between steps is expanded so the middle state is read consistently across both steps."""
    x = layers[k]
    if not x.groups:
        return x.same
    last = len(layers) - 1

    def absorbed_by(adj_idx: int, num_set: set[str]) -> bool:
        adj = layers[adj_idx]
        shared = num_set & set(adj.numbers)
        if len(shared) <= 1:
            return True
        if adj_idx not in (0, last):
            return False
        adj_group_sets = [{adj.numbers[i] for i in g} for g in adj.groups]
        return any(shared <= gs for gs in adj_group_sets)

    to_expand = [g for g in x.groups
                 if not (absorbed_by(k - 1, {x.numbers[i] for i in g}) and absorbed_by(k + 1, {x.numbers[i] for i in g}))]
    return _expand_groups(x.same, to_expand)


def _best(edges, costs, ok) -> tuple[float, list[int]] | None:
    """Shortest path through the layers with the allowed nodes, by dynamic programming."""
    c, back = np.where(ok[0], costs[0], np.inf), []
    for k, e in enumerate(edges):
        t = c[:, None] + e
        j = t.argmin(0)
        back.append(j)
        c = np.where(ok[k + 1], t[j, np.arange(e.shape[1])] + costs[k + 1], np.inf)
    if not len(c) or not np.isfinite(c.min()):
        return None
    p = [int(c.argmin())]
    for j in reversed(back):
        p.append(int(j[p[-1]]))
    return float(c.min()), p[::-1]


def least_motion(layers: list[Layer], *, limit: float, apart: float, keep: int) -> list[Path]:
    """Up to ``keep`` paths, the smallest total first.

    A step may shift the substrate by at most ``limit`` (Å). Every path differs from each better one: in at least one
    state its candidate is ``apart`` (Å) or more away. Equal atoms may change places, but a state between two steps
    is read in the same way in both. The search is exact: each path is the best of all combinations that are left."""
    if any(len(x.xyz) == 0 for x in layers):
        return []
    centre = layers[0].xyz.reshape(-1, 3).mean(0)              # small numbers keep the squares exact
    layers = [Layer(x.numbers, np.asarray(x.xyz, float) - centre, x.same, np.asarray(x.cost, float), list(x.groups))
              for x in layers]
    last = len(layers) - 1
    # a node is a candidate; between two steps, a candidate with one way to read its equal atoms
    reads = [_middle_reads(layers, k) if 0 < k < last else [tuple(range(len(x.numbers)))] for k, x in enumerate(layers)]
    member = [np.repeat(np.arange(len(x.xyz)), len(r)) for x, r in zip(layers, reads)]
    edges = []
    for k in range(last):
        a, b = layers[k], layers[k + 1]
        ga = a.groups if k == 0 else []
        gb = b.groups if k + 1 == last else []
        blocks = [[factored_pair_shift(a.xyz, b.xyz, a.numbers, b.numbers,
                                       a.same if k == 0 else [p], ga,
                                       b.same if k + 1 == last else [q], gb)
                   for q in reads[k + 1]] for p in reads[k]]
        n, m = len(a.xyz), len(b.xyz)
        e = np.empty((n * len(reads[k]), m * len(reads[k + 1])))
        for i, row in enumerate(blocks):
            for j, d in enumerate(row):
                e[i::len(reads[k]), j::len(reads[k + 1])] = d
        edges.append(np.where(e <= limit, e, np.inf))
    costs = [x.cost[m] for x, m in zip(layers, member)]
    near = []
    for x in layers:
        identity = [tuple(range(len(x.numbers)))]
        near.append(factored_pair_shift(x.xyz, x.xyz, x.numbers, x.numbers, identity, [], x.same, x.groups) < apart)
    ok, order, out = [np.ones(len(m), bool) for m in member], itertools.count(), []
    found = _best(edges, costs, ok)
    heap = [(found[0], next(order), found[1], ok)] if found else []
    while heap and len(out) < keep:
        total, _, nodes, ok = heapq.heappop(heap)
        here = [int(member[k][i]) for k, i in enumerate(nodes)]
        # a path that was written and has all its places near this one: this part of the search still has to avoid it
        old = next((p.members for p in out if all(near[k][i][j] for k, (i, j) in enumerate(zip(p.members, here)))), None)
        if old is None:
            old = here
            out.append(Path(total, here, [float(e[nodes[k], nodes[k + 1]]) for k, e in enumerate(edges)]))
        before = [o.copy() for o in ok]                        # Lawler: near the path before state k, away from it at k
        for k, i in enumerate(old):
            close = near[k][i][member[k]]
            rest = [o.copy() for o in before]
            rest[k] &= ~close
            found = _best(edges, costs, rest)
            if found:
                heapq.heappush(heap, (found[0], next(order), found[1], rest))
            before[k] &= close
    return out
