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
    lists, the identity among them. ``cost`` is added when a path takes the candidate."""

    numbers: list[str]
    xyz: np.ndarray
    same: list[tuple[int, ...]]
    cost: np.ndarray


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
    layers = [Layer(x.numbers, np.asarray(x.xyz, float) - centre, x.same, np.asarray(x.cost, float)) for x in layers]
    last = len(layers) - 1
    # a node is a candidate; between two steps, a candidate with one way to read its equal atoms
    reads = [x.same if 0 < k < last else [tuple(range(len(x.numbers)))] for k, x in enumerate(layers)]
    member = [np.repeat(np.arange(len(x.xyz)), len(r)) for x, r in zip(layers, reads)]
    edges = []
    for k in range(last):
        a, b = layers[k], layers[k + 1]
        blocks = [[pair_shift(a.xyz, b.xyz, _matches(a, b, a.same if k == 0 else [p], b.same if k + 1 == last else [q]))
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
        near.append(pair_shift(x.xyz, x.xyz, _matches(x, x, identity, x.same)) < apart)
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
