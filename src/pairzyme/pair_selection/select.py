"""Top-K pair selection via min-heap.

For N_R × N_P pairs the cross-product can reach 10^6 candidates. We keep
only the K best by score using :class:`heapq`. The heap stores
``(-score, -sequence_id, payload)`` so that the worst element is the heap
root; popping yields the K best in descending-score order.
"""

from __future__ import annotations

import heapq
import math
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")


def select_top_k(
    items: Iterable[T],
    *,
    k: int,
    score_fn: Callable[[T], float],
) -> list[T]:
    """Return up to ``k`` items with the smallest ``score_fn`` values, sorted ascending.

    ``score_fn`` should return a float; non-finite scores are rejected. Ties
    fall back to insertion order (stable via a monotonic counter).
    """
    if k <= 0:
        return []
    heap: list[tuple[float, int, T]] = []
    for index, item in enumerate(items):
        s = float(score_fn(item))
        if not math.isfinite(s):
            continue
        # We want the K smallest; use a max-heap over negative score.
        entry = (-s, -index, item)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        else:
            # heap[0] is the worst (largest score); push & pop maintains size.
            heapq.heappushpop(heap, entry)
    return [item for _, _, item in sorted(heap, reverse=True)]
