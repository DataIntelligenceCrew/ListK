"""The ListK plan optimizer (Section 3.3).

A plan runs an optional LTFilter, then aggregates with LTTopK or with LMPQ (LMPQSelect
to find the top-K, then LMPQSort to order it). The optimizer picks the plan and its
parameters that minimize the expected number of LLM calls subject to a recall target,
assuming a perfect ranker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from listk.optimizer.cost import (
    best_select_pivots,
    best_sort_pivots,
    lmpq_select_cost,
    lmpq_sort_cost,
    ltfilter_cost,
    ltfilter_output_size,
    ltfilter_recall,
    lttopk_cost,
)

__all__ = ["Aggregation", "Plan", "estimate_cost", "optimize"]

Aggregation = Literal["lttopk", "lmpq"]


@dataclass(frozen=True)
class Plan:
    """A physical plan for semantic top-K and its estimated cost.

    Attributes
    ----------
    aggregation
        ``"lttopk"``, or ``"lmpq"`` for LMPQSelect followed by LMPQSort.
    survivors
        Documents kept per bin by LTFilter (S), or ``None`` when no filter runs.
    select_pivots, sort_pivots
        Logical pivot counts of LMPQSelect and LMPQSort (P_select, P_sort).
    list_size
        Documents per LLM call (L).
    estimated_calls
        Expected LLM calls under a perfect ranker (Eq. 3).
    estimated_recall
        Expected share of the true top-K returned; below 1 only with the filter.
    physical_pivots
        Pivots per bucket-sorting call (P'); ``None`` means all of them (P' = P), which
        the cost models assume. The paper's experiments use 16 pivots with P' = 2.
    early_stopping
        With P' < P, let LMPQSelect skip the lower pivot groups once enough documents
        rank above a group.
    """

    aggregation: Aggregation
    survivors: int | None
    select_pivots: int
    sort_pivots: int
    list_size: int
    estimated_calls: float
    estimated_recall: float
    physical_pivots: int | None = None
    early_stopping: bool = True

    @property
    def uses_filter(self) -> bool:
        """Whether the plan starts with LTFilter."""
        return self.survivors is not None


def estimate_cost(
    n: int,
    k: int,
    *,
    aggregation: Aggregation,
    survivors: int | None = None,
    select_pivots: int = 4,
    sort_pivots: int = 6,
    list_size: int = 20,
) -> float:
    """Expected LLM calls of a plan under a perfect ranker (Eq. 3).

    For a full sort (K >= N) the LMPQ plan only sorts, as in Section 3.3.
    """
    k = min(k, n)
    cost = 0.0
    if survivors is not None:
        cost += ltfilter_cost(n, list_size)
        n = ltfilter_output_size(n, list_size, survivors)
    if aggregation == "lttopk":
        return cost + lttopk_cost(n, k, list_size)
    if k < n:
        cost += lmpq_select_cost(n, k, list_size, select_pivots)
    return cost + lmpq_sort_cost(k, list_size, sort_pivots)


def _min_survivors(n: int, k: int, list_size: int, recall_target: float) -> int | None:
    """Smallest S whose LTFilter recall meets the target and keeps at least K documents.

    Binary search over 1 <= S < L, since recall grows with S; ``None`` if none fits.
    """
    low, high = 1, list_size - 1

    def fits(s: int) -> bool:
        enough = ltfilter_output_size(n, list_size, s) >= k
        return enough and ltfilter_recall(n, k, list_size, s) >= recall_target

    if high < low or not fits(high):
        return None
    while low < high:
        mid = (low + high) // 2
        if fits(mid):
            high = mid
        else:
            low = mid + 1
    return low


def optimize(n: int, k: int, *, list_size: int = 20, recall_target: float = 1.0) -> Plan:
    """Choose the cheapest plan that meets ``recall_target`` (Eq. 1).

    The optimizer finds the smallest LTFilter survivor count S meeting the recall target
    by binary search, takes the pivot counts that minimize Eqs. 5 and 6 (LMPQSelect's for
    the documents the filter leaves), and returns
    the cheapest of the up to four plans, preferring the higher recall on a tie. A full
    sort (K >= N) never filters. With the default target of 1.0 the lossy filter is never
    chosen.

    Parameters
    ----------
    n
        Number of documents (N).
    k
        Number of documents to return (K); K >= N means a full sort.
    list_size
        Documents per LLM call (L).
    recall_target
        Minimum expected share of the true top-K to return, in (0, 1].

    Returns
    -------
    Plan
        The chosen plan with its estimated LLM calls and recall.
    """
    if not 0 < recall_target <= 1:
        raise ValueError(f"recall_target must be in (0, 1], got {recall_target}")
    if list_size < 2:
        raise ValueError(f"list_size must be at least 2, got {list_size}")
    if n < 1 or k < 1:
        raise ValueError(f"need n >= 1 and k >= 1, got n={n}, k={k}")
    k = min(k, n)
    sort_pivots = best_sort_pivots(list_size)
    filter_options: list[int | None] = [None]
    survivors = None if k == n else _min_survivors(n, k, list_size, recall_target)
    if survivors is not None:
        filter_options.append(survivors)
    plans = []
    for s in filter_options:
        recall = 1.0 if s is None else ltfilter_recall(n, k, list_size, s)
        filtered = n if s is None else ltfilter_output_size(n, list_size, s)
        select_pivots = best_select_pivots(filtered, k, list_size)
        for aggregation in ("lttopk", "lmpq"):
            calls = estimate_cost(
                n,
                k,
                aggregation=aggregation,
                survivors=s,
                select_pivots=select_pivots,
                sort_pivots=sort_pivots,
                list_size=list_size,
            )
            plans.append(Plan(aggregation, s, select_pivots, sort_pivots, list_size, calls, recall))
    return min(plans, key=lambda p: (p.estimated_calls, -p.estimated_recall))
