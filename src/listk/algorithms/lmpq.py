"""Listwise multi-pivot quickselect and quicksort (Algorithms 3 and 4).

Both algorithms rank P pivots in one LLM call, then bucket-sort the other candidates
into the P + 1 gaps between the pivots. Each bucket-sorting call holds P' pivots (the
physical pivot count) and up to ``list_size - P'`` other candidates. With P' < P the
pivots form groups of P', best group first, and a candidate moves on to the next group
only if it ranks below the current one (Section 3.2).

Results are kept as *segments*: an ordered partition of the candidates, best segment
first, whose members are not yet ordered among themselves. A pivot is a segment of one.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from listk.algorithms._windows import check_list_size, chunk, shuffled_bins
from listk.algorithms.pivots import PivotSelector, RandomPivots
from listk.oracle import Oracle

__all__ = ["lmpq_select", "lmpq_sort", "refine_top"]


@dataclass
class _Partition:
    """One bucket-sorting problem: candidates to place around pivots ordered best first."""

    others: list[int]
    pivots: list[int]
    stop_at: int | None  # early stopping: stop once this many documents rank above a group


def _check_pivots(list_size: int, pivots: int, physical_pivots: int) -> None:
    """Raise unless 1 <= physical_pivots <= pivots < list_size."""
    check_list_size(list_size)
    if not 1 <= physical_pivots <= pivots < list_size:
        raise ValueError(
            "need 1 <= physical_pivots <= pivots < list_size, got "
            f"physical_pivots={physical_pivots}, pivots={pivots}, list_size={list_size}"
        )


def _checked(chosen: list[int], candidates: Sequence[int], pivots: int) -> list[int]:
    """Raise unless a pivot selector returned ``pivots`` distinct candidates."""
    if len(chosen) != pivots or len(set(chosen)) != pivots or not set(chosen) <= set(candidates):
        raise ValueError(f"pivot selector must return {pivots} distinct candidates, got {chosen!r}")
    return list(chosen)


def _enforce_pivot_order(ranked: list[int], pivots: list[int]) -> list[int]:
    """Refill the pivots' positions in ``ranked`` with ``pivots`` in their known order.

    This is the paper's self-consistency policy: a ranking P2 > C1 > P1 of pivots known
    to satisfy P1 > P2 is read as P1 > C1 > P2 (Section 3.2).
    """
    pivot_set = set(pivots)
    known = iter(pivots)
    return [next(known) if d in pivot_set else d for d in ranked]


def _sort_pivots(oracle: Oracle, pivot_sets: list[list[int]]) -> list[list[int]]:
    """Rank each pivot set in one LLM call; sets of one pivot need no call."""
    contested = [p for p in pivot_sets if len(p) > 1]
    rankings = iter(oracle(contested)) if contested else iter(())
    return [next(rankings) if len(p) > 1 else list(p) for p in pivot_sets]


def _bucket_sort(
    oracle: Oracle,
    problems: list[_Partition],
    physical_pivots: int,
    list_size: int,
    rng: random.Random,
) -> list[list[list[int]]]:
    """Place each problem's candidates around its pivots; return each problem's segments.

    Pivot group ``j`` of every problem is processed in the same round of LLM calls.
    When a problem stops early after group ``j``, everything below that group's last
    pivot, the remaining pivots included, becomes one final segment.
    """
    groups = [chunk(p.pivots, physical_pivots) for p in problems]
    pending = [list(p.others) for p in problems]
    segments: list[list[list[int]]] = [[] for _ in problems]
    above_count = [0] * len(problems)
    active = [True] * len(problems)
    for j in range(max(len(g) for g in groups)):
        windows, hints, owners = [], [], []
        for i, problem_groups in enumerate(groups):
            if not active[i]:
                continue
            group = problem_groups[j]
            for part in shuffled_bins(pending[i], list_size - len(group), rng):
                window = group + part
                rng.shuffle(window)
                windows.append(window)
                hints.append(group if len(group) > 1 else None)
                owners.append(i)
        rankings = oracle(windows, hints) if windows else []
        gaps: dict[int, list[list[int]]] = {}
        below: dict[int, list[int]] = {}
        for i in (i for i in range(len(problems)) if active[i]):
            gaps[i] = [[] for _ in groups[i][j]]
            below[i] = []
        for i, ranked in zip(owners, rankings, strict=True):
            group = groups[i][j]
            passed = 0
            for d in _enforce_pivot_order(ranked, group):
                if passed < len(group) and d == group[passed]:
                    passed += 1
                elif passed < len(group):
                    gaps[i][passed].append(d)
                else:
                    below[i].append(d)
        for i in gaps:
            group = groups[i][j]
            for gap, pivot in zip(gaps[i], group, strict=True):
                segments[i].append(gap)
                segments[i].append([pivot])
                above_count[i] += len(gap) + 1
            pending[i] = below[i]
            is_last = j == len(groups[i]) - 1
            stop_at = problems[i].stop_at
            if is_last or (stop_at is not None and above_count[i] >= stop_at):
                rest = pending[i] + [p for g in groups[i][j + 1 :] for p in g]
                segments[i].append(rest)
                active[i] = False
        if not any(active):
            break
    return [[s for s in segs if s] for segs in segments]


def lmpq_select(
    oracle: Oracle,
    ids: Sequence[int],
    k: int,
    *,
    list_size: int = 20,
    pivots: int = 4,
    physical_pivots: int | None = None,
    early_stopping: bool = True,
    pivot_selector: PivotSelector | None = None,
    rng: random.Random | None = None,
) -> list[int]:
    """Return the top ``k`` documents, unordered, by multi-pivot quickselect (LMPQSelect).

    Each round ranks ``pivots`` pivots, bucket-sorts the candidates around them, adds
    every segment that lies wholly inside the top ``k`` to the solution, and recurses
    into the one segment that straddles the boundary. A candidate set of at most
    ``list_size`` documents is ranked in one call (Algorithm 3, Figure 2b).

    Parameters
    ----------
    oracle
        Ranks windows of document IDs.
    ids
        Documents to select from.
    k
        Number of documents to return; values at or above ``len(ids)`` return all.
    list_size
        Documents per LLM call (L).
    pivots
        Logical pivot count (P); the optimizer's choice at L = 20 is 4.
    physical_pivots
        Pivots per bucket-sorting call (P'); defaults to ``pivots``.
    early_stopping
        With P' < P, skip the lower pivot groups once ``k`` documents rank above a group.
    pivot_selector
        Chooses pivots; defaults to uniform random sampling.
    rng
        Source of randomness.

    Returns
    -------
    list of int
        The IDs of the top ``k`` documents, in no particular order.
    """
    physical_pivots = pivots if physical_pivots is None else physical_pivots
    _check_pivots(list_size, pivots, physical_pivots)
    rng = rng or random.Random()
    selector = pivot_selector or RandomPivots()
    candidates = list(ids)
    if k >= len(candidates):
        return candidates
    solution: list[int] = []
    missing = k
    while missing > 0:
        if len(candidates) <= list_size:
            solution.extend(oracle([candidates])[0][:missing])
            break
        chosen = _checked(selector(candidates, pivots, missing, rng), candidates, pivots)
        ordered_pivots = _sort_pivots(oracle, [chosen])[0]
        chosen_set = set(chosen)
        problem = _Partition(
            others=[d for d in candidates if d not in chosen_set],
            pivots=ordered_pivots,
            stop_at=missing if early_stopping else None,
        )
        segments = _bucket_sort(oracle, [problem], physical_pivots, list_size, rng)[0]
        for segment in segments:
            if len(segment) <= missing:
                solution.extend(segment)
                missing -= len(segment)
                if missing == 0:
                    break
            else:
                candidates = segment
                break
    return solution


def lmpq_sort(
    oracle: Oracle,
    ids: Sequence[int],
    *,
    list_size: int = 20,
    pivots: int = 6,
    physical_pivots: int | None = None,
    pivot_selector: PivotSelector | None = None,
    rng: random.Random | None = None,
) -> list[int]:
    """Sort documents by multi-pivot quicksort (LMPQSort).

    Every segment larger than ``list_size`` is split around its own pivots; segments
    of at most ``list_size`` are ranked in one call. All segments at one recursion
    depth are processed in the same rounds of LLM calls (Algorithm 4).

    Parameters
    ----------
    oracle
        Ranks windows of document IDs.
    ids
        Documents to sort.
    list_size
        Documents per LLM call (L).
    pivots
        Logical pivot count (P); the optimizer's choice at L = 20 is 6.
    physical_pivots
        Pivots per bucket-sorting call (P'); defaults to ``pivots``.
    pivot_selector
        Chooses pivots; defaults to uniform random sampling.
    rng
        Source of randomness.

    Returns
    -------
    list of int
        All document IDs, most relevant first.
    """
    physical_pivots = pivots if physical_pivots is None else physical_pivots
    _check_pivots(list_size, pivots, physical_pivots)
    rng = rng or random.Random()
    selector = pivot_selector or RandomPivots()
    segments: list[list[int]] = [list(ids)] if ids else []
    while any(len(s) > 1 for s in segments):
        small = [i for i, s in enumerate(segments) if 1 < len(s) <= list_size]
        large = [i for i, s in enumerate(segments) if len(s) > list_size]
        chosen = [
            _checked(selector(segments[i], pivots, None, rng), segments[i], pivots) for i in large
        ]
        windows = [segments[i] for i in small] + [p for p in chosen if len(p) > 1]
        rankings = iter(oracle(windows)) if windows else iter(())
        replacement: dict[int, list[list[int]]] = {i: [[d] for d in next(rankings)] for i in small}
        problems = []
        for i, pivot_set in zip(large, chosen, strict=True):
            ordered_pivots = next(rankings) if len(pivot_set) > 1 else pivot_set
            chosen_set = set(ordered_pivots)
            others = [d for d in segments[i] if d not in chosen_set]
            problems.append(_Partition(others, ordered_pivots, stop_at=None))
        if problems:
            parts = _bucket_sort(oracle, problems, physical_pivots, list_size, rng)
            replacement.update(zip(large, parts, strict=True))
        segments = [seg for i, s in enumerate(segments) for seg in replacement.get(i, [s])]
    return [s[0] for s in segments]


def refine_top(
    oracle: Oracle,
    ranked: Sequence[int],
    top: int = 10,
    *,
    rng: random.Random | None = None,
) -> list[int]:
    """Re-sort the first ``top`` documents of a ranking by pairwise quicksort.

    Pairwise quicksort is LMPQSort with one pivot and two documents per call. The paper
    applies it to the top 10 after LMPQSort to raise NDCG at a small, bounded cost
    (Sections 3.2 and 5.2.4).
    """
    head = lmpq_sort(oracle, ranked[:top], list_size=2, pivots=1, rng=rng)
    return head + list(ranked[top:])
