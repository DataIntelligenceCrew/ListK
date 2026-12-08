"""Listwise tournaments: LTTopK (Algorithms 1 and 2) and LTFilter (Algorithm 5)."""

from __future__ import annotations

import random
from collections.abc import Sequence

from listk.algorithms._windows import balanced_bins, check_list_size, shuffled_bins
from listk.oracle import Oracle

__all__ = ["lttopk", "ltfilter"]


def lttopk(
    oracle: Oracle,
    ids: Sequence[int],
    k: int,
    *,
    list_size: int = 20,
    rng: random.Random | None = None,
) -> list[int]:
    """Return the top ``k`` documents in order with listwise tournaments (LTTopK).

    A tournament shuffles its candidates into bins of ``list_size``, ranks every bin
    in one round of LLM calls, and advances each bin's winner until one remains. Each
    ranked bin adds all of its pairwise outcomes to a graph of partial comparisons.
    After a winner is removed, the next tournament's candidates are the documents
    that no remaining document has beaten (Section 3.1.1, Figure 2a).

    Parameters
    ----------
    oracle
        Ranks windows of document IDs.
    ids
        Documents to rank.
    k
        Number of documents to return; values above ``len(ids)`` return all of them.
    list_size
        Documents per LLM call (L).
    rng
        Source of randomness for shuffling.

    Returns
    -------
    list of int
        The top ``k`` document IDs, most relevant first.
    """
    check_list_size(list_size)
    rng = rng or random.Random()
    remaining = set(ids)
    beaten_by: dict[int, set[int]] = {d: set() for d in remaining}  # d -> documents ranked above d
    beats: dict[int, set[int]] = {d: set() for d in remaining}  # d -> documents ranked below d
    solution: list[int] = []
    while remaining and len(solution) < k:
        candidates = [d for d in ids if d in remaining and not beaten_by[d]]
        winner = _run_tournament(oracle, candidates, beaten_by, beats, list_size, rng)
        solution.append(winner)
        remaining.discard(winner)
        for loser in beats.pop(winner):
            beaten_by[loser].discard(winner)
        del beaten_by[winner]
    return solution


def _run_tournament(
    oracle: Oracle,
    candidates: list[int],
    beaten_by: dict[int, set[int]],
    beats: dict[int, set[int]],
    list_size: int,
    rng: random.Random,
) -> int:
    """Play bins of ``list_size`` until one candidate is left (Algorithm 2)."""
    while len(candidates) > 1:
        bins = shuffled_bins(candidates, list_size, rng)
        contested = [b for b in bins if len(b) > 1]
        rankings = iter(oracle(contested)) if contested else iter(())
        candidates = []
        for b in bins:
            if len(b) == 1:
                candidates.append(b[0])
                continue
            ranked = next(rankings)
            _record_outcomes(ranked, beaten_by, beats)
            candidates.append(ranked[0])
    return candidates[0]


def _record_outcomes(
    ranked: list[int], beaten_by: dict[int, set[int]], beats: dict[int, set[int]]
) -> None:
    """Add every pairwise outcome implied by one ranked window to the graph."""
    for i, better in enumerate(ranked):
        for worse in ranked[i + 1 :]:
            beaten_by[worse].add(better)
            beats[better].add(worse)


def ltfilter(
    oracle: Oracle,
    ids: Sequence[int],
    survivors: int,
    *,
    list_size: int = 20,
    rng: random.Random | None = None,
) -> list[int]:
    """Keep the top ``survivors`` documents of each random bin (LTFilter, Algorithm 5).

    The documents are shuffled into ceil(N / L) bins of near-equal size, so every bin
    keeps ``survivors`` documents when N >= ``survivors`` * ceil(N / L).

    The filter is lossy: a bin holding more than ``survivors`` of the true top-K
    drops some of them. Section 4.1.4 models its recall.

    Parameters
    ----------
    oracle
        Ranks windows of document IDs.
    ids
        Documents to filter.
    survivors
        Documents kept per bin (S).
    list_size
        Documents per bin and per LLM call (L).
    rng
        Source of randomness for shuffling.

    Returns
    -------
    list of int
        The surviving document IDs, unordered; at most ``survivors`` per bin.
    """
    check_list_size(list_size)
    if survivors < 1:
        raise ValueError(f"survivors must be at least 1, got {survivors}")
    rng = rng or random.Random()
    bins = balanced_bins(ids, list_size, rng)
    contested = [b for b in bins if len(b) > survivors]
    rankings = iter(oracle(contested)) if contested else iter(())
    kept: list[int] = []
    for b in bins:
        kept.extend(next(rankings)[:survivors] if len(b) > survivors else b)
    return kept
