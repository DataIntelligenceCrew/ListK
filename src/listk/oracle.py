"""Comparison oracles: the interface between ListK's algorithms and a listwise ranker.

An oracle ranks a batch of windows. Each window is a list of document IDs that one
listwise LLM call orders; the oracle returns, for each window, the same IDs ordered
from most to least relevant. All windows in one batch are independent, so a backend
may rank them in parallel. Each call to an oracle is one *round* of LLM calls; each
window in it is one LLM call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

__all__ = ["CountingOracle", "Oracle", "repair_permutation"]


class Oracle(Protocol):
    """Rank a batch of windows of document IDs.

    Parameters
    ----------
    windows
        Windows to rank; each holds at most ``list_size`` distinct document IDs.
    hints
        Optional known order (best first) of a subset of each window's IDs. The
        multi-pivot algorithms pass the pivots' order so the ranker can respect it.
        ``None``, or ``None`` for one window, means no hint.

    Returns
    -------
    list of list of int
        For each window, a permutation of its IDs, most relevant first.
    """

    def __call__(
        self,
        windows: Sequence[Sequence[int]],
        hints: Sequence[Sequence[int] | None] | None = None,
    ) -> list[list[int]]: ...


def repair_permutation(window: Sequence[int], ranked: Sequence[int]) -> list[int]:
    """Turn a ranker's output into a permutation of ``window``.

    Drops IDs not in the window and repeated IDs, then appends the window's
    missing IDs in their input order (the policy RankLLM applies to listwise output).
    """
    allowed = set(window)
    seen: set[int] = set()
    result: list[int] = []
    for doc in ranked:
        if doc in allowed and doc not in seen:
            seen.add(doc)
            result.append(doc)
    result.extend(doc for doc in window if doc not in seen)
    return result


@dataclass
class CountingOracle:
    """Wrap an oracle and count LLM calls (windows ranked) and rounds (oracle calls).

    Windows of one document need no LLM call; the algorithms never send them.
    """

    oracle: Oracle
    calls: int = 0
    rounds: int = 0

    def __call__(
        self,
        windows: Sequence[Sequence[int]],
        hints: Sequence[Sequence[int] | None] | None = None,
    ) -> list[list[int]]:
        """Rank ``windows`` with the wrapped oracle and update the counters."""
        self.calls += len(windows)
        self.rounds += 1
        return self.oracle(windows, hints)
