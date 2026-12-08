"""Pivot selection for LMPQSelect and LMPQSort.

A pivot selector picks ``n`` pivots from the current candidates. ``k`` is the number
of documents still missing from a selection's solution, or ``None`` when sorting.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

__all__ = ["PivotSelector", "RandomPivots", "SimilarityPivots"]


class PivotSelector(Protocol):
    """Choose ``n`` distinct pivots from ``candidates``."""

    def __call__(
        self, candidates: Sequence[int], n: int, k: int | None, rng: random.Random
    ) -> list[int]: ...


class RandomPivots:
    """Sample pivots uniformly at random, as the paper's analysis assumes (Section 4)."""

    def __call__(
        self, candidates: Sequence[int], n: int, k: int | None, rng: random.Random
    ) -> list[int]:
        """Return ``n`` candidates sampled without replacement."""
        return rng.sample(list(candidates), n)


@dataclass
class SimilarityPivots:
    """Choose pivots by a document's similarity to the query (Section 3.2).

    For selection, the pivots are the K-th to (K+n-1)-th candidates by similarity, so
    they likely sit near the boundary of the top-K. For sorting, they split the
    candidates into ``n + 1`` equal parts by similarity. Both rules are applied to
    the current candidates of every round.

    Parameters
    ----------
    similarity
        Similarity of each document to the query (higher is more similar), such as
        the cosine similarity of their embeddings.
    """

    similarity: Mapping[int, float] | Sequence[float]

    def __call__(
        self, candidates: Sequence[int], n: int, k: int | None, rng: random.Random
    ) -> list[int]:
        """Return ``n`` candidates chosen by the selection or sorting rule."""
        ordered = sorted(candidates, key=lambda d: (-self.similarity[d], d))
        size = len(ordered)
        if k is None:
            positions = [round(i * size / (n + 1)) for i in range(1, n + 1)]
        else:
            start = min(max(k - 1, 0), size - n)
            positions = list(range(start, start + n))
        return [ordered[p] for p in positions]
