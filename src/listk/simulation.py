"""Simulated rankers for testing, cost measurement and the paper's simulations.

The paper's analysis (Section 4) assumes a perfect ranker that returns the ground-truth
order of every window. :class:`PerfectOracle` is that ranker; :class:`NoisyOracle`
adds Gaussian noise to the scores of each call.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = ["NoisyOracle", "PerfectOracle"]


@dataclass
class PerfectOracle:
    """Rank each window by a fixed relevance score per document (higher is better).

    Ties are broken by document ID, so the order is total and deterministic.
    """

    scores: Mapping[int, float] | Sequence[float]

    def __call__(
        self,
        windows: Sequence[Sequence[int]],
        hints: Sequence[Sequence[int] | None] | None = None,
    ) -> list[list[int]]:
        """Return each window sorted by descending score."""
        return [sorted(w, key=lambda d: (-self.scores[d], d)) for w in windows]


@dataclass
class NoisyOracle:
    """Rank each window by its score plus fresh Gaussian noise per call and document."""

    scores: Mapping[int, float] | Sequence[float]
    sigma: float
    rng: random.Random = field(default_factory=random.Random)

    def __call__(
        self,
        windows: Sequence[Sequence[int]],
        hints: Sequence[Sequence[int] | None] | None = None,
    ) -> list[list[int]]:
        """Return each window sorted by descending noisy score."""
        ranked = []
        for w in windows:
            noisy = {d: self.scores[d] + self.rng.gauss(0.0, self.sigma) for d in w}
            ranked.append(sorted(w, key=lambda d: -noisy[d]))
        return ranked
