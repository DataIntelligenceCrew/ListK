"""The listwise ranker interface that every backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from listk.oracle import Oracle, repair_permutation

__all__ = ["ListwiseRanker", "Window"]

#: One listwise call: passage texts, and the known order of some of them (0-based
#: positions, best first) or ``None``.
Window = tuple[list[str], list[int] | None]


class ListwiseRanker(ABC):
    """Rank windows of passages against a query with listwise LLM calls.

    A backend receives every window of one round at once and may rank them in
    parallel, for example on several GPUs.
    """

    @abstractmethod
    def rank(self, query: str, windows: Sequence[Window]) -> list[list[int]]:
        """Rank each window's passages by relevance to ``query``.

        Returns
        -------
        list of list of int
            For each window, the 0-based positions of its passages, most relevant first.
        """

    def oracle(self, query: str, documents: Sequence[str]) -> Oracle:
        """Return an oracle that ranks document IDs (indices into ``documents``)."""

        def rank_ids(
            windows: Sequence[Sequence[int]],
            hints: Sequence[Sequence[int] | None] | None = None,
        ) -> list[list[int]]:
            hints = hints or [None] * len(windows)
            requests: list[Window] = []
            for ids, hint in zip(windows, hints, strict=True):
                position = {doc: i for i, doc in enumerate(ids)}
                hint_positions = [position[d] for d in hint] if hint else None
                requests.append(([documents[d] for d in ids], hint_positions))
            rankings = self.rank(query, requests)
            return [
                repair_permutation(ids, [ids[p] for p in ranked if 0 <= p < len(ids)])
                for ids, ranked in zip(windows, rankings, strict=True)
            ]

        return rank_ids
