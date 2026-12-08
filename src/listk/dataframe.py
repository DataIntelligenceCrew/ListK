"""The ``DataFrame.listk`` accessor: semantic ORDER BY and LIMIT K on pandas rows."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pandas as pd

from listk.api import sort, top_k
from listk.rankers.base import ListwiseRanker

__all__ = ["ListKAccessor"]


@pd.api.extensions.register_dataframe_accessor("listk")
class ListKAccessor:
    """Rank a DataFrame's rows by a natural-language criterion.

    Each row becomes one document. With a single column, the document is the cell's
    text; with several columns (all of them by default), it is a JSON object that maps
    each column name to the row's value.

    Examples
    --------
    >>> import listk  # registers the accessor
    >>> df.listk.top_k("Most positive review.", 10, ranker, columns="review")  # doctest: +SKIP
    >>> df.listk.sort("Best value for money.", ranker, columns=["title", "price"])  # doctest: +SKIP
    """

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def _documents(self, columns: str | Sequence[str] | None) -> list[str]:
        """One text per row: the cell's text for one column, else a JSON object."""
        if isinstance(columns, str):
            return self._frame[columns].astype(str).tolist()
        selected = self._frame if columns is None else self._frame[list(columns)]
        if len(selected.columns) == 1:
            return selected.iloc[:, 0].astype(str).tolist()
        cells = selected.astype(object).where(selected.notna(), None)
        names = [str(c) for c in cells.columns]
        return [
            json.dumps(dict(zip(names, row, strict=True)), ensure_ascii=False, default=str)
            for row in cells.itertuples(index=False, name=None)
        ]

    def top_k(
        self,
        query: str,
        k: int,
        ranker: ListwiseRanker,
        *,
        columns: str | Sequence[str] | None = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Return the ``k`` rows most relevant to ``query``, best first.

        ``columns`` names the column or columns to rank by (default: all); ``options``
        are passed to :func:`listk.top_k`.
        """
        indices = top_k(self._documents(columns), query, k, ranker, **options)
        return self._frame.iloc[indices]

    def sort(
        self,
        query: str,
        ranker: ListwiseRanker,
        *,
        columns: str | Sequence[str] | None = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Return all rows by relevance to ``query``, best first.

        ``columns`` is as in :meth:`top_k`; ``options`` are passed to :func:`listk.sort`.
        """
        indices = sort(self._documents(columns), query, ranker, **options)
        return self._frame.iloc[indices]
