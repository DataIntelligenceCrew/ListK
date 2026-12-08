"""Semantic top-K and ORDER BY over a list of documents.

:func:`top_k` and :func:`sort` let the optimizer choose a plan; :func:`run_plan` runs a
given plan and reports the LLM calls it used.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from listk.algorithms import (
    PivotSelector,
    RandomPivots,
    SimilarityPivots,
    lmpq_select,
    lmpq_sort,
    ltfilter,
    lttopk,
    refine_top,
)
from listk.embeddings import DEFAULT_EMBEDDING_MODEL, embedding_similarity
from listk.optimizer import Plan, optimize
from listk.oracle import CountingOracle
from listk.rankers.base import ListwiseRanker

__all__ = ["PivotChoice", "Result", "run_plan", "sort", "top_k"]

#: ``"random"``, ``"similarity"`` (embedding similarity to the query), precomputed
#: similarities per document, or a custom :class:`~listk.algorithms.PivotSelector`.
PivotChoice = (
    Literal["random", "similarity"] | Sequence[float] | Mapping[int, float] | PivotSelector
)


@dataclass(frozen=True)
class Result:
    """The outcome of a plan.

    Attributes
    ----------
    indices
        Indices of the returned documents, most relevant first.
    plan
        The plan that ran.
    llm_calls
        Listwise LLM calls made.
    rounds
        Rounds of LLM calls; the calls within a round ran as one parallel batch.
    """

    indices: list[int]
    plan: Plan
    llm_calls: int
    rounds: int


def _check_inputs(documents: Sequence[str], k: int) -> None:
    """Raise on empty input or a non-positive ``k``."""
    if not documents:
        raise ValueError("documents must not be empty")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def _pivot_selector(
    choice: PivotChoice, documents: Sequence[str], query: str, embedding_model: str
) -> PivotSelector:
    """Resolve a pivot choice into a selector."""
    if choice == "random":
        return RandomPivots()
    if choice == "similarity":
        return SimilarityPivots(embedding_similarity(documents, query, embedding_model))
    if isinstance(choice, (Sequence, Mapping)) and not isinstance(choice, str):
        return SimilarityPivots(choice)
    if callable(choice):
        return choice
    raise ValueError(f"unknown pivot choice {choice!r}")


def run_plan(
    plan: Plan,
    documents: Sequence[str],
    query: str,
    k: int,
    ranker: ListwiseRanker,
    *,
    pivots: PivotChoice = "similarity",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    refine: int = 10,
    seed: int | None = None,
) -> Result:
    """Run ``plan`` to find the top ``k`` of ``documents`` for ``query``.

    The plan filters with LTFilter if it has survivors, then returns LTTopK's answer, or
    LMPQSelect's top ``k`` sorted by LMPQSort. After LMPQSort, the first ``refine``
    documents are re-sorted by pairwise quicksort (Section 3.2; 0 turns this off).

    Parameters
    ----------
    plan
        The physical plan, usually from :func:`listk.optimizer.optimize`.
    documents
        Document texts.
    query
        Natural-language ranking criterion.
    k
        Number of documents to return; ``k >= len(documents)`` sorts all of them.
    ranker
        The listwise ranker backend.
    pivots
        How LMPQ chooses pivots. By default, by embedding similarity to the query, as in
        the paper's experiments (Section 3.2); ``"random"`` is uniform sampling, which the
        cost models assume.
    embedding_model
        Sentence-transformers model for ``pivots="similarity"``.
    refine
        Number of leading documents re-sorted pairwise after LMPQSort.
    seed
        Seed for every random choice; the same seed and ranker answers give the same result.

    Returns
    -------
    Result
        Indices of the top ``k`` documents, most relevant first, with call counts.
    """
    _check_inputs(documents, k)
    k = min(k, len(documents))
    rng = random.Random(seed)
    oracle = CountingOracle(ranker.oracle(query, documents))
    ids: list[int] = list(range(len(documents)))
    if plan.survivors is not None:
        ids = ltfilter(oracle, ids, plan.survivors, list_size=plan.list_size, rng=rng)
        if len(ids) < k:
            raise ValueError(
                f"the plan's filter keeps {len(ids)} documents, fewer than k={k}; "
                "raise its survivors or drop the filter"
            )
    if plan.aggregation == "lttopk":
        indices = lttopk(oracle, ids, k, list_size=plan.list_size, rng=rng)
    else:
        selector = _pivot_selector(pivots, documents, query, embedding_model)
        top = ids
        if k < len(ids):
            top = lmpq_select(
                oracle,
                ids,
                k,
                list_size=plan.list_size,
                pivots=plan.select_pivots,
                physical_pivots=_physical(plan, plan.select_pivots),
                early_stopping=plan.early_stopping,
                pivot_selector=selector,
                rng=rng,
            )
        indices = lmpq_sort(
            oracle,
            top,
            list_size=plan.list_size,
            pivots=plan.sort_pivots,
            physical_pivots=_physical(plan, plan.sort_pivots),
            pivot_selector=selector,
            rng=rng,
        )
        if refine > 1:
            indices = refine_top(oracle, indices, refine, rng=rng)
    return Result(indices[:k], plan, oracle.calls, oracle.rounds)


def _physical(plan: Plan, pivots: int) -> int:
    """Physical pivots for an algorithm with ``pivots`` logical pivots."""
    return min(plan.physical_pivots or pivots, pivots)


def top_k(
    documents: Sequence[str],
    query: str,
    k: int,
    ranker: ListwiseRanker,
    *,
    recall_target: float = 1.0,
    list_size: int = 20,
    plan: Plan | None = None,
    pivots: PivotChoice = "similarity",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    refine: int = 10,
    seed: int | None = None,
) -> list[int]:
    """Return the indices of the ``k`` documents most relevant to ``query``, best first.

    This is ``SELECT * FROM documents ORDER BY "<query>" LIMIT k``. Unless a ``plan`` is
    given, the optimizer chooses the plan with the fewest expected LLM calls that meets
    ``recall_target``; the default 1.0 rules out the lossy filter.

    Parameters
    ----------
    documents
        Document texts.
    query
        Natural-language ranking criterion.
    k
        Number of documents to return.
    ranker
        The listwise ranker backend.
    recall_target
        Minimum expected share of the true top-K to return, in (0, 1].
    list_size
        Documents per LLM call (L); the paper's default is 20.
    plan
        A plan to run instead of the optimizer's choice.
    pivots, embedding_model, refine, seed
        See :func:`run_plan`.

    Returns
    -------
    list of int
        Indices into ``documents``, most relevant first.

    Examples
    --------
    >>> from listk import top_k
    >>> from listk.rankers import VLLMRanker
    >>> ranker = VLLMRanker()  # doctest: +SKIP
    >>> top_k(reviews, "The review is the most positive.", 10, ranker)  # doctest: +SKIP
    """
    _check_inputs(documents, k)
    chosen = plan or optimize(len(documents), k, list_size=list_size, recall_target=recall_target)
    result = run_plan(
        chosen,
        documents,
        query,
        k,
        ranker,
        pivots=pivots,
        embedding_model=embedding_model,
        refine=refine,
        seed=seed,
    )
    return result.indices


def sort(
    documents: Sequence[str],
    query: str,
    ranker: ListwiseRanker,
    *,
    list_size: int = 20,
    plan: Plan | None = None,
    pivots: PivotChoice = "similarity",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    refine: int = 10,
    seed: int | None = None,
) -> list[int]:
    """Return the indices of all ``documents`` by relevance to ``query``, best first.

    This is ``SELECT * FROM documents ORDER BY "<query>"``: :func:`top_k` with K = N.
    """
    return top_k(
        documents,
        query,
        len(documents),
        ranker,
        list_size=list_size,
        plan=plan,
        pivots=pivots,
        embedding_model=embedding_model,
        refine=refine,
        seed=seed,
    )
