"""ListK: semantic ORDER BY and LIMIT K with listwise LLM rankers.

Implements the algorithms, cost models and plan optimizer of Shin, Chang and Nargesian,
"ListK: Semantic ORDER BY and LIMIT K with Listwise Prompting" (arXiv:2603.17223).

Example
-------
>>> import listk
>>> from listk.rankers import VLLMRanker
>>> ranker = VLLMRanker("castorini/rank_zephyr_7b_v1_full", devices=[0, 1])  # doctest: +SKIP
>>> listk.top_k(abstracts, "The paper studies semantic operators.", 10, ranker)  # doctest: +SKIP
[412, 7, 1093, ...]
>>> plan = listk.optimize(n=5000, k=10, recall_target=0.95)
>>> plan.aggregation, plan.survivors
('lmpq', 1)
>>> df.listk.top_k("The review is the most positive.", 5, ranker, column="review")  # doctest: +SKIP
"""

from listk import dataframe as _dataframe  # noqa: F401  (registers DataFrame.listk)
from listk.api import PivotChoice, Result, run_plan, sort, top_k
from listk.optimizer import Plan, estimate_cost, optimize
from listk.rankers import ListwiseRanker

__all__ = [
    "ListwiseRanker",
    "PivotChoice",
    "Plan",
    "Result",
    "estimate_cost",
    "optimize",
    "run_plan",
    "sort",
    "top_k",
]
