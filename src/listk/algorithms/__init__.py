"""ListK's algorithms over a comparison oracle.

Example
-------
>>> import random
>>> from listk.algorithms import lmpq_select
>>> from listk.simulation import PerfectOracle
>>> scores = list(range(100))  # document i has relevance i
>>> sorted(lmpq_select(PerfectOracle(scores), range(100), k=3, rng=random.Random(0)))
[97, 98, 99]
"""

from listk.algorithms.lmpq import lmpq_select, lmpq_sort, refine_top
from listk.algorithms.pivots import PivotSelector, RandomPivots, SimilarityPivots
from listk.algorithms.tournament import ltfilter, lttopk

__all__ = [
    "PivotSelector",
    "RandomPivots",
    "SimilarityPivots",
    "lmpq_select",
    "lmpq_sort",
    "ltfilter",
    "lttopk",
    "refine_top",
]
