"""Cost models and the plan optimizer of Sections 3.3 and 4.

Example
-------
>>> from listk.optimizer import optimize
>>> plan = optimize(n=5000, k=10, list_size=20, recall_target=0.9)
>>> plan.aggregation, plan.survivors, plan.select_pivots, plan.sort_pivots
('lmpq', 1, 4, 6)
"""

from listk.optimizer.cost import (
    best_select_pivots,
    best_sort_pivots,
    lmpq_select_cost,
    lmpq_sort_cost,
    ltfilter_cost,
    ltfilter_output_size,
    ltfilter_recall,
    lttopk_cost,
)
from listk.optimizer.plan import Aggregation, Plan, estimate_cost, optimize

__all__ = [
    "Aggregation",
    "Plan",
    "best_select_pivots",
    "best_sort_pivots",
    "estimate_cost",
    "lmpq_select_cost",
    "lmpq_sort_cost",
    "ltfilter_cost",
    "ltfilter_output_size",
    "ltfilter_recall",
    "lttopk_cost",
    "optimize",
]
