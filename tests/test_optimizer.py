import random
import statistics

import pytest

from listk.algorithms import lmpq_select, lmpq_sort, ltfilter, lttopk
from listk.optimizer import (
    best_select_pivots,
    best_sort_pivots,
    estimate_cost,
    lmpq_select_cost,
    lmpq_sort_cost,
    ltfilter_output_size,
    ltfilter_recall,
    lttopk_cost,
    optimize,
)
from listk.oracle import CountingOracle
from listk.simulation import PerfectOracle


def mean_calls(run, n, trials):
    calls = []
    for t in range(trials):
        rng = random.Random(t)
        scores = list(range(n))
        rng.shuffle(scores)
        oracle = CountingOracle(PerfectOracle(scores))
        run(oracle, rng)
        calls.append(oracle.calls)
    return statistics.mean(calls)


def test_optimal_pivots_match_paper_at_list_size_20():
    assert best_sort_pivots(20) == 6
    assert best_select_pivots(10**6, 10, 20) == 4


@pytest.mark.parametrize("n,k", [(1000, 10), (1000, 100), (300, 300), (5000, 1)])
def test_lttopk_cost_matches_simulation(n, k):
    measured = mean_calls(lambda o, rng: lttopk(o, range(n), k, rng=rng), n, 5)
    assert measured == pytest.approx(lttopk_cost(n, k, 20), rel=0.1)


@pytest.mark.parametrize("pivots", [2, 4, 8])
def test_lmpq_select_cost_matches_simulation(pivots):
    measured = mean_calls(
        lambda o, rng: lmpq_select(o, range(1000), 10, pivots=pivots, rng=rng), 1000, 100
    )
    assert measured == pytest.approx(lmpq_select_cost(1000, 10, 20, pivots), rel=0.1)


@pytest.mark.parametrize("pivots", [4, 6, 8])
def test_lmpq_sort_cost_matches_simulation(pivots):
    measured = mean_calls(
        lambda o, rng: lmpq_sort(o, range(1000), pivots=pivots, rng=rng), 1000, 20
    )
    assert measured == pytest.approx(lmpq_sort_cost(1000, 20, pivots), rel=0.1)


@pytest.mark.parametrize("n,k,s", [(2000, 10, 1), (2000, 50, 1), (2000, 50, 2), (1000, 100, 3)])
def test_ltfilter_recall_matches_simulation(n, k, s):
    hits = []
    for t in range(300):
        rng = random.Random(t)
        kept = set(ltfilter(PerfectOracle(range(n)), range(n), s, rng=rng))
        hits.append(len(kept & set(range(n - k, n))) / k)
    assert statistics.mean(hits) == pytest.approx(ltfilter_recall(n, k, 20, s), abs=0.02)


def test_ltfilter_recall_is_a_probability_and_grows_with_survivors():
    for n, k in [(100, 1), (5000, 10), (500, 200)]:
        values = [ltfilter_recall(n, k, 20, s) for s in range(1, 20)]
        assert all(0 <= v <= 1 for v in values)
        assert values == sorted(values)


def test_default_target_never_filters_and_full_sort_never_filters():
    assert optimize(5000, 10).survivors is None
    assert optimize(256, 256, recall_target=0.5).survivors is None
    assert optimize(256, 256).aggregation == "lmpq"


def test_low_target_on_large_corpus_filters():
    # LTFilter with S = 1 costs what LTTopK's first tournament round costs, so it pays off
    # before LMPQ; on a tie the optimizer keeps the plan with full recall.
    plan = optimize(50_000, 200, recall_target=0.9)
    assert plan.survivors is not None and plan.aggregation == "lmpq"
    assert plan.estimated_recall >= 0.9
    assert plan.estimated_calls < optimize(50_000, 200).estimated_calls
    assert optimize(100_000, 10, recall_target=0.9).survivors is None


def test_chosen_plan_is_cheapest():
    plan = optimize(5000, 50, recall_target=0.95)
    for aggregation in ("lttopk", "lmpq"):
        assert plan.estimated_calls <= estimate_cost(5000, 50, aggregation=aggregation) + 1e-9


def test_invalid_targets_raise():
    with pytest.raises(ValueError):
        optimize(100, 10, recall_target=0)
    with pytest.raises(ValueError):
        optimize(0, 10)


@pytest.mark.parametrize("n", [1, 2, 19, 20, 21, 39, 41, 63, 100, 999])
@pytest.mark.parametrize("s", [1, 3, 5, 19])
def test_ltfilter_output_size_is_exact(n, s):
    kept = ltfilter(PerfectOracle(range(n)), range(n), s, list_size=20, rng=random.Random(0))
    assert len(kept) == ltfilter_output_size(n, 20, s)


def test_filter_plans_always_keep_k():
    for n in range(21, 400, 7):
        for k in (1, 5, 10, 20, 50):
            if k >= n:
                continue
            for target in (0.5, 0.8, 0.95):
                plan = optimize(n, k, recall_target=target)
                if plan.survivors is not None:
                    assert ltfilter_output_size(n, 20, plan.survivors) >= k
