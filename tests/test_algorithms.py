import random

import pytest

from listk.algorithms import (
    SimilarityPivots,
    lmpq_select,
    lmpq_sort,
    ltfilter,
    lttopk,
    refine_top,
)
from listk.oracle import CountingOracle
from listk.simulation import NoisyOracle, PerfectOracle

SIZES = [1, 2, 5, 19, 20, 21, 57, 300]


def scores_for(n, seed):
    rng = random.Random(seed)
    values = list(range(n))
    rng.shuffle(values)
    return values


def true_order(scores):
    return sorted(range(len(scores)), key=lambda d: -scores[d])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", range(5))
def test_lttopk_returns_exact_ordered_top_k(n, seed):
    scores = scores_for(n, seed)
    for k in {1, 3, 10, n}:
        got = lttopk(PerfectOracle(scores), range(n), k, list_size=5, rng=random.Random(seed))
        assert got == true_order(scores)[:k]


def test_lttopk_matches_figure_2a():
    # N = 6, L = 3, K = 2; larger number = more relevant.
    docs = [2, 6, 4, 5, 1, 3]
    oracle = CountingOracle(PerfectOracle({d: d for d in docs}))
    assert lttopk(oracle, docs, 2, list_size=3, rng=random.Random(0)) == [6, 5]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "pivots,physical,early",
    [(4, 4, True), (16, 2, True), (16, 2, False), (6, 3, True), (1, 1, True)],
)
def test_lmpq_select_returns_exact_top_k(n, seed, pivots, physical, early):
    scores = scores_for(n, seed)
    for k in {1, 3, 10, n}:
        got = lmpq_select(
            PerfectOracle(scores),
            range(n),
            k,
            list_size=20,
            pivots=pivots,
            physical_pivots=physical,
            early_stopping=early,
            rng=random.Random(seed),
        )
        assert len(got) == min(k, n) == len(set(got))
        assert set(got) == set(true_order(scores)[:k])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("pivots,physical", [(6, 6), (16, 2), (1, 1), (19, 19)])
def test_lmpq_sort_returns_exact_order(n, seed, pivots, physical):
    scores = scores_for(n, seed)
    got = lmpq_sort(
        PerfectOracle(scores),
        range(n),
        pivots=pivots,
        physical_pivots=physical,
        rng=random.Random(seed),
    )
    assert got == true_order(scores)


def test_pairwise_sort_and_refine():
    scores = scores_for(40, 1)
    oracle = CountingOracle(PerfectOracle(scores))
    assert lmpq_sort(oracle, range(40), list_size=2, pivots=1, rng=random.Random(0)) == true_order(
        scores
    )
    shuffled_head = true_order(scores)[:10][::-1] + true_order(scores)[10:]
    assert refine_top(PerfectOracle(scores), shuffled_head, 10, rng=random.Random(0)) == true_order(
        scores
    )


@pytest.mark.parametrize("seed", range(20))
def test_noisy_ranker_outputs_are_valid(seed):
    n = 300
    scores = [random.Random(seed * 1000 + i).random() for i in range(n)]
    oracle = NoisyOracle(scores, sigma=0.2, rng=random.Random(seed))
    got = lmpq_select(oracle, range(n), 10, pivots=16, physical_pivots=2, rng=random.Random(seed))
    assert len(got) == len(set(got)) == 10
    assert sorted(lmpq_sort(oracle, range(n), rng=random.Random(seed))) == list(range(n))
    assert len(set(lttopk(oracle, range(n), 10, rng=random.Random(seed)))) == 10


def test_ltfilter_keeps_s_per_bin():
    n, size, s = 100, 20, 3
    scores = scores_for(n, 0)
    kept = ltfilter(PerfectOracle(scores), range(n), s, list_size=size, rng=random.Random(0))
    assert len(kept) == len(set(kept)) == s * 5
    assert true_order(scores)[0] in kept


def test_ltfilter_matches_figure_2d_counts():
    docs = [2, 1, 3, 6, 4, 5]
    kept = ltfilter(PerfectOracle({d: d for d in docs}), docs, 2, list_size=3, rng=random.Random(0))
    assert len(kept) == 4 and 6 in kept


def test_same_seed_same_output_with_noise():
    scores = [random.Random(i).random() for i in range(200)]
    runs = [
        lmpq_select(
            NoisyOracle(scores, 0.3, random.Random(1)), range(200), 10, rng=random.Random(2)
        )
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_similarity_pivots_rules():
    sim = list(range(100))  # doc i has similarity i
    selector = SimilarityPivots(sim)
    rng = random.Random(0)
    assert selector(list(range(100)), 4, 10, rng) == [90, 89, 88, 87]  # 10th..13th most similar
    assert selector(list(range(100)), 3, None, rng) == [74, 49, 24]  # ranks 25, 50, 75
    assert selector(list(range(30)), 4, 29, rng) == [3, 2, 1, 0]  # clamped at the end


def test_similarity_pivots_give_exact_results():
    scores = scores_for(300, 3)
    selector = SimilarityPivots(scores)
    got = lmpq_select(
        PerfectOracle(scores), range(300), 10, pivot_selector=selector, rng=random.Random(0)
    )
    assert set(got) == set(true_order(scores)[:10])
    assert lmpq_sort(PerfectOracle(scores), range(300), pivot_selector=selector) == true_order(
        scores
    )


def test_invalid_pivot_settings_raise():
    with pytest.raises(ValueError):
        lmpq_select(PerfectOracle([0, 1]), [0, 1], 1, list_size=4, pivots=4)
    with pytest.raises(ValueError):
        lmpq_sort(PerfectOracle([0, 1]), [0, 1], pivots=2, physical_pivots=3)


def test_lmpq_select_matches_figure_2b():
    # N = 6, L = 3, K = 2, pivots {2, 6}: one pivot call, four bucket calls of two pivots and
    # one non-pivot, then one call on the straddling bucket {4, 5, 3}.
    docs = [2, 6, 4, 5, 1, 3]
    oracle = CountingOracle(PerfectOracle({d: d for d in docs}))
    fixed = lambda candidates, n, k, rng: [2, 6]  # noqa: E731
    got = lmpq_select(
        oracle, docs, 2, list_size=3, pivots=2, pivot_selector=fixed, rng=random.Random(0)
    )
    assert set(got) == {5, 6}
    assert oracle.calls == 6
