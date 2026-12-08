import json
import random

import pandas as pd
import pytest

import listk
from listk.rankers import ListwiseRanker, build_messages, parse_ranking


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    """Stand in for the sentence-transformers model: similarity = the number in the text."""
    calls = []

    def similarity(documents, query, model):
        calls.append(model)
        return [float(d.split()[-1]) if d.split() else 0.0 for d in documents]

    monkeypatch.setattr("listk.api.embedding_similarity", similarity)
    return calls


class ScoreRanker(ListwiseRanker):
    """Ranks passages by the number they contain (a perfect ranker over texts)."""

    def __init__(self):
        self.windows = []

    def rank(self, query, windows):
        self.windows.extend(windows)
        return [sorted(range(len(p)), key=lambda i: -int(p[i].split()[-1])) for p, _ in windows]


def corpus(n, seed=0):
    values = list(range(n))
    random.Random(seed).shuffle(values)
    return [f"document {v}" for v in values], values


@pytest.mark.parametrize(
    "n,k,target", [(500, 10, 1.0), (500, 10, 0.9), (2000, 50, 0.9), (60, 60, 1.0), (7, 3, 1.0)]
)
def test_top_k_returns_true_top_k_in_order(n, k, target):
    docs, values = corpus(n)
    got = listk.top_k(docs, "largest number", k, ScoreRanker(), recall_target=target, seed=1)
    expected = sorted(range(n), key=lambda i: -values[i])[:k]
    if target == 1.0:
        assert got == expected
    else:
        assert len(got) == k and len(set(got)) == k


def test_sort_returns_full_order_and_k_above_n_clamps():
    docs, values = corpus(100)
    expected = sorted(range(100), key=lambda i: -values[i])
    assert listk.sort(docs, "q", ScoreRanker(), seed=0) == expected
    assert listk.top_k(docs, "q", 500, ScoreRanker(), seed=0) == expected


def test_run_plan_with_experiment_pivots_and_similarity():
    docs, values = corpus(1000)
    plan = listk.optimize(1000, 10)
    from dataclasses import replace

    experiment = replace(
        plan, aggregation="lmpq", select_pivots=16, sort_pivots=16, physical_pivots=2
    )
    result = listk.run_plan(experiment, docs, "q", 10, ScoreRanker(), pivots=values, seed=3)
    assert result.indices == sorted(range(1000), key=lambda i: -values[i])[:10]
    assert result.llm_calls > 0 and result.rounds > 0


def test_pivot_hints_reach_the_ranker():
    docs, _ = corpus(300)
    ranker = ScoreRanker()
    plan = listk.Plan("lmpq", None, 4, 6, 20, 0.0, 1.0)
    listk.run_plan(plan, docs, "q", 10, ranker, seed=0)
    hinted = [w for w in ranker.windows if w[1]]
    assert hinted and all(len(h) == 4 for _, h in hinted)
    assert all(len(p) <= 20 for p, _ in ranker.windows)


def test_dataframe_accessor():
    docs, values = corpus(80)
    frame = pd.DataFrame({"text": docs, "other": range(80)})
    top = frame.listk.top_k("q", 5, ScoreRanker(), columns="text", seed=0)
    assert list(top.index) == sorted(range(80), key=lambda i: -values[i])[:5]
    assert len(frame.listk.sort("q", ScoreRanker(), columns="text")) == 80


def test_dataframe_rows_as_json():
    frame = pd.DataFrame(
        {
            "title": ["A | b: c", "Café"],
            "price": [3, None],
            "when": pd.to_datetime(["2026-01-02"] * 2),
        }
    )
    documents = frame.listk._documents(["title", "price"])
    assert [json.loads(d) for d in documents] == [
        {"title": "A | b: c", "price": 3.0},
        {"title": "Café", "price": None},
    ]
    assert "Café" in documents[1]
    assert json.loads(frame.listk._documents(None)[0])["when"] == "2026-01-02 00:00:00"
    assert frame.listk._documents(["title"]) == ["A | b: c", "Café"]


def test_same_seed_same_result():
    docs, _ = corpus(400)
    runs = [
        listk.run_plan(listk.optimize(400, 20), docs, "q", 20, ScoreRanker(), seed=5)
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        listk.top_k([], "q", 1, ScoreRanker())
    with pytest.raises(ValueError):
        listk.top_k(["a"], "q", 0, ScoreRanker())


def test_prompt_follows_rankllm_template():
    messages = build_messages("q [1]", ["alpha [3] beta", "gamma " * 400], hint=[1, 0])
    assert messages[0]["content"].startswith("You are RankLLM")
    user = messages[1]["content"]
    assert user.startswith("I will provide you with 2 passages")
    assert "search query: q (1).\n[1] alpha (3) beta\n[2] gamma" in user
    assert user.count("gamma") == 300
    assert user.endswith("The known partial ordering is: [2] > [1]")


def test_parse_ranking_repairs_output():
    assert parse_ranking("[2] > [1] > [3]", 3) == [1, 0, 2]
    assert parse_ranking("[3] > [3] > [9] > [1]", 4) == [2, 0, 1, 3]
    assert parse_ranking("no idea", 2) == [0, 1]


def test_filtered_top_k_returns_k_on_short_corpora():
    for n, k in [(63, 20), (21, 10), (41, 20)]:
        docs, _ = corpus(n)
        got = listk.top_k(docs, "q", k, ScoreRanker(), recall_target=0.5, seed=0)
        assert len(got) == len(set(got)) == k


def test_user_plan_whose_filter_keeps_too_few_raises():
    docs, _ = corpus(100)
    plan = listk.Plan("lttopk", 1, 4, 6, 20, 0.0, 0.5)
    with pytest.raises(ValueError, match="filter keeps"):
        listk.run_plan(plan, docs, "q", 10, ScoreRanker())


def test_non_integer_k_raises():
    with pytest.raises(ValueError):
        listk.top_k(["a", "b"], "q", 1.0, ScoreRanker())


def test_bad_pivot_selector_raises():
    docs, _ = corpus(100)
    plan = listk.Plan("lmpq", None, 4, 6, 20, 0.0, 1.0)
    with pytest.raises(ValueError, match="pivot selector"):
        listk.run_plan(plan, docs, "q", 5, ScoreRanker(), pivots=lambda c, n, k, rng: [c[0]] * n)


def test_vllm_ranker_rejects_empty_devices():
    from listk.rankers import VLLMRanker

    with pytest.raises(ValueError):
        VLLMRanker(devices=[])


def test_lmpq_uses_embedding_pivots_by_default(fake_embeddings):
    docs, values = corpus(300)
    plan = listk.Plan("lmpq", None, 4, 6, 20, 0.0, 1.0)
    result = listk.run_plan(plan, docs, "q", 10, ScoreRanker(), seed=0)
    assert fake_embeddings == ["sentence-transformers/all-MiniLM-L6-v2"]
    assert result.indices == sorted(range(300), key=lambda i: -values[i])[:10]
    listk.run_plan(plan, docs, "q", 10, ScoreRanker(), pivots="random", seed=0)
    assert len(fake_embeddings) == 1
