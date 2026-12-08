"""Run ListK plans on the first test queries of BEIR SciFact and score them (Figure 4).

Every query ranks the whole corpus (N = 5,183) for K = 10 and is scored against the
human relevance labels with Recall@10 and NDCG@10. Writes one JSON line per query to
``<out>/<config>.jsonl`` and provenance to ``<out>/<config>.run.json``.

Configurations:

- ``optimizer``: the plan ``listk.optimize`` chooses at recall target 1.0.
- ``lmpq``: LMPQ with the optimizer's pivot counts (4 for select, 6 for sort) and random pivots.
- ``lmpq-experiments``: LMPQ as in the paper's experiments: 16 pivots, 2 per call, early
  stopping, embedding-similarity pivots.
- ``lttopk``: LTTopK.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import listk
from listk.embeddings import embedding_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import write_run_json  # noqa: E402

K = 10


def derive_seed(seed: int, *names: object) -> int:
    """A reproducible integer seed for one named substep."""
    return random.Random(f"{seed}/" + "/".join(map(str, names))).getrandbits(32)


def load_scifact(data_dir: Path, num_queries: int):
    """Corpus texts and IDs, the first test queries, and their relevance labels."""
    doc_ids, texts = [], []
    with open(data_dir / "corpus.jsonl") as f:
        for line in f:
            doc = json.loads(line)
            doc_ids.append(doc["_id"])
            title = doc.get("title", "")
            texts.append(f"Title: {title} Content: {doc['text']}" if title else doc["text"])
    queries = {}
    with open(data_dir / "queries.jsonl") as f:
        for line in f:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]
    qrels: dict[str, dict[str, int]] = {}
    with open(data_dir / "qrels" / "test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    chosen = list(qrels)[:num_queries]
    return doc_ids, texts, [(q, queries[q]) for q in chosen], qrels


def recall_at_k(ranked: list[str], relevant: dict[str, int]) -> float:
    """Share of the relevant documents among the top K."""
    positives = {d for d, s in relevant.items() if s > 0}
    return len(positives & set(ranked[:K])) / len(positives)


def ndcg_at_k(ranked: list[str], relevant: dict[str, int]) -> float:
    """NDCG@K with the labels as gains."""
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:K]))
    ideal = sorted(relevant.values(), reverse=True)[:K]
    return dcg / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))


def make_plan(config: str, n: int) -> listk.Plan:
    """The plan for one configuration."""
    base = listk.optimize(n, K)
    if config == "optimizer":
        return base
    if config == "lmpq":
        return replace(base, aggregation="lmpq")
    if config == "lmpq-experiments":
        return replace(
            base, aggregation="lmpq", select_pivots=16, sort_pivots=16, physical_pivots=2
        )
    if config == "lttopk":
        return replace(base, aggregation="lttopk")
    raise ValueError(f"unknown config {config}")


def make_ranker(backend: str, devices: list[int], base_url: str | None):
    """The listwise ranker for one backend."""
    if backend == "vllm":
        from listk.rankers import VLLMRanker

        return VLLMRanker(devices=devices, gpu_memory_utilization=0.85)
    if backend == "openai":
        from listk.rankers import OpenAIRanker

        return OpenAIRanker(
            "castorini/rank_zephyr_7b_v1_full",
            base_url=base_url,
            api_key="none",
            max_concurrency=64,
        )
    raise ValueError(f"unknown backend {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--queries", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default=None, help="endpoint of the openai backend")
    args = parser.parse_args()
    started = datetime.now(UTC)
    args.out.mkdir(parents=True, exist_ok=True)
    doc_ids, texts, queries, qrels = load_scifact(args.data_dir, args.queries)
    plan = make_plan(args.config, len(texts))
    ranker = make_ranker(args.backend, args.devices, args.base_url)
    name = args.config if args.backend == "vllm" else f"{args.config}-{args.backend}"
    out_path = args.out / f"{name}.jsonl"
    with open(out_path, "w") as out:
        for qid, query in queries:
            t0 = time.time()
            pivots = "random"
            if args.config == "lmpq-experiments":
                pivots = embedding_similarity(texts, query)
            result = listk.run_plan(
                plan,
                texts,
                query,
                K,
                ranker,
                pivots=pivots,
                seed=derive_seed(args.seed, args.config, qid),
            )
            latency = time.time() - t0
            ranked = [doc_ids[i] for i in result.indices]
            record = {
                "qid": qid,
                "ranked": ranked,
                "recall_at_10": recall_at_k(ranked, qrels[qid]),
                "ndcg_at_10": ndcg_at_k(ranked, qrels[qid]),
                "llm_calls": result.llm_calls,
                "rounds": result.rounds,
                "latency_s": latency,
            }
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(
                f"{qid} recall={record['recall_at_10']:.2f} calls={result.llm_calls} "
                f"rounds={result.rounds} latency={latency:.1f}s",
                flush=True,
            )
    if hasattr(ranker, "close"):
        ranker.close()
    write_run_json(
        args.out / f"{name}.run.json",
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        started,
        {"plan": plan.__dict__, "model": "castorini/rank_zephyr_7b_v1_full"},
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
