"""Summarize SciFact runs: mean Recall@10, NDCG@10, LLM calls, rounds and latency per config.

Reads ``<config>.jsonl`` files from the results directory and writes ``scifact_summary.csv``
and a Markdown table to standard output, next to the paper's Figure 4 values.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

#: Approximate values read from the paper's Figure 4 (human labels, RankZephyr, 25 queries).
PAPER = {"lmpq": (0.88, 0.84), "lttopk": (0.88, 0.85)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.results.glob("*.jsonl")):
        records = [json.loads(line) for line in path.open()]
        plan = json.loads((path.with_suffix(".run.json")).read_text())["plan"]
        rows.append(
            {
                "config": path.stem,
                "aggregation": plan["aggregation"],
                "queries": len(records),
                "recall_at_10": statistics.mean(r["recall_at_10"] for r in records),
                "ndcg_at_10": statistics.mean(r["ndcg_at_10"] for r in records),
                "llm_calls": statistics.mean(r["llm_calls"] for r in records),
                "rounds": statistics.mean(r["rounds"] for r in records),
                "latency_s": statistics.mean(r["latency_s"] for r in records),
                "total_latency_s": sum(r["latency_s"] for r in records),
            }
        )
    keys = list(rows[0])
    with open(args.results / "scifact_summary.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(str(row[k]) for k in keys) + "\n")
    header = ["Config", "Plan", "Recall@10", "NDCG@10", "Paper Recall / NDCG", "LLM calls"]
    header += ["Rounds", "Latency per query (s)"]
    print("| " + " | ".join(header) + " |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        paper = PAPER.get(row["aggregation"])
        ref = f"{paper[0]:.2f} / {paper[1]:.2f}" if paper else ""
        print(
            f"| {row['config']} | {row['aggregation']} | {row['recall_at_10']:.2f} | "
            f"{row['ndcg_at_10']:.2f} | {ref} | {row['llm_calls']:.0f} | {row['rounds']:.1f} | "
            f"{row['latency_s']:.1f} |"
        )


if __name__ == "__main__":
    main()
