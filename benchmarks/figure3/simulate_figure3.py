"""Simulate LMPQSelect and LMPQSort under a perfect ranker over pivot counts (Figure 3).

Writes one row per trial to ``figure3_trials.csv``: algorithm, psi = K / N, pivots, trial
and the LLM calls used. Each trial draws its document scores and randomness from
``derive_rng(seed, ...)``.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from listk.algorithms import lmpq_select, lmpq_sort
from listk.oracle import CountingOracle
from listk.simulation import PerfectOracle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import write_run_json  # noqa: E402

HERE = Path(__file__).resolve().parent


def derive_rng(seed: int, *names: object) -> random.Random:
    """A random generator for one named substep of a seeded run."""
    return random.Random(f"{seed}/" + "/".join(map(str, names)))


def run_cell(args: tuple[str, float, int, int, int, int, int]) -> list[tuple]:
    """Run all trials of one (algorithm, psi, pivots) cell; return result rows."""
    algorithm, psi, pivots, n, list_size, trials, seed = args
    k = max(1, round(psi * n))
    rows = []
    for trial in range(trials):
        rng = derive_rng(seed, algorithm, psi, pivots, trial)
        scores = list(range(n))
        rng.shuffle(scores)
        oracle = CountingOracle(PerfectOracle(scores))
        if algorithm == "select":
            lmpq_select(oracle, range(n), k, list_size=list_size, pivots=pivots, rng=rng)
        else:
            lmpq_sort(oracle, range(n), list_size=list_size, pivots=pivots, rng=rng)
        rows.append((algorithm, psi, k, pivots, trial, oracle.calls, oracle.rounds))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--list-size", type=int, required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--psi", type=float, nargs="+", required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    started = datetime.now(UTC)
    pivot_range = range(1, args.list_size)
    cells = [("select", psi, p) for psi in args.psi for p in pivot_range]
    cells += [("sort", 1.0, p) for p in pivot_range]
    jobs = [(op, psi, p, args.n, args.list_size, args.trials, args.seed) for op, psi, p in cells]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_cell, jobs))
    with open(HERE / "figure3_trials.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algorithm", "psi", "k", "pivots", "trial", "llm_calls", "rounds"])
        for rows in results:
            writer.writerows(rows)
    write_run_json(HERE / "figure3_trials.run.json", vars(args), started)


if __name__ == "__main__":
    main()
