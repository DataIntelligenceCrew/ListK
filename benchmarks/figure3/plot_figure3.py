"""Plot simulated against predicted LLM calls by pivot count (Figure 3)."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from listk.optimizer import lmpq_select_cost, lmpq_sort_cost

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotting import COLORS, apply_style  # noqa: E402
from provenance import write_run_json  # noqa: E402

HERE = Path(__file__).resolve().parent
N, LIST_SIZE = 1000, 20
STEM = "pivotCount_vs_llmCalls"


def main() -> None:
    started = datetime.now(UTC)
    trials = pd.read_csv(HERE / "figure3_trials.csv")
    summary = (
        trials.groupby(["algorithm", "psi", "k", "pivots"])["llm_calls"]
        .agg(mean_calls="mean", sd_calls="std", trials="count")
        .reset_index()
    )
    summary["predicted_calls"] = [
        lmpq_select_cost(N, r.k, LIST_SIZE, r.pivots)
        if r.algorithm == "select"
        else lmpq_sort_cost(N, LIST_SIZE, r.pivots)
        for r in summary.itertuples()
    ]
    summary.to_csv(HERE / f"{STEM}.csv", index=False)

    apply_style()
    fig, (ax_select, ax_sort) = plt.subplots(1, 2, figsize=(7, 2.4))
    for psi, group in summary[summary.algorithm == "select"].groupby("psi"):
        color = COLORS[f"psi={psi:g}"]
        ax_select.plot(
            group.pivots, group.mean_calls, "o", ms=2.5, color=color, label=f"ψ = {psi:g}"
        )
        ax_select.plot(group.pivots, group.predicted_calls, "-", color=color, lw=0.8)
    sort = summary[summary.algorithm == "sort"]
    ax_sort.plot(sort.pivots, sort.mean_calls, "o", ms=2.5, color=COLORS["sort"], label="Simulated")
    ax_sort.plot(
        sort.pivots, sort.predicted_calls, "-", color=COLORS["sort"], lw=0.8, label="Predicted"
    )
    ax_select.set_ylim(0, 250)
    ax_sort.set_ylim(0, 1000)
    for ax, letter in ((ax_select, "(a) LMPQSelect"), (ax_sort, "(b) LMPQSort")):
        ax.set_xlabel("Pivot count (P)")
        ax.set_ylabel("LLM calls")
        ax.set_xticks(range(1, LIST_SIZE, 2))
        ax.text(0.0, 1.04, letter, transform=ax.transAxes, fontsize=8)
    ax_select.legend(frameon=False, loc="lower right")
    ax_sort.legend(frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(HERE / f"{STEM}.png")
    write_run_json(HERE / f"{STEM}.run.json", {"n": N, "list_size": LIST_SIZE}, started)

    best = summary.loc[summary.groupby(["algorithm", "psi"]).mean_calls.idxmin()]
    print(
        best[["algorithm", "psi", "pivots", "mean_calls", "predicted_calls"]].to_string(index=False)
    )
    summary["rel_error"] = (summary.mean_calls - summary.predicted_calls) / summary.predicted_calls
    near = summary[summary.pivots.between(2, 12)]
    print(near.groupby(["algorithm", "psi"]).rel_error.agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
