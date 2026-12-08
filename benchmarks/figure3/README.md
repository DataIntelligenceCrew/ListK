# Figure 3

Reproduces Figure 3 of the paper: LLM calls of LMPQSelect and LMPQSort against the number of pivots, with a perfect ranker, N = 1,000 and list size 20. The best pivot counts are 4 for LMPQSelect and 6 for LMPQSort, as the cost models predict.

Run from the repository root:

1. Simulate (5,000 trials per pivot count).

   ```bash
   uv run python benchmarks/figure3/simulate_figure3.py --n 1000 --list-size 20 --trials 5000 --seed 0 --psi 0.001 0.01 0.1 0.5 --workers 15
   ```

2. Plot.

   ```bash
   uv run --group benchmarks python benchmarks/figure3/plot_figure3.py
   ```

The plot is `pivotCount_vs_llmCalls.png`, from `pivotCount_vs_llmCalls.csv`; `figure3_trials.csv` holds every trial.
