# SciFact

Reproduces the paper's SciFact experiments (Figure 4) using RankZephyr: the first 25 SciFact test queries, each ranking all 5,183 abstracts, K = 10, list size 20.

| Plan | Recall@10 | NDCG@10 | LLM calls per query |
| --- | --- | --- | --- |
| LTTopK, as chosen by `listk.optimize` | 0.84 | 0.82 | 283 |
| LMPQ with the paper's experimental settings (16 pivots, 2 per call, early stopping) | 0.82 | 0.81 | 381 |

Run from the repository root, with the SciFact BEIR files in `$SCIFACT_DIR`:

1. Install the vLLM backend.

   ```bash
   uv sync --extra vllm
   ```

2. Run both plans (one vLLM engine per listed GPU).

   ```bash
   uv run python benchmarks/scifact/run_scifact.py --data-dir $SCIFACT_DIR --config optimizer --backend vllm --devices 0 1 2 3 4 --queries 25 --seed 0 --out $OUT_DIR
   ```

   ```bash
   uv run python benchmarks/scifact/run_scifact.py --data-dir $SCIFACT_DIR --config lmpq-experiments --backend vllm --devices 0 1 2 3 4 --queries 25 --seed 0 --out $OUT_DIR
   ```

3. Summarize.

   ```bash
   uv run python benchmarks/scifact/summarize_scifact.py $OUT_DIR
   ```

`results/<config>.jsonl` holds each query's top 10, scores, LLM calls and latency; `results/scifact_summary.csv` the table above.
