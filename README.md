# ListK

![Listwise prompting, and the four plans ListK chooses from](https://raw.githubusercontent.com/DataIntelligenceCrew/ListK/main/docs/figures/framework.png)

![LTTopK, LMPQSelect, LMPQSort and LTFilter on a toy problem with N = 6, L = 3, K = 2](https://raw.githubusercontent.com/DataIntelligenceCrew/ListK/main/docs/figures/algorithms.png)

ListK is an implementation of semantic `ORDER BY ... LIMIT K` queries: ranking documents and tables by a natural-language criterion with listwise LLM rankers. Please refer to the paper for detailed analysis, and cite it if this library is useful.

> Jason Shin, Jiwon Chang, Fatemeh Nargesian. *ListK: Semantic ORDER BY and LIMIT K with Listwise Prompting.* arXiv:2603.17223, 2026. [arXiv](https://arxiv.org/abs/2603.17223)

```bibtex
@article{shin2026listk,
  title={ListK: Semantic ORDER BY and LIMIT K with Listwise Prompting},
  author={Shin, Jason and Chang, Jiwon and Nargesian, Fatemeh},
  journal={arXiv preprint arXiv:2603.17223},
  year={2026}
}
```

**Example:**
```python
import listk
from listk.rankers import VLLMRanker

ranker = VLLMRanker("castorini/rank_zephyr_7b_v1_full", devices=[0, 1, 2, 3])
abstracts = [...]  # list of strings
top = listk.top_k(abstracts, "The paper evaluates semantic operators in databases.", 10, ranker)
# top: indices into abstracts, most relevant first
```

## Install

```bash
pip install "listk[vllm]"        # local GPUs through vLLM
pip install "listk[openai]"      # any OpenAI-compatible API
```

Both include sentence-transformers, which LMPQ uses to choose pivots by embedding similarity (all-MiniLM-L6-v2). The rest (algorithms, optimizer, simulations) only needs pandas.

## Implementation & Usage

### Queries

```python
top = listk.top_k(docs, query, k, ranker)                     # ORDER BY ... LIMIT k, best first
everything = listk.sort(docs, query, ranker)                  # ORDER BY, all documents
top = listk.top_k(docs, query, k, ranker, recall_target=0.95) # allow the lossy filter
```

Each call picks the cheapest plan with the optimizer, assuming that LLM outputs are correct. Use `seed=` for reproducibility of random steps, and `pivots="random"` to set uniformly random pivots as opposed to the embedding distance heuristic.

For DataFrames, we add an accessor that ranks rows, referencing one or more columns.

```python
reviews.listk.top_k("The review is the most positive.", 5, ranker, columns="review")
reviews.listk.sort("The review is the most positive.", ranker, columns=["title", "review"])
```

### Plans and the optimizer

ListK plans the execution as follows:

1. (Optional) Lossily filter the candidates with LTFilter.
2. Use LTTopK for top-K selection & top-K sort, OR
3. Use LMPQSelect for top-K selection & LMPQSort for top-K sort.

`listk.optimize` chooses the plan and its parameters that minimize the expected number of LLM calls while meeting a recall target.

```python
plan = listk.optimize(n=5183, k=10, list_size=20, recall_target=0.95)
plan.aggregation, plan.survivors, plan.select_pivots, plan.sort_pivots, plan.estimated_calls
listk.estimate_cost(5183, 10, aggregation="lmpq", select_pivots=4, sort_pivots=6)
```

`listk.run_plan` runs any specified plan and reports the LLM calls and rounds spent to execute it.

```python
from dataclasses import replace

plan = replace(listk.optimize(len(docs), 10), aggregation="lmpq",
               select_pivots=16, sort_pivots=16, physical_pivots=2)
result = listk.run_plan(plan, docs, query, 10, ranker, seed=0)
result.indices, result.llm_calls, result.rounds
```

### Algorithms implemented

Not all algorithms return a fully ordered top-K.

| Algorithm | Returns | Paper |
| --- | --- | --- |
| `lttopk` | top K in order, by listwise tournaments | Algorithms 1, 2 |
| `lmpq_select` | top K, unordered, by multi-pivot quickselect | Algorithm 3 |
| `lmpq_sort` | full order, by multi-pivot quicksort | Algorithm 4 |
| `ltfilter` | the top S of each random bin | Algorithm 5 |
| `refine_top` | the first documents re-sorted by pairwise quicksort | Section 3.2 |

### LLM backends

ListK supports two LLM backends: local vLLM and any OpenAI-compatible API. Both backends use RankLLM's default listwise prompt and run all calls of one round of an algorithm in parallel.

| Backend | Runs | Parallelism |
| --- | --- | --- |
| `VLLMRanker(model, devices=[...])` | local models through vLLM | one engine per GPU |
| `OpenAIRanker(model, base_url=..., api_key=...)` | any OpenAI-compatible chat API | concurrent requests |

New backends can be implemented by subclassing `listk.ListwiseRanker` and implementing `rank(query, windows)`.

### Reproducibility

- [`benchmarks/figure3`](benchmarks/figure3) reproduces Figure 3: LLM calls against the number of pivots.
- [`benchmarks/scifact`](benchmarks/scifact) reproduces the SciFact experiments using RankZephyr.

This code release fixes a few formulas in the paper and fully specifies behavior that the paper leaves undefined, as listed in [`docs/errata.md`](docs/errata.md).

## License

MIT. The listwise prompt follows RankLLM and RankGPT (Apache 2.0); see [`NOTICE`](NOTICE).
