# Implementation notes

This library fixes certain implementation details that our paper leaves undefined, as listed below. We also correct two cost and recall formulas.

## Algorithms

| Paper | Library |
| --- | --- |
| Alg. 3, 4: choosing pivots | Pivots are drawn from the current candidates, and they take their place in the output like any other document (Figure 2b). |
| Alg. 1, 2: comparison graph | A ranked bin records every pairwise outcome it implies, which yields the runner-up candidates of Figure 2a. |
| Section 3.2: P′ < P | Candidates meet the best pivot group first and move on to the next group only if they rank below it. With early stopping, LMPQSelect stops once K documents rank above a group. |
| Section 3.2: pivot order in the prompt | One sentence giving the pivots' known order is appended to RankLLM's prompt template. Pivot positions in each answer are refilled with the pivots in that order. |
| Section 3.2: embedding pivots | For LMPQSelect, the K-th to (K+P−1)-th documents by similarity are taken among the current candidates in every round, with K the number still missing. |

Windows of a single document, and LTFilter bins of at most S documents, are not sent to the ranker.

## Cost and recall models

| Paper | Library |
| --- | --- |
| Eq. 4, LTTopK cost | (N − 1)/(L − 1) + (K − 1)·⌈(log_L N − 1)/(L − 1)⌉, which counts each runner-up tournament as a whole number of calls. |
| Eq. 9, LTFilter recall | E[min(M, S)] / λ = P(M ≤ S − 2) + (S/λ)·P(M ≥ S), which stays at most 1. |
