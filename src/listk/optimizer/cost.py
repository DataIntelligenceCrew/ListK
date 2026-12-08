"""Cost and recall models of Section 4, in LLM calls under a perfect ranker.

Natural logarithms throughout. Corrections to the printed formulas are listed in
``docs/errata.md``.
"""

from __future__ import annotations

import math

__all__ = [
    "LINEAR_SORT_COEFFICIENT",
    "best_select_pivots",
    "best_sort_pivots",
    "lmpq_select_cost",
    "lmpq_sort_cost",
    "ltfilter_cost",
    "ltfilter_output_size",
    "ltfilter_recall",
    "lttopk_cost",
]

#: Coefficient of the O(N) term of LMPQSort's cost, fitted to data (Section 4.2).
LINEAR_SORT_COEFFICIENT = 0.1


def lttopk_cost(n: int, k: int, list_size: int) -> float:
    """LLM calls of LTTopK (Remark 1, Eq. 4, corrected).

    The first tournament eliminates N - 1 documents, L - 1 per call. Each of the K - 1
    later tournaments has about log_L N candidates and needs at least one call:
    (N - 1) / (L - 1) + (K - 1) ceil((log_L N - 1) / (L - 1)). The printed Eq. 4 charges
    a later tournament log_L N / (L - 1) calls, a fraction of one call.
    """
    if n <= 1:
        return 0.0
    k = min(k, n)
    later = max(1, math.ceil((math.log(n, list_size) - 1) / (list_size - 1)))
    return (n - 1) / (list_size - 1) + (k - 1) * later


def lmpq_sort_cost(n: int, list_size: int, pivots: int) -> float:
    """LLM calls of LMPQSort with P' = P (Theorem 1, Eq. 5, with O(N) = 0.1 N).

    N ln N / ((L - P) ln(P + 1)) + 0.1 N, and one call when N <= L.
    """
    if n <= 1:
        return 0.0
    if n <= list_size:
        return 1.0
    leading = n * math.log(n) / ((list_size - pivots) * math.log(pivots + 1))
    return leading + LINEAR_SORT_COEFFICIENT * n


def lmpq_select_cost(n: int, k: int, list_size: int, pivots: int) -> float:
    """LLM calls of LMPQSelect with P' = P (Theorem 2, Eq. 6, without the O(1) term).

    N (P + 1) / ((L - P)(P - 1 + psi^(P+1) + (1 - psi)^(P+1))) with psi = K / N, no
    calls when K >= N, and one call when N <= L.
    """
    if k >= n:
        return 0.0
    if n <= list_size:
        return 1.0
    psi = k / n
    spread = pivots - 1 + psi ** (pivots + 1) + (1 - psi) ** (pivots + 1)
    return n * (pivots + 1) / ((list_size - pivots) * spread)


def ltfilter_cost(n: int, list_size: int) -> float:
    """LLM calls of LTFilter: one per bin, N / L (Eq. 8)."""
    return float(math.ceil(n / list_size))


def ltfilter_output_size(n: int, list_size: int, survivors: int) -> int:
    """Documents left after LTFilter: S * ceil(N / L) (Eq. 2), capped by the bin sizes.

    LTFilter splits N documents into ceil(N / L) bins of near-equal size and keeps up
    to S per bin.
    """
    if n <= 0:
        return 0
    bins = math.ceil(n / list_size)
    smallest, larger = divmod(n, bins)
    return larger * min(survivors, smallest + 1) + (bins - larger) * min(survivors, smallest)


def ltfilter_recall(n: int, k: int, list_size: int, survivors: int) -> float:
    """Expected share of the top-K that survives LTFilter (Remark 2, Eq. 9, corrected).

    With lambda = K L / N top-K documents per bin and bin occupancy M ~ Poisson(lambda),
    a bin keeps min(M, S) of its top-K documents, so recall = E[min(M, S)] / lambda.
    """
    if k <= 0 or survivors >= list_size:
        return 1.0
    lam = k * list_size / n
    pmf = math.exp(-lam)
    below = 0.0  # sum over m < S of m * P(M = m)
    tail = 1.0  # P(M >= S)
    for m in range(survivors):
        below += m * pmf
        tail -= pmf
        pmf *= lam / (m + 1)
    return min(1.0, (below + survivors * tail) / lam)


def best_sort_pivots(list_size: int) -> int:
    """Pivot count minimizing LMPQSort's leading cost 1 / ((L - P) ln(P + 1)) (Corollary 1.1).

    Brute force over 1 <= P < L; 6 at L = 20, as in the paper.
    """
    return max(range(1, list_size), key=lambda p: (list_size - p) * math.log(p + 1))


def best_select_pivots(n: int, k: int, list_size: int) -> int:
    """Pivot count minimizing LMPQSelect's cost (Eq. 6) by brute force over 1 <= P < L.

    4 at L = 20 when K is much smaller than N, as Eq. 7 predicts.
    """
    n = max(n, list_size + 1)
    return min(range(1, list_size), key=lambda p: lmpq_select_cost(n, k, list_size, p))
