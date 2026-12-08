"""Splitting documents into windows for listwise calls."""

from __future__ import annotations

import random
from collections.abc import Sequence


def chunk(ids: Sequence[int], size: int) -> list[list[int]]:
    """Split ``ids`` into consecutive lists of at most ``size`` IDs."""
    return [list(ids[i : i + size]) for i in range(0, len(ids), size)]


def shuffled_bins(ids: Sequence[int], size: int, rng: random.Random) -> list[list[int]]:
    """Shuffle ``ids`` and split them into bins of at most ``size`` IDs."""
    order = list(ids)
    rng.shuffle(order)
    return chunk(order, size)


def balanced_bins(ids: Sequence[int], size: int, rng: random.Random) -> list[list[int]]:
    """Shuffle ``ids`` into ceil(n / size) bins whose sizes differ by at most one."""
    order = list(ids)
    rng.shuffle(order)
    count = -(-len(order) // size)
    return [order[i::count] for i in range(count)]


def check_list_size(list_size: int) -> None:
    """Raise if a listwise call could not compare at least two documents."""
    if list_size < 2:
        raise ValueError(f"list_size must be at least 2, got {list_size}")
