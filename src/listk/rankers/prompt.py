"""The listwise prompt and the parsing of its answers.

The prompt is RankLLM's default single-turn listwise template, which the paper uses
(Section 8.3). When the multi-pivot algorithms pass the pivots' known order, one sentence
asking the ranker to keep that order is appended (Section 3.2).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from importlib.resources import files

__all__ = ["build_messages", "parse_ranking", "truncate_words"]

_ID_PATTERN = re.compile(r"\[(\d+)\]")


@cache
def _template(name: str) -> str:
    """Read one prompt template file shipped with the package."""
    return files("listk.rankers.prompts").joinpath(f"{name}.txt").read_text()


def _escape_ids(text: str) -> str:
    """Rewrite ``[N]`` in user text as ``(N)`` so it cannot be read as a passage label."""
    return _ID_PATTERN.sub(r"(\1)", text)


def truncate_words(text: str, max_words: int) -> str:
    """Keep the first ``max_words`` whitespace-separated words of ``text``."""
    return " ".join(text.split()[:max_words])


def build_messages(
    query: str,
    passages: Sequence[str],
    hint: Sequence[int] | None = None,
    *,
    max_words: int = 300,
) -> list[dict[str, str]]:
    """Build the chat messages that ask a ranker to order ``passages`` by relevance.

    Parameters
    ----------
    query
        The natural-language ranking criterion.
    passages
        Passage texts, labeled [1], [2], ... in this order.
    hint
        Known order (best first) of some passages, as 0-based positions in ``passages``.
    max_words
        Words kept per passage; 300 is RankLLM's default.

    Returns
    -------
    list of dict
        A system message and one user message.
    """
    query = _escape_ids(query)
    num = len(passages)
    body = "".join(
        f"[{i}] {_escape_ids(truncate_words(text, max_words))}\n"
        for i, text in enumerate(passages, start=1)
    )
    suffix = _template("suffix").format(num=num, query=query)
    if hint:
        order = " > ".join(f"[{position + 1}]" for position in hint)
        suffix += _template("pivot_hint").format(order=order)
    user = _template("prefix").format(num=num, query=query) + body + suffix
    return [
        {"role": "system", "content": _template("system")},
        {"role": "user", "content": user},
    ]


def parse_ranking(text: str, num: int) -> list[int]:
    """Read a ranker's answer as a permutation of 0-based passage positions.

    Takes the ``[N]`` labels in order, drops labels outside 1..num and repeats, and
    appends the passages the answer left out in their input order, as RankLLM does.
    """
    seen: set[int] = set()
    order: list[int] = []
    for match in _ID_PATTERN.findall(text):
        position = int(match) - 1
        if 0 <= position < num and position not in seen:
            seen.add(position)
            order.append(position)
    order.extend(p for p in range(num) if p not in seen)
    return order
