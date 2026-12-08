"""Listwise ranker backends: vLLM and OpenAI-compatible APIs.

Each backend is imported on first use, so only the chosen backend's dependency needs
to be installed (``pip install listk[vllm]`` or ``listk[openai]``).

Example
-------
>>> from listk.rankers import OpenAIRanker  # doctest: +SKIP
>>> ranker = OpenAIRanker("gpt-4o-mini")  # doctest: +SKIP
>>> ranker.rank("most positive review", [(["Awful.", "Great!"], None)])  # doctest: +SKIP
[[1, 0]]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from listk.rankers.base import ListwiseRanker, Window
from listk.rankers.prompt import build_messages, parse_ranking

if TYPE_CHECKING:
    from listk.rankers.openai import OpenAIRanker
    from listk.rankers.vllm import VLLMRanker

__all__ = [
    "ListwiseRanker",
    "OpenAIRanker",
    "VLLMRanker",
    "Window",
    "build_messages",
    "parse_ranking",
]

_BACKENDS = {
    "OpenAIRanker": "listk.rankers.openai",
    "VLLMRanker": "listk.rankers.vllm",
}


def __getattr__(name: str) -> Any:
    """Import a backend module only when its ranker is first requested."""
    if name in _BACKENDS:
        from importlib import import_module

        return getattr(import_module(_BACKENDS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
