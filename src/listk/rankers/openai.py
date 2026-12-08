"""Listwise ranking with any OpenAI-compatible chat API (hosted models or a vLLM server)."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from listk.rankers.base import ListwiseRanker, Window
from listk.rankers.prompt import build_messages, parse_ranking

__all__ = ["OpenAIRanker"]


def _is_context_overflow(error: Exception) -> bool:
    """Whether an endpoint rejected a request for exceeding the model's context length."""
    message = str(error).lower()
    return "context" in message and ("length" in message or "window" in message)


class OpenAIRanker(ListwiseRanker):
    """A listwise ranker that sends each window to an OpenAI-compatible chat endpoint.

    The windows of a round are sent concurrently. Transient errors (rate limits,
    timeouts, connection and server errors) are retried with exponential backoff.

    Parameters
    ----------
    model
        Model name at the endpoint.
    base_url
        Endpoint URL, such as ``http://localhost:8000/v1`` for a vLLM server; ``None``
        uses the OpenAI API.
    api_key
        API key; ``None`` reads ``OPENAI_API_KEY`` from the environment.
    max_concurrency
        Requests in flight at once.
    max_words
        Words kept per passage at first (RankLLM's default, 300). When the endpoint
        rejects a prompt as longer than the model's context, the passages are cut by a
        quarter and the window is sent again, as RankLLM shortens prompts to fit.
    max_retries
        Attempts per window before the error is raised.
    **create_kwargs
        Extra arguments for ``chat.completions.create``, for example ``max_tokens``.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        max_concurrency: int = 16,
        max_words: int = 300,
        max_retries: int = 6,
        **create_kwargs: Any,
    ):
        import openai

        self._client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self._transient = (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        )
        self._bad_request = openai.BadRequestError
        self._model = model
        self._max_concurrency = max_concurrency
        self._max_words = max_words
        self._max_retries = max_retries
        self._create_kwargs = {"temperature": 0.0, **create_kwargs}

    def _rank_one(self, query: str, window: Window) -> list[int]:
        """Send one window, retrying transient errors, and parse the answer."""
        passages, hint = window
        max_words = self._max_words
        attempt = 0
        while True:
            messages = build_messages(query, passages, hint, max_words=max_words)
            try:
                response = self._client.chat.completions.create(
                    model=self._model, messages=messages, **self._create_kwargs
                )
                return parse_ranking(response.choices[0].message.content or "", len(passages))
            except self._bad_request as error:
                if not _is_context_overflow(error) or max_words <= 1:
                    raise
                max_words = max(1, max_words * 3 // 4)
            except self._transient:
                attempt += 1
                if attempt == self._max_retries:
                    raise
                time.sleep(min(60.0, 2**attempt) * (1 + random.random()))

    def rank(self, query: str, windows: Sequence[Window]) -> list[list[int]]:
        """Rank ``windows`` with up to ``max_concurrency`` requests in flight."""
        with ThreadPoolExecutor(self._max_concurrency) as pool:
            return list(pool.map(lambda w: self._rank_one(query, w), windows))
