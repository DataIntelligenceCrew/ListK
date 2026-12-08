"""Listwise ranking with local models served by vLLM, one engine per GPU.

The paper detects the GPUs allotted to it and ranks the windows of a round in parallel
on one ranker instance per GPU (Section 3.2). With several devices, each runs its own
worker process.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import weakref
from collections.abc import Sequence
from typing import Any

from listk.rankers.base import ListwiseRanker, Window
from listk.rankers.prompt import build_messages, parse_ranking

__all__ = ["VLLMRanker"]

DEFAULT_MODEL = "castorini/rank_zephyr_7b_v1_full"


class _Engine:
    """One vLLM engine with RankLLM-style prompt truncation to the context size."""

    def __init__(self, model: str, max_words: int, context_size: int, engine_kwargs: dict):
        from vllm import LLM, SamplingParams

        self._llm = LLM(model=model, max_model_len=context_size, **engine_kwargs)
        self._tokenizer = self._llm.get_tokenizer()
        self._sampling = SamplingParams
        self._max_words = max_words
        self._context_size = context_size

    def _output_tokens(self, num: int) -> int:
        """Tokens of the longest well-formed answer for ``num`` passages, plus slack."""
        answer = " > ".join(f"[{i}]" for i in range(num, 0, -1))
        return len(self._tokenizer.encode(answer, add_special_tokens=False)) + 2

    def _prompt(self, query: str, window: Window, output_tokens: int) -> str:
        """Render a window's chat prompt, shortening passages until it fits the context."""
        passages, hint = window
        max_words = self._max_words
        while True:
            messages = build_messages(query, passages, hint, max_words=max_words)
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            excess = len(self._tokenizer.encode(prompt, add_special_tokens=False)) - (
                self._context_size - output_tokens
            )
            if excess <= 0 or max_words <= 1:
                return prompt
            max_words -= max(1, excess // (4 * len(passages)))

    def rank(self, query: str, windows: Sequence[Window]) -> list[list[int]]:
        """Rank ``windows`` in one batched generation."""
        if not windows:
            return []
        prompts, params = [], []
        for window in windows:
            output_tokens = self._output_tokens(len(window[0]))
            prompts.append(self._prompt(query, window, output_tokens))
            params.append(self._sampling(temperature=0.0, max_tokens=output_tokens))
        outputs = self._llm.generate(prompts, params, use_tqdm=False)
        return [
            parse_ranking(out.outputs[0].text, len(w[0]))
            for out, w in zip(outputs, windows, strict=True)
        ]


def _worker(device: str, settings: tuple, inbox: mp.Queue, outbox: mp.Queue) -> None:
    """Serve ranking requests on one GPU until a ``None`` request arrives.

    Each reply carries the request's sequence number and either the rankings or the
    error raised while computing them.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    try:
        engine = _Engine(*settings)
    except Exception as error:  # reported to the parent, which raises it
        outbox.put((-1, None, repr(error)))
        return
    outbox.put((-1, "ready", None))
    while (request := inbox.get()) is not None:
        sequence, query, windows = request
        try:
            outbox.put((sequence, engine.rank(query, windows), None))
        except Exception as error:  # reported to the parent, which raises it
            outbox.put((sequence, None, repr(error)))


def _receive(process: mp.Process, outbox: mp.Queue, sequence: int) -> Any:
    """Wait for a worker's reply to request ``sequence``, skipping stale replies.

    Raises if the worker reports an error or dies before replying.
    """
    while True:
        try:
            got, payload, error = outbox.get(timeout=5)
        except queue.Empty:
            if not process.is_alive():
                raise RuntimeError(
                    f"vLLM worker {process.pid} exited with code {process.exitcode}"
                ) from None
            continue
        if error is not None:
            raise RuntimeError(f"vLLM worker {process.pid} failed: {error}")
        if got == sequence:
            return payload


def _stop_workers(workers: list[tuple[mp.Process, mp.Queue, mp.Queue]]) -> None:
    """Ask each worker to exit, terminating any that do not within 30 seconds."""
    for process, inbox, _ in workers:
        if process.is_alive():
            inbox.put(None)
    for process, _, _ in workers:
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
    workers.clear()


class VLLMRanker(ListwiseRanker):
    """A listwise ranker on local GPUs through vLLM.

    Parameters
    ----------
    model
        Hugging Face model name or path; RankZephyr by default, as in the paper.
    devices
        GPU indices to use, one engine and worker process each. ``None`` runs a single
        engine in this process on whatever GPU it is set up to use.
    max_words
        Words kept per passage before context-size truncation (RankLLM's default, 300).
    context_size
        Maximum prompt plus answer tokens (RankLLM uses 4,096 for RankZephyr).
    **engine_kwargs
        Passed to ``vllm.LLM``, for example ``gpu_memory_utilization``.

    Examples
    --------
    >>> with VLLMRanker(devices=[0, 1, 2, 3]) as ranker:  # doctest: +SKIP
    ...     top = listk.top_k(docs, query, 10, ranker)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        devices: Sequence[int] | None = None,
        max_words: int = 300,
        context_size: int = 4096,
        **engine_kwargs: Any,
    ):
        settings = (model, max_words, context_size, engine_kwargs)
        self._engine: _Engine | None = None
        self._workers: list[tuple[mp.Process, mp.Queue, mp.Queue]] = []
        self._sequence = 0
        if devices is None:
            self._engine = _Engine(*settings)
            return
        if not devices:
            raise ValueError("devices must name at least one GPU, or be None")
        self._finalizer = weakref.finalize(self, _stop_workers, self._workers)
        context = mp.get_context("spawn")
        try:
            for device in devices:
                inbox, outbox = context.Queue(), context.Queue()
                process = context.Process(
                    target=_worker, args=(str(device), settings, inbox, outbox)
                )
                process.start()
                self._workers.append((process, inbox, outbox))
            for process, _, outbox in self._workers:
                _receive(process, outbox, -1)
        except BaseException:
            _stop_workers(self._workers)
            raise

    def rank(self, query: str, windows: Sequence[Window]) -> list[list[int]]:
        """Rank ``windows``, split evenly over the engines."""
        if self._engine is not None:
            return self._engine.rank(query, windows)
        if not self._workers:
            raise RuntimeError("this VLLMRanker is closed")
        self._sequence += 1
        count = len(self._workers)
        shares = [list(range(i, len(windows), count)) for i in range(count)]
        for share, (_, inbox, _) in zip(shares, self._workers, strict=True):
            inbox.put((self._sequence, query, [windows[i] for i in share]))
        rankings: list[list[int]] = [[] for _ in windows]
        for share, (process, _, outbox) in zip(shares, self._workers, strict=True):
            result = _receive(process, outbox, self._sequence)
            for i, ranking in zip(share, result, strict=True):
                rankings[i] = ranking
        return rankings

    def close(self) -> None:
        """Stop the worker processes and release the GPUs."""
        _stop_workers(self._workers)
        self._engine = None

    def __enter__(self) -> VLLMRanker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
