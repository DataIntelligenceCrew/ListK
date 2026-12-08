from types import SimpleNamespace

import pytest

from listk.rankers import OpenAIRanker


class TransientError(Exception):
    pass


class ContextError(Exception):
    pass


class LongPromptCompletions:
    def __init__(self, limit_chars):
        self.limit = limit_chars
        self.lengths = []

    def create(self, model, messages, **kwargs):
        length = len(messages[1]["content"])
        self.lengths.append(length)
        if length > self.limit:
            raise ContextError("This model's maximum context length is 4096 tokens")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[2] > [1]"))]
        )


class FakeCompletions:
    def __init__(self, answers, failures=0):
        self.answers = answers
        self.failures = failures
        self.calls = []

    def create(self, model, messages, **kwargs):
        if self.failures:
            self.failures -= 1
            raise TransientError
        self.calls.append((model, messages, kwargs))
        text = self.answers[len(self.calls) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def ranker_with(completions):
    ranker = OpenAIRanker("some-model", api_key="test", max_concurrency=1)
    ranker._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    ranker._transient = (TransientError,)
    return ranker


def test_openai_ranker_sends_template_and_parses(monkeypatch):
    fake = FakeCompletions(["[2] > [1]", "garbage"])
    ranker = ranker_with(fake)
    got = ranker.rank("q", [(["a", "b"], None), (["c", "d", "e"], [2, 0])])
    assert got == [[1, 0], [0, 1, 2]]
    model, messages, kwargs = fake.calls[1]
    assert model == "some-model" and kwargs["temperature"] == 0.0
    assert "known partial ordering is: [3] > [1]" in messages[1]["content"]


def test_openai_ranker_retries_transient_errors(monkeypatch):
    monkeypatch.setattr("listk.rankers.openai.time.sleep", lambda s: None)
    fake = FakeCompletions(["[1] > [2]"], failures=2)
    assert ranker_with(fake).rank("q", [(["a", "b"], None)]) == [[0, 1]]


def test_openai_ranker_gives_up(monkeypatch):
    monkeypatch.setattr("listk.rankers.openai.time.sleep", lambda s: None)
    fake = FakeCompletions([], failures=10)
    with pytest.raises(TransientError):
        ranker_with(fake).rank("q", [(["a", "b"], None)])


def test_openai_ranker_shortens_passages_on_context_overflow():
    fake = LongPromptCompletions(limit_chars=2000)
    ranker = ranker_with(fake)
    ranker._bad_request = ContextError
    assert ranker.rank("q", [(["word " * 400, "term " * 400], None)]) == [[1, 0]]
    assert len(fake.lengths) > 1 and fake.lengths[-1] <= 2000
    assert fake.lengths == sorted(fake.lengths, reverse=True)
