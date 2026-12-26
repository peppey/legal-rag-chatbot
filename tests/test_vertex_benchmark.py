from types import SimpleNamespace

import pytest

from legal_rag_chatbot.evaluation.vertex_benchmark import (
    VertexBenchmarkLimitError,
    VertexBenchmarkSession,
)


class RetryableError(RuntimeError):
    def code(self):
        return 503


def _session(**overrides):
    values = {
        "genai_client": object(),
        "rag_client": object(),
        "max_attempts": 3,
        "max_cost_microunits": 30,
        "reserve_cost_microunits_per_attempt": 10,
        "reserve_tokens_per_attempt": 5,
        "max_tokens": 15,
        "max_output_tokens": 5,
        "timeout_seconds": 30,
        "sdk_timeout_seconds": 5,
        "retries_per_operation": 1,
        "sleeper": lambda _delay: None,
    }
    values.update(overrides)
    return VertexBenchmarkSession(**values)


def test_retry_reserves_attempt_cost_and_token_budget_before_each_call():
    session = _session()
    calls = []

    def invoke(_timeout):
        calls.append(1)
        if len(calls) == 1:
            raise RetryableError()
        return SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=3, candidates_token_count=2, total_token_count=5
            )
        )

    session.call("answer", invoke)
    usage = session.usage()

    assert len(calls) == 2
    assert usage.attempts == 2
    assert usage.reserved_cost_microunits == 20
    assert usage.reserved_tokens == 10
    assert usage.tokens is None
    assert usage.observed_tokens_partial == 5
    assert usage.unavailable_operations == ("answer",)
    assert usage.operations == ("answer", "answer")


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (
            {
                "totalTokenCount": 17,
                "thoughtsTokenCount": 5,
                "toolUsePromptTokenCount": 3,
            },
            17,
        ),
        ({"total_token_count": 9}, 9),
        ({"promptTokenCount": 3, "candidatesTokenCount": 2}, None),
        ({"totalTokenCount": True}, None),
        ({"totalTokenCount": -1}, None),
        ({}, None),
    ],
)
def test_total_tokens_are_reported_only_when_complete(metadata, expected):
    session = _session(max_tokens=30)
    session.call("answer", lambda _timeout: {"usageMetadata": metadata})

    assert session.usage().tokens == expected
    assert session.usage().observed_tokens_partial == expected


def test_budget_is_checked_before_an_additional_sdk_attempt():
    session = _session(max_attempts=1)
    calls = []

    def invoke(_timeout):
        calls.append(1)
        raise RetryableError()

    with pytest.raises(VertexBenchmarkLimitError, match="attempt budget exhausted"):
        session.call("retrieve", invoke)

    assert calls == [1]
    assert session.usage().reserved_cost_microunits == 10


def test_cost_budget_is_checked_before_starting_a_new_operation():
    session = _session(max_cost_microunits=10, retries_per_operation=0)
    calls = []
    session.call(
        "rewrite",
        lambda _timeout: (
            calls.append("first")
            or SimpleNamespace(
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1, candidates_token_count=1
                )
            )
        ),
    )

    with pytest.raises(VertexBenchmarkLimitError, match="cost reservation exhausted"):
        session.call("answer", lambda _timeout: calls.append("second"))

    assert calls == ["first"]


def test_missing_usage_is_explicit_and_not_reported_as_zero():
    session = _session()
    session.call("retrieval_ranker", lambda _timeout: object())

    usage = session.usage()

    assert usage.tokens is None
    assert usage.unavailable_operations == ("retrieval_ranker",)


def test_deadline_prevents_a_late_call_before_reserving_resources():
    now = [0.0]
    session = _session(
        clock=lambda: now[0],
        timeout_seconds=10,
        sdk_timeout_seconds=5,
    )
    now[0] = 6
    calls = []

    with pytest.raises(VertexBenchmarkLimitError, match="Insufficient time remains"):
        session.call("answer", lambda _timeout: calls.append(1))

    assert calls == []
    assert session.usage().attempts == 0
