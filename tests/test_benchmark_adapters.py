from dataclasses import FrozenInstanceError

import pytest

from legal_rag_chatbot.access import Access
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    AdapterNotSupportedError,
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkSource,
    BenchmarkUsage,
    LangdockAdapter,
    LocalRagAdapter,
    Turn,
)


def request(access: Access | None = None, **kwargs) -> BenchmarkRequest:
    return BenchmarkRequest(
        question="Welche Kündigungsfrist gilt?",
        access=access or Access("evaluator", frozenset({"A"})),
        **kwargs,
    )


def test_request_validates_limits_and_is_immutable() -> None:
    benchmark_request = request()

    assert benchmark_request.top_k == 20
    assert benchmark_request.context_k == 5
    with pytest.raises(FrozenInstanceError):
        benchmark_request.top_k = 10
    with pytest.raises(ValueError, match="question"):
        BenchmarkRequest(question=" ", access=Access("u", frozenset({"A"})))
    with pytest.raises(ValueError, match="top_k"):
        request(top_k=0)
    with pytest.raises(ValueError, match="context_k"):
        request(top_k=2, context_k=3)


def test_common_request_and_response_preserve_history_sources_and_usage() -> None:
    history = (Turn(role="user", content="Vorheriger Kontext"),)
    response = BenchmarkResponse(
        answer="Die Frist beträgt drei Monate [1].",
        sources=(
            BenchmarkSource(
                number=1,
                text="Die Kündigungsfrist beträgt drei Monate.",
                document_id="CASE-001",
                source_uri="gs://bucket/chunk.jsonl",
                document_name="Mietvertrag",
                page=4,
            ),
        ),
        usage=BenchmarkUsage(tokens=37, cost_microunits=12),
    )
    assert response.answer.endswith("[1].")
    assert response.sources[0].document_id == "CASE-001"
    assert response.usage == BenchmarkUsage(tokens=37, cost_microunits=12)
    assert request(history=history).history == history


@pytest.mark.parametrize("groups", [frozenset(), frozenset({"unknown"})])
def test_local_adapter_fails_closed_without_valid_groups(
    groups: frozenset[str],
) -> None:
    with pytest.raises(PermissionError, match="readable"):
        LocalRagAdapter().run(request(access=Access("evaluator", groups)))


def test_local_adapter_fails_closed_before_unmetered_rag_call() -> None:
    adapter = LocalRagAdapter()

    with pytest.raises(AdapterNotSupportedError, match="live execution is disabled"):
        adapter.run(request())
    assert getattr(adapter, "spec", None) is None


@pytest.mark.parametrize(
    ("tokens", "cost_microunits"),
    [(-1, 0), (0, -1), (True, 0), (0, 1.5)],
)
def test_usage_rejects_unmeasured_or_invalid_values(
    tokens: int, cost_microunits: int
) -> None:
    with pytest.raises(ValueError):
        BenchmarkUsage(tokens=tokens, cost_microunits=cost_microunits)


def test_langdock_adapter_fails_closed_without_using_credentials_or_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")

    with pytest.raises(AdapterNotSupportedError) as error:
        LangdockAdapter().run(request())

    assert "live gate" in str(error.value)
    assert "not-a-real-key" not in str(error.value)
    assert getattr(LangdockAdapter(), "spec", None) is None


def test_langdock_mock_transport_request_and_retry_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LANGDOCK_AGENT_ID", "synthetic-agent")
    monkeypatch.setattr(
        "legal_rag_chatbot.evaluation.benchmark_adapters.time.sleep",
        lambda _: None,
    )
    calls: list[dict] = []

    class MockTransport:
        def post(self, url, *, headers, payload, timeout_seconds):
            calls.append(
                {
                    "url": url,
                    "authorization": headers["Authorization"],
                    "payload": payload,
                    "timeout": timeout_seconds,
                }
            )
            if len(calls) == 1:
                return 503, {}
            return 200, {
                "messages": [
                    {"role": "user", "content": "synthetic question"},
                    {"role": "assistant", "content": "synthetic answer"},
                ],
                "usage": {"total_tokens": 23},
            }

    adapter = LangdockAdapter(
        live_gate=True,
        transport=MockTransport(),
        retries=1,
        conservative_cost_microunits_per_call=500,
        spec=object(),
    )
    response = adapter.run(
        request(history=(Turn(role="user", content="Vorheriger Kontext"),))
    )

    assert response.answer == "synthetic answer"
    assert response.sources == ()
    assert response.usage == BenchmarkUsage(tokens=23, cost_microunits=1000)
    assert len(calls) == 2
    assert calls[0]["url"] == "https://api.langdock.com/agent/v1/chat/completions"
    assert calls[0]["authorization"].startswith("Bearer ")
    assert calls[0]["payload"]["messages"][-1]["role"] == "user"
    assert calls[0]["payload"]["messages"][-1]["parts"][0]["text"] == (
        "Welche Kündigungsfrist gilt?"
    )
