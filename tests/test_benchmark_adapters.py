from dataclasses import FrozenInstanceError
from urllib.error import HTTPError

import pytest

from legal_rag_chatbot import prompts
from legal_rag_chatbot.access import Access
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    AdapterNotSupportedError,
    BenchmarkAdapterError,
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkSource,
    BenchmarkUsage,
    LangdockAdapter,
    LocalRagAdapter,
    Turn,
    UrlLibTransport,
)
from legal_rag_chatbot.evaluation.benchmark_runner import ProviderSpec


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
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100000")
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
                return (
                    503,
                    {},
                    {
                        "x-usage-input-tokens": "3",
                        "x-usage-output-tokens": "4",
                    },
                )
            return (
                200,
                {
                    "messages": [
                        {"role": "user", "content": "synthetic question"},
                        {
                            "id": "assistant-id",
                            "role": "assistant",
                            "parts": [{"type": "text", "text": "synthetic answer"}],
                        },
                    ]
                },
                {"x-usage-input-tokens": "11", "x-usage-output-tokens": "12"},
            )

    adapter = LangdockAdapter(
        live_gate=True,
        transport=MockTransport(),
        retries=1,
        conservative_cost_microunits_per_call=500,
        spec=ProviderSpec(
            "langdock",
            "a" * 64,
            prompts.fingerprint(),
            ("A",),
            100,
            1000,
            max_attempts=2,
        ),
    )
    response = adapter.run(
        request(history=(Turn(role="user", content="Vorheriger Kontext"),))
    )

    assert response.answer == "synthetic answer"
    assert response.sources == ()
    assert response.usage is not None
    assert response.usage.tokens == 30
    assert response.usage.cost_microunits == 1000
    assert response.usage.physical_calls == 2
    assert response.usage.latency_ms is not None
    assert len(calls) == 2
    assert calls[0]["url"] == "https://api.langdock.com/agent/v1/chat/completions"
    assert calls[0]["authorization"].startswith("Bearer ")
    assert calls[0]["payload"]["agentId"] == "synthetic-agent"
    assert calls[0]["payload"]["stream"] is False
    assert calls[0]["payload"]["maxSteps"] == 20
    assert calls[0]["payload"]["messages"][-1] == {
        "role": "user",
        "content": "Welche Kündigungsfrist gilt?",
    }
    assert calls[0]["payload"]["messages"][0] == {
        "role": "user",
        "content": "Vorheriger Kontext",
    }


def test_langdock_non_retryable_http_error_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100000")
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")
    calls = []

    class ErrorTransport:
        def post(self, *_args, **_kwargs):
            calls.append(1)
            return 401, {"error": "secret response detail"}, {}

    adapter = LangdockAdapter(
        live_gate=True,
        agent_id="synthetic-agent",
        transport=ErrorTransport(),
        retries=3,
        conservative_cost_microunits_per_call=10,
        spec=ProviderSpec(
            "langdock",
            "a" * 64,
            prompts.fingerprint(),
            ("A",),
            100,
            40,
            max_attempts=4,
        ),
    )

    with pytest.raises(BenchmarkAdapterError) as error:
        adapter.run(request())

    assert str(error.value) == "Langdock request returned a non-success status."
    assert len(calls) == 1


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "assistant", "content": "content variant"}]},
        {
            "id": "assistant-id",
            "role": "assistant",
            "parts": [{"type": "text", "text": "parts variant"}],
        },
    ],
)
def test_langdock_documented_response_forms_and_header_usage(
    body, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100000")
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")

    class MockTransport:
        def post(self, *_args, **_kwargs):
            return (
                200,
                body,
                {"X-Usage-Input-Tokens": "5", "X-Usage-Output-Tokens": "7"},
            )

    adapter = LangdockAdapter(
        live_gate=True,
        agent_id="synthetic-agent",
        transport=MockTransport(),
        conservative_cost_microunits_per_call=10,
        spec=ProviderSpec(
            "langdock",
            "a" * 64,
            prompts.fingerprint(),
            ("A",),
            100,
            30,
            max_attempts=3,
        ),
    )
    response = adapter.run(request())

    assert response.answer in {"content variant", "parts variant"}
    assert response.usage is not None
    assert response.usage.tokens == 12
    assert response.usage.cost_microunits == 10


def test_langdock_missing_usage_headers_are_na_not_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockTransport:
        def post(self, *_args, **_kwargs):
            return (
                200,
                {"messages": [{"role": "assistant", "content": "answer"}]},
                {},
            )

    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100000")
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")
    adapter = LangdockAdapter(
        live_gate=True,
        agent_id="synthetic-agent",
        transport=MockTransport(),
        conservative_cost_microunits_per_call=10,
        retries=0,
        spec=ProviderSpec(
            "langdock",
            "a" * 64,
            prompts.fingerprint(),
            ("A",),
            100,
            10,
            max_attempts=1,
        ),
    )

    assert adapter.run(request()).usage is None


@pytest.mark.parametrize(
    ("timeout_seconds", "retries"),
    [(0, 0), (301, 0), (10, -1), (10, 4), (10, True)],
)
def test_langdock_rejects_unbounded_timeout_and_retry_configuration(
    timeout_seconds, retries
) -> None:
    with pytest.raises(ValueError):
        LangdockAdapter(timeout_seconds=timeout_seconds, retries=retries)


def test_langdock_rejects_retry_cost_not_covered_by_provider_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100000")
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")

    class NoNetwork:
        def post(self, *_args, **_kwargs):
            raise AssertionError("must not call transport")

    adapter = LangdockAdapter(
        live_gate=True,
        agent_id="synthetic-agent",
        transport=NoNetwork(),
        retries=1,
        conservative_cost_microunits_per_call=500,
        spec=ProviderSpec(
            "langdock",
            "a" * 64,
            prompts.fingerprint(),
            ("A",),
            100,
            500,
            max_attempts=1,
        ),
    )
    with pytest.raises(AdapterNotSupportedError, match="does not bound"):
        adapter.run(request())


def test_url_transport_does_not_follow_redirects_or_forward_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    class NoRedirectOpener:
        def open(self, req, timeout):
            seen.append((req.full_url, req.get_header("Authorization"), timeout))
            raise HTTPError(
                req.full_url,
                302,
                "redirect",
                {"Location": "https://evil.invalid/collect"},
                None,
            )

    monkeypatch.setattr(
        "legal_rag_chatbot.evaluation.benchmark_adapters.build_opener",
        lambda *_handlers: NoRedirectOpener(),
    )
    with pytest.raises(BenchmarkAdapterError, match="redirects are not followed"):
        UrlLibTransport().post(
            "https://api.langdock.com/agent/v1/chat/completions",
            headers={"Authorization": "******"},
            payload={},
            timeout_seconds=1,
        )
    assert seen == [
        (
            "https://api.langdock.com/agent/v1/chat/completions",
            "******",
            1,
        )
    ]


def test_knowledge_search_is_separate_and_maps_only_confirmed_document_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100000")
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")

    class MockTransport:
        def post(self, url, *, headers, payload, timeout_seconds):
            assert url == "https://api.langdock.com/knowledge/search"
            assert payload == {"query": "synthetic query"}
            assert headers["Authorization"].startswith("Bearer ")
            return (
                200,
                {
                    "results": [
                        {
                            "id": "chunk-1",
                            "text": "Synthetic text",
                            "similarity": 0.91,
                            "subsource": "file",
                            "subname": "Synthetic file",
                            "url": "https://example.invalid/source",
                            "index": 0,
                        }
                    ]
                },
                {},
            )

    unconfirmed = LangdockAdapter(
        live_gate=True,
        transport=MockTransport(),
        knowledge_search_enabled=True,
        knowledge_search_cost_microunits_per_call=10,
    ).knowledge_search("synthetic query")
    confirmed = LangdockAdapter(
        live_gate=True,
        transport=MockTransport(),
        knowledge_search_enabled=True,
        knowledge_search_cost_microunits_per_call=10,
        knowledge_id_to_document={"chunk-1": "SYN-DOC-1"},
        confirmed_knowledge_manifest=True,
    ).knowledge_search("synthetic query")

    assert unconfirmed.hits[0].document_id is None
    assert unconfirmed.hits[0].chunk_id == "chunk-1"
    assert confirmed.hits[0].document_id == "SYN-DOC-1"
    assert confirmed.estimated_cost_microunits == 10
    assert confirmed.physical_calls == 1
