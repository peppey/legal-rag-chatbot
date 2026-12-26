from dataclasses import FrozenInstanceError

import pytest

from legal_rag_chatbot.access import Access
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    AdapterNotSupportedError,
    BenchmarkAdapterError,
    BenchmarkRequest,
    BenchmarkSource,
    LangdockAdapter,
    LocalRagAdapter,
)
from legal_rag_chatbot.llm.chat import Answer, Source, Turn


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


def test_local_adapter_passes_access_and_limits_and_maps_sources() -> None:
    history = (Turn(role="user", content="Vorheriger Kontext"),)
    access = Access("evaluator-a", frozenset({"A", "Geteilt"}))
    calls = []

    def answer_fn(question, **kwargs):
        calls.append((question, kwargs))
        return Answer(
            text="Die Frist beträgt drei Monate [1].",
            sources=[
                Source(
                    number=1,
                    document_id="CASE-001",
                    source_uri="gs://bucket/chunk.jsonl",
                    text="Die Kündigungsfrist beträgt drei Monate.",
                    document_name="Mietvertrag",
                    page=4,
                )
            ],
        )

    result = LocalRagAdapter(answer_fn).run(
        request(access=access, history=history, top_k=12, context_k=4)
    )

    assert calls == [
        (
            "Welche Kündigungsfrist gilt?",
            {
                "retrieve_k": 12,
                "context_k": 4,
                "history": history,
                "search_mode": "corpus",
                "access": access,
            },
        )
    ]
    assert result.answer == "Die Frist beträgt drei Monate [1]."
    assert result.sources == (
        BenchmarkSource(
            number=1,
            text="Die Kündigungsfrist beträgt drei Monate.",
            document_id="CASE-001",
            source_uri="gs://bucket/chunk.jsonl",
            document_name="Mietvertrag",
            page=4,
        ),
    )


@pytest.mark.parametrize("groups", [frozenset(), frozenset({"unknown"})])
def test_local_adapter_fails_closed_without_valid_groups(groups: frozenset[str]) -> None:
    calls = []
    adapter = LocalRagAdapter(lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(PermissionError, match="readable document groups"):
        adapter.run(request(access=Access("evaluator", groups)))

    assert calls == []


def test_local_adapter_sanitizes_provider_exception_without_logging() -> None:
    adapter = LocalRagAdapter(
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("sensitive provider response")
        )
    )

    with pytest.raises(BenchmarkAdapterError) as error:
        adapter.run(request())

    assert str(error.value) == "Local RAG benchmark request failed."
    assert "sensitive provider response" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


def test_langdock_adapter_fails_closed_without_using_credentials_or_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGDOCK_API_KEY", "not-a-real-key")

    with pytest.raises(AdapterNotSupportedError) as error:
        LangdockAdapter().run(request())

    assert "official" in str(error.value)
    assert "not-a-real-key" not in str(error.value)
