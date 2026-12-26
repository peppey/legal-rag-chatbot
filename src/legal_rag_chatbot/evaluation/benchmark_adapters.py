"""Provider-neutral interfaces for offline-capable benchmark answer adapters.

The local adapter delegates to the project's existing access-aware RAG chat path.
Langdock support is intentionally unavailable until its official API documentation
has been verified. In particular, no endpoint or request/response fields are assumed.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from legal_rag_chatbot.access import GROUPS, Access
from legal_rag_chatbot.llm.chat import Answer, Turn, answer_with_sources


class BenchmarkAdapterError(RuntimeError):
    """Base error whose message is safe to include in benchmark output."""


class AdapterNotSupportedError(BenchmarkAdapterError):
    """Raised when an adapter has no verified provider implementation."""


@dataclass(frozen=True)
class BenchmarkRequest:
    """One benchmark query and its explicit authorization and retrieval limits."""

    question: str
    access: Access
    history: tuple[Turn, ...] = ()
    top_k: int = 20
    context_k: int = 5

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError("Benchmark question must not be empty.")
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if (
            type(self.context_k) is not int
            or self.context_k < 1
            or self.context_k > self.top_k
        ):
            raise ValueError("context_k must be between 1 and top_k.")


@dataclass(frozen=True)
class BenchmarkSource:
    """A source excerpt, retaining its answer citation number and document identity."""

    number: int
    text: str
    document_id: str | None = None
    source_uri: str | None = None
    document_name: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class BenchmarkResponse:
    """Provider-independent answer text and the corresponding ordered sources."""

    answer: str
    sources: tuple[BenchmarkSource, ...] = ()


class BenchmarkAdapter(Protocol):
    """Adapter contract consumed by a benchmark runner."""

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Answer one benchmark query, or raise a sanitized adapter error."""


AnswerFunction = Callable[..., Answer]


class LocalRagAdapter:
    """Use this repository's local chat pipeline with the request's Access policy."""

    def __init__(self, answer_fn: AnswerFunction | None = None) -> None:
        self._answer_fn = answer_fn or answer_with_sources

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Run corpus-only RAG and translate the result to the common response shape."""
        groups = request.access.groups
        if not groups or not groups.issubset(GROUPS):
            raise PermissionError(
                "Benchmark access grants no valid readable document groups."
            )

        try:
            answer = self._answer_fn(
                request.question,
                retrieve_k=request.top_k,
                context_k=request.context_k,
                history=request.history,
                search_mode="corpus",
                access=request.access,
            )
        except Exception:
            # Provider errors can contain prompts, excerpts, or credentials. Do not
            # expose or log their messages in benchmark output.
            raise BenchmarkAdapterError("Local RAG benchmark request failed.") from None

        return BenchmarkResponse(
            answer=answer.text,
            sources=tuple(
                BenchmarkSource(
                    number=source.number,
                    text=source.text,
                    document_id=source.document_id,
                    source_uri=source.source_uri,
                    document_name=source.document_name,
                    page=source.page,
                )
                for source in answer.sources
            ),
        )


class LangdockAdapter:
    """Fail-closed placeholder until the requested official docs can be verified.

    The Agents API guide and Knowledge Folder search docs were unavailable during
    implementation. The similarly named cookbook endpoint is not treated as the
    documented agent run or knowledge-retrieval interface. This adapter performs no
    network calls, reads no credentials, and accepts no provider-specific fields.
    """

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Reject execution rather than guessing an endpoint or payload schema."""
        del request
        raise AdapterNotSupportedError(
            "Langdock benchmark integration is unsupported until its official "
            "agent-run and knowledge-retrieval API documentation is verified."
        )
