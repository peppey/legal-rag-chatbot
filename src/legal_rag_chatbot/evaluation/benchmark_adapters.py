"""Provider-neutral interfaces for benchmark answer adapters.

The existing local RAG path cannot yet satisfy hard per-call budgets and usage
measurement, so the local adapter fails closed. Langdock support is also unavailable
until its official API documentation has been verified; no endpoint or request/response
fields are assumed.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

from legal_rag_chatbot.access import GROUPS, Access


class BenchmarkAdapterError(RuntimeError):
    """Base error whose message is safe to include in benchmark output."""


class AdapterNotSupportedError(BenchmarkAdapterError):
    """Raised when an adapter has no verified provider implementation."""


@dataclass(frozen=True)
class Turn:
    """One prior chat message, kept lightweight for offline runner imports."""

    role: Literal["user", "assistant"]
    content: str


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
class BenchmarkUsage:
    """Measured usage required before a runner may persist a provider response."""

    tokens: int
    cost_microunits: int

    def __post_init__(self) -> None:
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("tokens must be a non-negative integer.")
        if type(self.cost_microunits) is not int or self.cost_microunits < 0:
            raise ValueError("cost_microunits must be a non-negative integer.")


@dataclass(frozen=True)
class BenchmarkResponse:
    """Provider-independent answer text and the corresponding ordered sources."""

    answer: str
    sources: tuple[BenchmarkSource, ...] = ()
    usage: BenchmarkUsage | None = None


class BenchmarkAdapter(Protocol):
    """Adapter contract consumed by a benchmark runner."""

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Answer one benchmark query, or raise a sanitized adapter error."""


class LocalRagAdapter:
    """Access-aware local adapter placeholder, disabled until budgets are enforceable.

    The existing RAG chat path accepts ``Access`` but does not expose measured
    per-call token/cost usage or enforce a hard budget across retrieval, reranking,
    follow-up rewriting, and generation. Calling it from a benchmark would therefore
    bypass the runner's required pre-call budget guarantee. ``spec`` is deliberately
    absent so a runner can reject this adapter before execution.
    """

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Fail closed rather than run the unmetered local cloud-backed pipeline."""
        groups = request.access.groups
        if not groups or not groups.issubset(GROUPS):
            raise PermissionError(
                "Benchmark access grants no valid readable document groups."
            )
        raise AdapterNotSupportedError(
            "Local RAG benchmarking is unsupported because hard per-call token and "
            "cost ceilings and measured usage are unavailable."
        )


class LangdockAdapter:
    """Fail-closed placeholder until the requested official docs can be verified.

    The Agents API guide and Knowledge Folder search docs were unavailable during
    implementation. The similarly named cookbook endpoint is not treated as the
    documented agent run or knowledge-retrieval interface. This adapter performs no
    network calls, reads no credentials, and accepts no provider-specific fields.
    """

    # The benchmark runner uses a missing spec as a pre-call fail-closed signal.
    spec = None

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Reject execution rather than guessing an endpoint or payload schema."""
        del request
        raise AdapterNotSupportedError(
            "Langdock benchmark integration is unsupported until its official "
            "agent-run and knowledge-retrieval API documentation is verified."
        )
