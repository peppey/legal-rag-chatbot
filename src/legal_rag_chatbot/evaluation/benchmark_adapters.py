"""Provider-neutral benchmark answer adapters.

Live providers are disabled unless an explicit gate is open.  No answer provider
receives gold labels or relevance metadata.
"""

import json
import os
import time
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Mapping, Protocol
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

from legal_rag_chatbot.access import GROUPS, Access


class BenchmarkAdapterError(RuntimeError):
    """A sanitized benchmark adapter error."""


class AdapterNotSupportedError(BenchmarkAdapterError):
    """The adapter or provider contract is unavailable."""


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class BenchmarkRequest:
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
    number: int
    text: str
    document_id: str | None = None
    source_uri: str | None = None
    document_name: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class KnowledgeHit:
    """A separate knowledge-search result, not an agent retrieval rank."""

    chunk_id: str
    text: str
    similarity: float | None
    subsource: str | None
    subname: str | None
    url: str | None
    index: int | None
    document_id: str | None


@dataclass(frozen=True)
class KnowledgeSearchResult:
    hits: tuple[KnowledgeHit, ...]
    estimated_cost_microunits: int
    physical_calls: int


@dataclass(frozen=True)
class BenchmarkUsage:
    tokens: int | None
    cost_microunits: int
    physical_calls: int = 1
    latency_ms: int | None = None
    reserved_tokens: int | None = None
    operations: tuple[str, ...] = ()
    unavailable_operations: tuple[str, ...] = ()
    not_applicable_operations: tuple[str, ...] = ()
    cost_basis: str = "reported"
    observed_tokens_partial: int | None = None

    def __post_init__(self) -> None:
        if self.tokens is not None and (
            type(self.tokens) is not int or self.tokens < 0
        ):
            raise ValueError("tokens must be a non-negative integer or None.")
        if type(self.cost_microunits) is not int or self.cost_microunits < 0:
            raise ValueError("cost_microunits must be a non-negative integer.")
        if self.observed_tokens_partial is not None and (
            type(self.observed_tokens_partial) is not int
            or self.observed_tokens_partial < 0
        ):
            raise ValueError("observed_tokens_partial must be non-negative or None.")
        if type(self.physical_calls) is not int or self.physical_calls < 1:
            raise ValueError("physical_calls must be a positive integer.")
        if self.latency_ms is not None and (
            type(self.latency_ms) is not int or self.latency_ms < 0
        ):
            raise ValueError("latency_ms must be a non-negative integer or None.")
        if self.reserved_tokens is not None and (
            type(self.reserved_tokens) is not int or self.reserved_tokens < 0
        ):
            raise ValueError("reserved_tokens must be non-negative or None.")
        if any(
            not isinstance(values, tuple)
            or any(not isinstance(value, str) for value in values)
            for values in (
                self.operations,
                self.unavailable_operations,
                self.not_applicable_operations,
            )
        ):
            raise ValueError("Usage operation details must be tuples of strings.")
        if not isinstance(self.cost_basis, str) or not self.cost_basis:
            raise ValueError("cost_basis must describe how cost was obtained.")


@dataclass(frozen=True)
class BenchmarkResponse:
    answer: str
    sources: tuple[BenchmarkSource, ...] = ()
    usage: BenchmarkUsage | None = None


class BenchmarkAdapter(Protocol):
    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        """Answer one benchmark query."""


class HttpTransport(Protocol):
    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict,
        timeout_seconds: float,
    ) -> tuple[int, dict, Mapping[str, str]]:
        """Return status, parsed JSON and response headers."""


class UrlLibTransport:
    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict,
        timeout_seconds: float,
    ) -> tuple[int, dict, Mapping[str, str]]:
        request = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = build_opener(self._NoRedirect())
        try:
            response = opener.open(request, timeout=timeout_seconds)
        except urllib.error.HTTPError as error:
            if 300 <= error.code < 400:
                raise BenchmarkAdapterError(
                    "Provider redirects are not followed."
                ) from None
            try:
                body = json.loads(error.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {}
            return int(error.code), body, dict(error.headers.items())
        with response:
            try:
                body = json.loads(response.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {}
            return (
                int(response.status),
                body,
                dict(response.headers.items()),
            )


class LocalRagAdapter:
    """Access-aware local/Vertex RAG adapter behind an explicit live gate."""

    def __init__(
        self,
        *,
        live_gate: bool = False,
        answer_fn: Callable[..., object] | None = None,
        usage_fn: Callable[[object], BenchmarkUsage] | None = None,
        benchmark_call_fn: Callable[[BenchmarkRequest], BenchmarkResponse]
        | None = None,
        spec: object | None = None,
    ) -> None:
        self.live_gate = live_gate
        self.answer_fn = answer_fn
        self.usage_fn = usage_fn
        self.benchmark_call_fn = benchmark_call_fn
        self.spec = spec

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        if not request.access.groups or not request.access.groups.issubset(GROUPS):
            raise PermissionError("Benchmark access grants no valid readable groups.")
        if not self.live_gate:
            raise AdapterNotSupportedError(
                "Local RAG live execution is disabled. Pass live_gate=True and "
                "provide measured usage only after explicit authorization."
            )
        if self.benchmark_call_fn is not None:
            try:
                response = self.benchmark_call_fn(request)
            except Exception:
                raise BenchmarkAdapterError(
                    "Local RAG benchmark request failed."
                ) from None
            if not isinstance(response, BenchmarkResponse):
                raise BenchmarkAdapterError("Local RAG returned an invalid response.")
            return response
        if self.answer_fn is None or self.usage_fn is None or self.spec is None:
            raise AdapterNotSupportedError(
                "Local RAG requires an answer function, usage function and ProviderSpec."
            )
        try:
            answer = self.answer_fn(
                request.question,
                retrieve_k=request.top_k,
                context_k=request.context_k,
                history=request.history,
                search_mode="corpus",
                access=request.access,
            )
            usage = self.usage_fn(answer)
        except Exception:
            raise BenchmarkAdapterError("Local RAG benchmark request failed.") from None
        if not isinstance(usage, BenchmarkUsage):
            raise BenchmarkAdapterError("Local RAG usage was not measurable.")
        text = getattr(answer, "text", None)
        if not isinstance(text, str):
            raise BenchmarkAdapterError("Local RAG returned an invalid answer.")
        sources: list[BenchmarkSource] = []
        for source in getattr(answer, "sources", ()):
            number = getattr(source, "number", None)
            source_text = getattr(source, "text", None)
            if (
                not isinstance(number, int)
                or number < 1
                or not isinstance(source_text, str)
            ):
                raise BenchmarkAdapterError("Local RAG returned an invalid source.")
            sources.append(
                BenchmarkSource(
                    number=number,
                    text=source_text,
                    document_id=getattr(source, "document_id", None),
                    source_uri=getattr(source, "source_uri", None),
                    document_name=getattr(source, "document_name", None),
                    page=getattr(source, "page", None),
                )
            )
        return BenchmarkResponse(answer=text, sources=tuple(sources), usage=usage)


class LangdockAdapter:
    """Langdock Agent API adapter behind an explicit live gate.

    The public Langdock cookbook documents POST
    ``/agent/v1/chat/completions`` with ``agentId``, ``messages``,
    ``stream=false`` and ``maxSteps``. Internal retrieval rankings and source IDs
    are not inferred.
    """

    def __init__(
        self,
        *,
        live_gate: bool = False,
        agent_id: str | None = None,
        base_url: str = "https://api.langdock.com",
        transport: HttpTransport | None = None,
        timeout_seconds: float = 30.0,
        retries: int = 2,
        max_steps: int = 20,
        conservative_cost_microunits_per_call: int | None = None,
        knowledge_search_enabled: bool = False,
        knowledge_search_cost_microunits_per_call: int | None = None,
        knowledge_id_to_document: Mapping[str, str] | None = None,
        confirmed_knowledge_manifest: bool = False,
        spec: object | None = None,
    ) -> None:
        self.live_gate = live_gate
        self.agent_id = agent_id or os.environ.get("LANGDOCK_AGENT_ID")
        self.api_key = os.environ.get("LANGDOCK_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.transport = transport or UrlLibTransport()
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or timeout_seconds <= 0
            or timeout_seconds > 300
        ):
            raise ValueError("Langdock timeout must be between 0 and 300 seconds.")
        if type(retries) is not int or retries < 0 or retries > 3:
            raise ValueError("Langdock retries must be an integer from 0 to 3.")
        if type(max_steps) is not int or not 1 <= max_steps <= 100:
            raise ValueError("Langdock max_steps must be between 1 and 100.")
        self.timeout_seconds = float(timeout_seconds)
        self.retries = retries
        self.max_steps = max_steps
        self.conservative_cost_microunits_per_call = (
            conservative_cost_microunits_per_call
        )
        self.knowledge_search_enabled = knowledge_search_enabled
        self.knowledge_search_cost_microunits_per_call = (
            knowledge_search_cost_microunits_per_call
        )
        self.knowledge_id_to_document = dict(knowledge_id_to_document or {})
        self.confirmed_knowledge_manifest = confirmed_knowledge_manifest
        self.spec = spec

    def knowledge_search(self, query: str) -> KnowledgeSearchResult:
        """Search the separately authorized knowledge bases, never agent internals."""
        if not self.knowledge_search_enabled:
            raise AdapterNotSupportedError("Langdock Knowledge Search is disabled.")
        if not self.live_gate:
            raise AdapterNotSupportedError(
                "Langdock Knowledge Search is disabled by the live gate."
            )
        if not self.api_key:
            raise AdapterNotSupportedError(
                "Langdock Knowledge Search requires an environment API key."
            )
        if (
            not isinstance(self.knowledge_search_cost_microunits_per_call, int)
            or self.knowledge_search_cost_microunits_per_call < 1
        ):
            raise AdapterNotSupportedError(
                "Knowledge Search requires an estimated per-call cost."
            )
        if os.environ.get("LANGDOCK_SPEND_LIMIT_CONFIRMED") != "1":
            raise AdapterNotSupportedError(
                "A provider-side Langdock spend limit must be confirmed in the environment."
            )
        status, body, _headers = self.transport.post(
            "https://api.langdock.com/knowledge/search",
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            payload={"query": query},
            timeout_seconds=self.timeout_seconds,
        )
        if status < 200 or status >= 300:
            raise BenchmarkAdapterError("Knowledge Search request failed.")
        if not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise BenchmarkAdapterError(
                "Knowledge Search returned an invalid response."
            )
        hits: list[KnowledgeHit] = []
        for item in body["results"]:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not isinstance(item.get("text"), str)
            ):
                raise BenchmarkAdapterError(
                    "Knowledge Search returned an invalid result."
                )
            similarity = item.get("similarity")
            if similarity is not None and (
                not isinstance(similarity, (int, float)) or isinstance(similarity, bool)
            ):
                raise BenchmarkAdapterError("Knowledge Search similarity was invalid.")
            index = item.get("index")
            if index is not None and (type(index) is not int or index < 0):
                raise BenchmarkAdapterError("Knowledge Search index was invalid.")
            chunk_id = item["id"]
            hits.append(
                KnowledgeHit(
                    chunk_id=chunk_id,
                    text=item["text"],
                    similarity=(float(similarity) if similarity is not None else None),
                    subsource=(
                        item.get("subsource")
                        if isinstance(item.get("subsource"), str)
                        else None
                    ),
                    subname=(
                        item.get("subname")
                        if isinstance(item.get("subname"), str)
                        else None
                    ),
                    url=item.get("url") if isinstance(item.get("url"), str) else None,
                    index=index,
                    document_id=(
                        self.knowledge_id_to_document.get(chunk_id)
                        if self.confirmed_knowledge_manifest
                        else None
                    ),
                )
            )
        return KnowledgeSearchResult(
            hits=tuple(hits),
            estimated_cost_microunits=self.knowledge_search_cost_microunits_per_call,
            physical_calls=1,
        )

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        if not self.live_gate:
            raise AdapterNotSupportedError(
                "Langdock live execution is disabled by the live gate."
            )
        if not self.agent_id or not self.api_key:
            raise AdapterNotSupportedError(
                "Langdock live execution requires environment credentials."
            )
        if os.environ.get("LANGDOCK_SPEND_LIMIT_CONFIRMED") != "1":
            raise AdapterNotSupportedError(
                "A provider-side Langdock spend limit must be confirmed in the environment."
            )
        try:
            account_spend_limit = int(os.environ["LANGDOCK_SPEND_LIMIT_MICROUNITS"])
        except (KeyError, ValueError):
            raise AdapterNotSupportedError(
                "A provider-side Langdock spend limit is required."
            ) from None
        if account_spend_limit < 1:
            raise AdapterNotSupportedError(
                "The provider-side Langdock spend limit is invalid."
            )
        if self.base_url != "https://api.langdock.com":
            raise AdapterNotSupportedError(
                "Langdock live execution is restricted to the public endpoint."
            )
        if (
            not isinstance(self.conservative_cost_microunits_per_call, int)
            or self.conservative_cost_microunits_per_call < 1
        ):
            raise AdapterNotSupportedError(
                "Langdock live execution requires a conservative cost ceiling."
            )
        if (
            self.conservative_cost_microunits_per_call * (self.retries + 1)
            > account_spend_limit
        ):
            raise AdapterNotSupportedError(
                "Langdock spend ceiling does not cover the maximum retry cost."
            )
        if self.spec is None:
            raise AdapterNotSupportedError("Langdock requires a ProviderSpec.")
        if getattr(self.spec, "max_attempts", None) != self.retries + 1 or getattr(
            self.spec, "max_cost_microunits", 0
        ) < self.conservative_cost_microunits_per_call * (self.retries + 1):
            raise AdapterNotSupportedError(
                "Langdock ProviderSpec does not bound retry calls and cost."
            )

        messages: list[dict] = []
        for turn in request.history:
            messages.append(
                {
                    "role": turn.role,
                    "content": turn.content,
                }
            )
        messages.append(
            {
                "role": "user",
                "content": request.question,
            }
        )
        payload = {
            "agentId": self.agent_id,
            "messages": messages,
            "stream": False,
            "maxSteps": self.max_steps,
        }
        usage_header_values: list[tuple[int, int] | None] = []
        started_at = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                status, body, headers = self.transport.post(
                    f"{self.base_url}/agent/v1/chat/completions",
                    headers={
                        "Authorization": "Bearer " + self.api_key,
                        "Content-Type": "application/json",
                    },
                    payload=payload,
                    timeout_seconds=self.timeout_seconds,
                )
            except Exception:
                usage_header_values.append(None)
                if attempt == self.retries:
                    raise BenchmarkAdapterError(
                        "Langdock request failed after bounded retries."
                    ) from None
                time.sleep(2**attempt)
                continue
            usage_header_values.append(_usage_headers(headers))
            if status == 429 or status >= 500:
                if attempt == self.retries:
                    raise BenchmarkAdapterError(
                        "Langdock request failed after bounded retries."
                    )
                time.sleep(2**attempt)
                continue
            if status < 200 or status >= 300:
                raise BenchmarkAdapterError(
                    "Langdock request returned a non-success status."
                )
            break

        answer = _assistant_text(body)
        if answer is None:
            raise BenchmarkAdapterError("Langdock response lacked assistant text.")
        usage = None
        if usage_header_values and all(
            value is not None for value in usage_header_values
        ):
            usage = BenchmarkUsage(
                tokens=sum(
                    value[0] + value[1] for value in usage_header_values if value
                ),
                cost_microunits=(
                    self.conservative_cost_microunits_per_call
                    * len(usage_header_values)
                ),
                physical_calls=len(usage_header_values),
                latency_ms=round((time.perf_counter() - started_at) * 1000),
                cost_basis="conservative_estimate",
            )
        return BenchmarkResponse(
            answer=answer,
            sources=(),
            usage=usage,
        )


def _usage_headers(headers: Mapping[str, str]) -> tuple[int, int] | None:
    normalized = {str(key).lower(): value for key, value in headers.items()}
    try:
        input_tokens = int(normalized["x-usage-input-tokens"])
        output_tokens = int(normalized["x-usage-output-tokens"])
    except (KeyError, TypeError, ValueError):
        return None
    if input_tokens < 0 or output_tokens < 0:
        return None
    return input_tokens, output_tokens


def _parts_text(parts: object) -> str | None:
    if not isinstance(parts, list):
        return None
    text = [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    ]
    return "".join(text) if text else None


def _assistant_text(body: object) -> str | None:
    """Parse the documented message.content or assistant id/role/parts response."""
    if not isinstance(body, dict):
        return None
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            if isinstance(message.get("content"), str):
                return message["content"]
            if (parts_text := _parts_text(message.get("parts"))) is not None:
                return parts_text
    if body.get("role") == "assistant":
        if isinstance(body.get("content"), str):
            return body["content"]
        return _parts_text(body.get("parts"))
    return None
