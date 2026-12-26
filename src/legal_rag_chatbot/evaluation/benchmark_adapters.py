"""Provider-neutral benchmark answer adapters.

Live providers are disabled unless an explicit gate is open.  No answer provider
receives gold labels or relevance metadata.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol
from urllib.request import Request, urlopen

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
class BenchmarkUsage:
    tokens: int
    cost_microunits: int

    def __post_init__(self) -> None:
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("tokens must be a non-negative integer.")
        if type(self.cost_microunits) is not int or self.cost_microunits < 0:
            raise ValueError("cost_microunits must be a non-negative integer.")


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
    ) -> tuple[int, dict]:
        """Return status and parsed JSON without returning credentials."""


class UrlLibTransport:
    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict,
        timeout_seconds: float,
    ) -> tuple[int, dict]:
        request = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=timeout_seconds) as response:
            return int(response.status), json.loads(response.read().decode("utf-8"))


class LocalRagAdapter:
    """Access-aware local/Vertex RAG adapter behind an explicit live gate."""

    def __init__(
        self,
        *,
        live_gate: bool = False,
        answer_fn: Callable[..., object] | None = None,
        usage_fn: Callable[[object], BenchmarkUsage] | None = None,
        spec: object | None = None,
    ) -> None:
        self.live_gate = live_gate
        self.answer_fn = answer_fn
        self.usage_fn = usage_fn
        self.spec = spec

    def run(self, request: BenchmarkRequest) -> BenchmarkResponse:
        if not request.access.groups or not request.access.groups.issubset(GROUPS):
            raise PermissionError("Benchmark access grants no valid readable groups.")
        if not self.live_gate:
            raise AdapterNotSupportedError(
                "Local RAG live execution is disabled. Pass live_gate=True and "
                "provide measured usage only after explicit authorization."
            )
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
        api_key: str | None = None,
        base_url: str = "https://api.langdock.com",
        transport: HttpTransport | None = None,
        timeout_seconds: float = 30.0,
        retries: int = 2,
        conservative_cost_microunits_per_call: int | None = None,
        spec: object | None = None,
    ) -> None:
        self.live_gate = live_gate
        self.agent_id = agent_id or os.environ.get("LANGDOCK_AGENT_ID")
        self.api_key = api_key or os.environ.get("LANGDOCK_API_KEY")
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
        self.timeout_seconds = float(timeout_seconds)
        self.retries = retries
        self.conservative_cost_microunits_per_call = (
            conservative_cost_microunits_per_call
        )
        self.spec = spec

    def knowledge_search(self, query: str, knowledge_folder_id: str) -> None:
        del query, knowledge_folder_id
        raise AdapterNotSupportedError(
            "Separate Langdock Knowledge Search is unsupported until the official "
            "endpoint and response schema are verified."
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
        if self.spec is None:
            raise AdapterNotSupportedError("Langdock requires a ProviderSpec.")

        messages: list[dict] = []
        for turn in request.history:
            messages.append(
                {
                    "id": f"history-{len(messages) + 1}",
                    "role": turn.role,
                    "parts": [{"type": "text", "text": turn.content}],
                }
            )
        messages.append(
            {
                "id": f"question-{len(messages) + 1}",
                "role": "user",
                "parts": [{"type": "text", "text": request.question}],
            }
        )
        payload = {
            "agentId": self.agent_id,
            "messages": messages,
            "stream": False,
            "maxSteps": 20,
        }
        for attempt in range(self.retries + 1):
            try:
                status, body = self.transport.post(
                    f"{self.base_url}/agent/v1/chat/completions",
                    headers={
                        "Authorization": "Bearer " + self.api_key,
                        "Content-Type": "application/json",
                    },
                    payload=payload,
                    timeout_seconds=self.timeout_seconds,
                )
            except Exception:
                if attempt == self.retries:
                    raise BenchmarkAdapterError(
                        "Langdock request failed after bounded retries."
                    ) from None
                time.sleep(2**attempt)
                continue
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

        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            raise BenchmarkAdapterError("Langdock response did not contain messages.")
        assistant = next(
            (
                message
                for message in reversed(body["messages"])
                if isinstance(message, dict)
                and message.get("role") == "assistant"
                and isinstance(message.get("content"), str)
            ),
            None,
        )
        if assistant is None:
            raise BenchmarkAdapterError("Langdock response lacked assistant text.")
        usage = body.get("usage")
        if not isinstance(usage, dict) or not isinstance(
            usage.get("total_tokens"), int
        ):
            raise BenchmarkAdapterError(
                "Langdock response did not provide verifiable token usage."
            )
        tokens = usage["total_tokens"]
        if tokens < 0:
            raise BenchmarkAdapterError("Langdock token usage was invalid.")
        return BenchmarkResponse(
            answer=assistant["content"],
            sources=(),
            usage=BenchmarkUsage(
                tokens=tokens,
                cost_microunits=(
                    self.conservative_cost_microunits_per_call * (attempt + 1)
                ),
            ),
        )
