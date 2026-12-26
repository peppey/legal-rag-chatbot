"""Explicitly authorized, injectable provider construction for benchmark runs."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from legal_rag_chatbot import prompts
from legal_rag_chatbot.access import Access, access_for_roles
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkSource,
    BenchmarkUsage,
    LangdockAdapter,
    LocalRagAdapter,
)
from legal_rag_chatbot.evaluation.benchmark_pipeline import (
    AnswerEvalJudgeAdapter,
    MockJudge,
)
from legal_rag_chatbot.evaluation.benchmark_runner import (
    BenchmarkConfig,
    BenchmarkError,
    ProviderSpec,
    _inputs,
)
from legal_rag_chatbot.evaluation.vertex_benchmark import VertexBenchmarkSession


@dataclass(frozen=True)
class BenchmarkAuthorization:
    live_gate: bool
    external_question_consent: bool
    corpus_binding_confirmed: bool
    role_binding_confirmed: bool
    model_binding_confirmed: bool
    dedicated_provider_scope_confirmed: bool
    provider_spend_limit_confirmed: bool
    external_judge_consent: bool


@dataclass(frozen=True)
class ProviderFactoryResult:
    providers: tuple[object, object]
    provider_names: tuple[str, str]
    judge: MockJudge
    judge_name: str
    judge_token_reservation_per_call: int


def _default_genai_client(timeout_seconds: float):
    from google import genai
    from google.genai import types

    return genai.Client(
        vertexai=True,
        project="legal-rag-chatbot",
        location="europe-west3",
        http_options=types.HttpOptions(
            timeout=round(timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _default_rag_client():
    import agentplatform

    return agentplatform.Client(project="legal-rag-chatbot", location="europe-west3")


def _is_offline_component(component: object) -> bool:
    return getattr(component, "__benchmark_offline__", False) is True


class BenchmarkProviderFactory:
    """Create the local Vertex and Langdock adapters after all gates validate.

    Client factories are injectable for tests. No SDK client is constructed by
    this object until ``build`` has validated every authorization and binding.
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        offline_test_mode: bool = False,
        corpus_sha256: str,
        corpus_groups: tuple[str, ...],
        manifest_confirmed: bool,
        authorization: BenchmarkAuthorization,
        local_model: str,
        local_attempt_limit: int,
        local_token_limit: int,
        local_cost_reservation_microunits: int,
        local_token_reservation: int,
        langdock_token_limit: int,
        timeout_seconds: float,
        sdk_timeout_seconds: float,
        retries_per_operation: int = 0,
        langdock_retries: int = 0,
        langdock_cost_reservation_microunits: int = 1,
        judge_cost_ceiling_microunits_per_call: int = 1,
        judge_token_reservation_per_call: int | None = None,
        genai_client_factory: Callable[[float], object] | None = None,
        rag_client_factory: Callable[[], object] | None = None,
        langdock_transport: object | None = None,
        judge: MockJudge | None = None,
        judge_client: object | None = None,
        judge_fn: Callable[..., object] | None = None,
    ) -> None:
        self.offline_test_mode = offline_test_mode
        self.config = config
        self.corpus_sha256 = corpus_sha256
        self.corpus_groups = tuple(sorted(corpus_groups))
        self.manifest_confirmed = manifest_confirmed
        self.authorization = authorization
        self.local_model = local_model
        self.local_attempt_limit = local_attempt_limit
        self.local_token_limit = local_token_limit
        self.local_cost_reservation_microunits = local_cost_reservation_microunits
        self.local_token_reservation = local_token_reservation
        self.langdock_token_limit = langdock_token_limit
        self.timeout_seconds = timeout_seconds
        self.sdk_timeout_seconds = sdk_timeout_seconds
        self.retries_per_operation = retries_per_operation
        self.langdock_retries = langdock_retries
        self.langdock_cost_reservation_microunits = langdock_cost_reservation_microunits
        self.judge_cost_ceiling_microunits_per_call = (
            judge_cost_ceiling_microunits_per_call
        )
        self.judge_token_reservation_per_call = judge_token_reservation_per_call
        self.genai_client_factory = genai_client_factory or _default_genai_client
        self.rag_client_factory = rag_client_factory or _default_rag_client
        self.langdock_transport = langdock_transport
        self.judge = judge
        self.judge_client = judge_client
        self.judge_fn = judge_fn

    def _validate(self) -> Access:
        auth = self.authorization
        if not self.offline_test_mode:
            raise BenchmarkError(
                "Live provider construction remains closed until hard provider-side "
                "spend caps can be independently verified."
            )
        offline_components = [
            self.genai_client_factory,
            self.rag_client_factory,
            self.langdock_transport,
        ]
        judge_components = [self.judge, self.judge_client, self.judge_fn]
        offline_components.extend(
            component for component in judge_components if component is not None
        )
        if (
            self.judge is None and self.judge_client is None and self.judge_fn is None
        ) or not all(
            component is not None and _is_offline_component(component)
            for component in offline_components
        ):
            raise BenchmarkError(
                "Offline factory mode requires explicitly marked offline SDK, "
                "HTTP and judge adapters."
            )
        if not all(
            (
                auth.live_gate,
                auth.external_question_consent,
                auth.corpus_binding_confirmed,
                auth.role_binding_confirmed,
                auth.model_binding_confirmed,
                auth.dedicated_provider_scope_confirmed,
                auth.provider_spend_limit_confirmed,
                auth.external_judge_consent,
            )
        ):
            raise BenchmarkError(
                "Provider factory authorization and bindings are incomplete."
            )
        if (
            self.manifest_confirmed is not True
            or len(self.corpus_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.corpus_sha256)
        ):
            raise BenchmarkError("A confirmed corpus hash is required.")
        payloads, binding = _inputs(self.config)
        if binding["corpus_sha256"] != self.corpus_sha256 or set(
            binding["groups"]
        ) != set(self.corpus_groups):
            raise BenchmarkError("Factory corpus binding does not match the manifest.")
        access = access_for_roles("benchmark", self.config.roles)
        if set(self.corpus_groups) != set(access.groups):
            raise BenchmarkError("Corpus groups do not match the configured roles.")
        if (
            not self.local_model
            or not self.local_model.strip()
            or not isinstance(self.local_attempt_limit, int)
            or self.local_attempt_limit < 1
            or not isinstance(self.local_token_limit, int)
            or self.local_token_limit < 1
            or not isinstance(self.local_cost_reservation_microunits, int)
            or self.local_cost_reservation_microunits < 1
            or not isinstance(self.local_token_reservation, int)
            or self.local_token_reservation < 1
            or self.local_attempt_limit * self.local_cost_reservation_microunits
            > self.config.max_cost_microunits
            or self.local_attempt_limit * self.local_token_reservation
            > self.local_token_limit
            or self.sdk_timeout_seconds <= 0
            or self.timeout_seconds < self.sdk_timeout_seconds
            or not 0 <= self.retries_per_operation <= 3
            or not 0 <= self.langdock_retries <= 3
            or self.langdock_cost_reservation_microunits < 1
        ):
            raise BenchmarkError("Provider factory budgets are invalid.")

        if not os.environ.get("LANGDOCK_API_KEY") or not os.environ.get(
            "LANGDOCK_AGENT_ID"
        ):
            raise BenchmarkError("Langdock credentials must be configured in env.")
        if os.environ.get("LANGDOCK_SPEND_LIMIT_CONFIRMED") != "1":
            raise BenchmarkError("A confirmed Langdock spend limit is required.")
        try:
            spend_limit = int(os.environ["LANGDOCK_SPEND_LIMIT_MICROUNITS"])
        except (KeyError, ValueError):
            raise BenchmarkError("A Langdock spend limit is required.") from None
        langdock_bound = (
            self.langdock_retries + 1
        ) * self.langdock_cost_reservation_microunits
        if os.environ.get("VERTEX_SPEND_LIMIT_CONFIRMED") != "1":
            raise BenchmarkError("A confirmed Vertex spend limit is required.")
        if os.environ.get("VERTEX_BENCHMARK_SCOPE_CONFIRMED") != "1":
            raise BenchmarkError("A dedicated Vertex benchmark scope is required.")
        try:
            vertex_spend_limit = int(os.environ["VERTEX_SPEND_LIMIT_MICROUNITS"])
        except (KeyError, ValueError):
            raise BenchmarkError("A Vertex spend limit is required.") from None
        from legal_rag_chatbot.llm.chat import MODEL

        if (
            type(self.langdock_token_limit) is not int
            or self.langdock_token_limit < 1
            or type(self.judge_cost_ceiling_microunits_per_call) is not int
            or self.judge_cost_ceiling_microunits_per_call < 1
            or type(self.judge_token_reservation_per_call) is not int
            or self.judge_token_reservation_per_call < 1
            or spend_limit < langdock_bound
            or vertex_spend_limit
            < self.local_attempt_limit * self.local_cost_reservation_microunits
            or self.local_model != MODEL
        ):
            raise BenchmarkError("Langdock spend/cost ceiling is insufficient.")
        question_count = len(payloads)
        repetitions = self.config.repetitions
        answer_calls = question_count * repetitions
        judge_calls = question_count * repetitions * 2
        total_calls = (
            answer_calls * (self.local_attempt_limit + self.langdock_retries + 1)
            + judge_calls
        )
        total_tokens = (
            answer_calls * (self.local_token_limit + self.langdock_token_limit)
            + judge_calls * self.judge_token_reservation_per_call
        )
        total_cost = (
            answer_calls
            * (
                self.local_attempt_limit * self.local_cost_reservation_microunits
                + langdock_bound
            )
            + judge_calls * self.judge_cost_ceiling_microunits_per_call
        )
        if (
            total_calls > self.config.max_calls
            or total_tokens > self.config.max_tokens
            or total_cost > self.config.max_cost_microunits
        ):
            raise BenchmarkError(
                "Configured provider and judge reservations exceed the run budgets."
            )
        if self.langdock_transport is None:
            raise BenchmarkError(
                "Inject an explicitly approved Langdock transport before execution."
            )
        return access

    def build(self) -> ProviderFactoryResult:
        access = self._validate()
        local_genai_client = self.genai_client_factory(self.sdk_timeout_seconds)
        local_rag_client = self.rag_client_factory()
        local_spec = ProviderSpec(
            identity="local-vertex",
            corpus_sha256=self.corpus_sha256,
            prompt_hash=prompts.fingerprint(),
            groups=tuple(sorted(access.groups)),
            max_tokens=self.local_token_limit,
            max_cost_microunits=(
                self.local_attempt_limit * self.local_cost_reservation_microunits
            ),
            max_attempts=self.local_attempt_limit,
        )

        def run_local(request: BenchmarkRequest) -> BenchmarkResponse:
            session = VertexBenchmarkSession(
                genai_client=local_genai_client,
                rag_client=local_rag_client,
                max_attempts=self.local_attempt_limit,
                max_cost_microunits=local_spec.max_cost_microunits,
                reserve_cost_microunits_per_attempt=(
                    self.local_cost_reservation_microunits
                ),
                reserve_tokens_per_attempt=self.local_token_reservation,
                max_tokens=self.local_token_limit,
                max_output_tokens=self.local_token_reservation,
                timeout_seconds=self.timeout_seconds,
                sdk_timeout_seconds=self.sdk_timeout_seconds,
                retries_per_operation=self.retries_per_operation,
            )
            from legal_rag_chatbot.llm.chat import answer_with_sources

            answer = answer_with_sources(
                request.question,
                retrieve_k=request.top_k,
                context_k=request.context_k,
                history=request.history,
                search_mode="corpus",
                access=request.access,
                benchmark_context=session,
            )
            measured = session.usage()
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
                usage=BenchmarkUsage(
                    tokens=measured.tokens,
                    observed_tokens_partial=measured.observed_tokens_partial,
                    cost_microunits=measured.reserved_cost_microunits,
                    physical_calls=measured.attempts,
                    latency_ms=measured.latency_ms,
                    reserved_tokens=measured.reserved_tokens,
                    operations=measured.operations,
                    unavailable_operations=measured.unavailable_operations,
                    not_applicable_operations=measured.not_applicable_operations,
                    cost_basis="conservative_reservation",
                ),
            )

        local_adapter = LocalRagAdapter(
            live_gate=True,
            benchmark_call_fn=run_local,
            spec=local_spec,
        )
        langdock_bound = (
            self.langdock_retries + 1
        ) * self.langdock_cost_reservation_microunits
        langdock_spec = ProviderSpec(
            identity="langdock-agent",
            corpus_sha256=self.corpus_sha256,
            prompt_hash=prompts.fingerprint(),
            groups=tuple(sorted(access.groups)),
            max_tokens=self.langdock_token_limit,
            max_cost_microunits=langdock_bound,
            max_attempts=self.langdock_retries + 1,
        )
        langdock_adapter = LangdockAdapter(
            live_gate=True,
            retries=self.langdock_retries,
            transport=self.langdock_transport,
            conservative_cost_microunits_per_call=(
                self.langdock_cost_reservation_microunits
            ),
            spec=langdock_spec,
        )
        judge = self.judge or AnswerEvalJudgeAdapter(
            live_gate=True,
            external_consent=True,
            client=self.judge_client,
            judge_fn=self.judge_fn,
            cost_ceiling_microunits_per_call=(
                self.judge_cost_ceiling_microunits_per_call
            ),
        )
        return ProviderFactoryResult(
            providers=(local_adapter, langdock_adapter),
            provider_names=("local-vertex", "langdock-agent"),
            judge=judge,
            judge_name="injected-judge" if self.judge else "answer_eval",
            judge_token_reservation_per_call=self.judge_token_reservation_per_call,
        )
