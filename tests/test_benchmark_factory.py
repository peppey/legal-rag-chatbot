import json
from types import SimpleNamespace

import pytest

from legal_rag_chatbot.access import access_for_roles, chunk_file_name
from legal_rag_chatbot.evaluation import benchmark_runner
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    LangdockAdapter,
    LocalRagAdapter,
)
from legal_rag_chatbot.evaluation.benchmark_factory import (
    BenchmarkAuthorization,
    BenchmarkProviderFactory,
)
from legal_rag_chatbot.evaluation.benchmark_pipeline import (
    DeterministicMockJudge,
)
from legal_rag_chatbot.evaluation.benchmark_runner import BenchmarkConfig
from legal_rag_chatbot.evaluation.vertex_benchmark import VertexBenchmarkSession
from legal_rag_chatbot.llm import chat
from legal_rag_chatbot.llm.chat import Turn


@pytest.fixture
def synthetic_factory_inputs(tmp_path, monkeypatch):
    repository = tmp_path / "repo"
    repository.mkdir()
    monkeypatch.setattr(benchmark_runner, "PROJECT_ROOT", repository)
    dataset = tmp_path / "synthetic.json"
    dataset.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "SYN-001",
                        "question": "Und wie lange gilt das?",
                        "history": [
                            {"role": "user", "content": "Wie lange gilt der Vertrag?"}
                        ],
                        "reference_answer": "12 Monate.",
                        "category": "synthetic",
                        "difficulty": "leicht",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "confirmed": True,
                "corpus_sha256": "a" * 64,
                "groups": ["A", "Geteilt"],
            }
        ),
        encoding="utf-8",
    )
    config = BenchmarkConfig(
        dataset=dataset,
        corpus_manifest=manifest,
        output=tmp_path,
        roles=("a",),
        phase="dev",
        frozen_consent=False,
        seed=13,
        repetitions=1,
        max_questions=1,
        max_calls=10,
        max_tokens=100,
        max_cost_microunits=20,
    )
    auth = BenchmarkAuthorization(
        live_gate=True,
        external_question_consent=True,
        corpus_binding_confirmed=True,
        role_binding_confirmed=True,
        model_binding_confirmed=True,
        dedicated_provider_scope_confirmed=True,
        provider_spend_limit_confirmed=True,
        external_judge_consent=True,
    )
    monkeypatch.setenv("LANGDOCK_API_KEY", "synthetic-only")
    monkeypatch.setenv("LANGDOCK_AGENT_ID", "synthetic-agent")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("LANGDOCK_SPEND_LIMIT_MICROUNITS", "100")
    monkeypatch.setenv("VERTEX_SPEND_LIMIT_CONFIRMED", "1")
    monkeypatch.setenv("VERTEX_SPEND_LIMIT_MICROUNITS", "100")
    monkeypatch.setenv("VERTEX_BENCHMARK_SCOPE_CONFIRMED", "1")
    return tmp_path, config, auth


class FakeGenAi:
    def __init__(self):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        if getattr(config, "response_schema", None) is chat.RouteDecision:
            text = ""
            parsed = chat.RouteDecision(
                question="Und wie lange gilt das?", route="corpus"
            )
        elif config.system_instruction == chat.REWRITE_PROMPT:
            text = "Wie lange gilt der Vertrag?"
            parsed = None
        else:
            text = "Der Vertrag gilt 12 Monate [1]."
            parsed = None
        return SimpleNamespace(
            text=text,
            parsed=parsed,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10, candidates_token_count=5, total_token_count=15
            ),
        )


class FakeRag:
    def __init__(self, *, include_usage=True):
        self.list_calls = []
        self.retrieve_calls = []
        self.include_usage = include_usage
        self.rag = SimpleNamespace(
            list_files=self.list_files,
            retrieve_contexts=self.retrieve_contexts,
        )

    def list_files(self, *, name, config):
        self.list_calls.append((name, config))
        groups = ("A", "Geteilt")
        return SimpleNamespace(
            rag_files=[
                SimpleNamespace(
                    display_name=chunk_file_name(group),
                    name=f"projects/fake/ragFiles/{group}",
                )
                for group in groups
            ]
        )

    def retrieve_contexts(self, *, vertex_rag_store, query, config):
        self.retrieve_calls.append(
            (
                tuple(vertex_rag_store.rag_resources[0].rag_file_ids),
                config.http_options.retry_options.attempts,
                config.http_options.timeout,
                query.rag_retrieval_config.ranking.rank_service.model_name,
            )
        )
        response = SimpleNamespace(
            contexts=SimpleNamespace(
                contexts=[
                    SimpleNamespace(
                        text="Synthetischer Vertragstext",
                        source_uri="https://example.invalid/synthetic",
                    )
                ]
            )
        )
        if self.include_usage:
            response.usage_metadata = SimpleNamespace(
                prompt_token_count=3, candidates_token_count=0, total_token_count=3
            )
        return response


class FakeLangdockTransport:
    __benchmark_offline__ = True

    def __init__(self):
        self.calls = []

    def post(self, url, *, headers, payload, timeout_seconds):
        self.calls.append((url, headers, payload, timeout_seconds))
        return (
            200,
            {"messages": [{"role": "assistant", "content": "Mock-Antwort [1]"}]},
            {"x-usage-input-tokens": "4", "x-usage-output-tokens": "3"},
        )


def _factory(config, auth, genai, rag, transport):
    def genai_client_factory(_timeout):
        return genai

    def rag_client_factory():
        return rag

    genai_client_factory.__benchmark_offline__ = True
    rag_client_factory.__benchmark_offline__ = True
    return BenchmarkProviderFactory(
        config,
        offline_test_mode=True,
        corpus_sha256="a" * 64,
        corpus_groups=("A", "Geteilt"),
        manifest_confirmed=True,
        authorization=auth,
        local_model=chat.MODEL,
        local_attempt_limit=5,
        local_token_limit=50,
        local_cost_reservation_microunits=1,
        local_token_reservation=5,
        langdock_token_limit=10,
        timeout_seconds=30,
        sdk_timeout_seconds=5,
        genai_client_factory=genai_client_factory,
        rag_client_factory=rag_client_factory,
        langdock_transport=transport,
        langdock_cost_reservation_microunits=1,
        judge_cost_ceiling_microunits_per_call=1,
        judge_token_reservation_per_call=10,
        judge=DeterministicMockJudge(),
    )


def _mark_offline(factory):
    factory.__benchmark_offline__ = True
    return factory


def test_factory_creates_real_adapter_classes_and_runs_complete_synthetic_report(
    synthetic_factory_inputs,
):
    output_parent, config, auth = synthetic_factory_inputs
    genai = FakeGenAi()
    rag = FakeRag()
    transport = FakeLangdockTransport()

    result = _factory(config, auth, genai, rag, transport).build()

    assert isinstance(result.providers[0], LocalRagAdapter)
    assert isinstance(result.providers[1], LangdockAdapter)
    assert result.providers[0].spec.corpus_sha256 == "a" * 64
    assert result.providers[1].spec.groups == ("A", "Geteilt")

    from legal_rag_chatbot.evaluation.benchmark_pipeline import run_provider_pipeline

    cases = json.loads(config.dataset.read_text(encoding="utf-8"))["questions"]
    output = run_provider_pipeline(
        config,
        cases,
        result.providers,
        result.provider_names,
        judge=result.judge,
        judge_name=result.judge_name,
        judge_token_reservation_per_call=result.judge_token_reservation_per_call,
        mock=True,
    )

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    assert report["overall"]["denominator"] == 2
    assert report["paired_correctness_a_minus_b"]["n"] == 1
    assert report["judge_budget"]["total_token_reservation"] == 20
    assert report["judge_budget"]["measured_tokens"] is None
    usage_by_arm = report["resource_usage_by_blind_arm"]
    assert {usage_by_arm[arm]["tokens"] for arm in ("A", "B")} == {33, 7}
    assert all(
        usage_by_arm[arm]["expected_answers"] == 1
        and usage_by_arm[arm]["unattempted_answers"] == 0
        for arm in ("A", "B")
    )
    assert all(
        "reference_answer" not in str(item) for item in checkpoint["state"]["results"]
    )
    assert len(genai.calls) == 2
    assert len(rag.list_calls) == 1
    assert len(rag.retrieve_calls) == 1
    assert rag.retrieve_calls[0][0] == ("A", "Geteilt")
    assert rag.retrieve_calls[0][1] == 1
    assert (
        transport.calls[0][2]["messages"][0]["content"] == "Wie lange gilt der Vertrag?"
    )
    assert output.parent == output_parent


def test_chat_query_path_measures_route_rewrite_retrieval_ranker_and_answer():
    genai = FakeGenAi()
    rag = FakeRag()
    session = VertexBenchmarkSession(
        genai_client=genai,
        rag_client=rag,
        max_attempts=8,
        max_cost_microunits=20,
        reserve_cost_microunits_per_attempt=1,
        reserve_tokens_per_attempt=5,
        max_tokens=100,
        max_output_tokens=5,
        timeout_seconds=30,
        sdk_timeout_seconds=5,
    )
    history = (Turn("user", "Wie lange gilt der Vertrag?"),)

    chat.decide_route(
        "Und wie lange gilt das?",
        history,
        ["synthetic.txt"],
        benchmark_context=session,
    )
    chat.standalone_question(
        "Und wie lange gilt das?",
        history,
        benchmark_context=session,
    )
    answer = chat.answer_with_sources(
        "Wie lange gilt der Vertrag?",
        history=(),
        search_mode="corpus",
        access=access_for_roles("benchmark", ("a",)),
        benchmark_context=session,
    )

    usage = session.usage()
    assert answer.text.endswith("[1].")
    assert usage.operations == (
        "route",
        "rewrite",
        "list_rag_files",
        "retrieval_ranker",
        "answer",
    )
    assert usage.attempts == 5
    assert usage.tokens == 15 * 3 + 3
    assert rag.retrieve_calls[0][0] == ("A", "Geteilt")
    assert all(call[1] == 1 and call[2] <= 5000 for call in rag.retrieve_calls)


def test_query_retry_is_metered_with_sdk_retry_disabled():
    class RetryRuntimeError(RuntimeError):
        def code(self):
            return 503

    class RetryOnceRag(FakeRag):
        def retrieve_contexts(self, *, vertex_rag_store, query, config):
            if not self.retrieve_calls:
                self.retrieve_calls.append(
                    (
                        tuple(vertex_rag_store.rag_resources[0].rag_file_ids),
                        config.http_options.retry_options.attempts,
                        config.http_options.timeout,
                        query.rag_retrieval_config.ranking.rank_service.model_name,
                    )
                )
                raise RetryRuntimeError()
            return super().retrieve_contexts(
                vertex_rag_store=vertex_rag_store,
                query=query,
                config=config,
            )

    rag = RetryOnceRag()
    session = VertexBenchmarkSession(
        genai_client=FakeGenAi(),
        rag_client=rag,
        max_attempts=5,
        max_cost_microunits=10,
        reserve_cost_microunits_per_attempt=1,
        reserve_tokens_per_attempt=5,
        max_tokens=30,
        max_output_tokens=5,
        timeout_seconds=30,
        sdk_timeout_seconds=5,
        retries_per_operation=1,
        sleeper=lambda _delay: None,
    )

    chat.answer_with_sources(
        "Wie lange gilt der Vertrag?",
        search_mode="corpus",
        access=access_for_roles("benchmark", ("a",)),
        benchmark_context=session,
    )

    assert len(rag.retrieve_calls) == 2
    assert [call[1] for call in rag.retrieve_calls] == [1, 1]
    assert session.usage().attempts == 4
    assert session.usage().operations == (
        "list_rag_files",
        "retrieval_ranker",
        "retrieval_ranker",
        "answer",
    )


def test_missing_rag_usage_is_na_in_the_blind_resource_report(
    synthetic_factory_inputs,
):
    _tmp, config, auth = synthetic_factory_inputs
    result = _factory(
        config,
        auth,
        FakeGenAi(),
        FakeRag(include_usage=False),
        FakeLangdockTransport(),
    ).build()
    from legal_rag_chatbot.evaluation.benchmark_pipeline import run_provider_pipeline

    cases = json.loads(config.dataset.read_text(encoding="utf-8"))["questions"]
    output = run_provider_pipeline(
        config,
        cases,
        result.providers,
        result.provider_names,
        judge=result.judge,
        judge_name=result.judge_name,
        mock=True,
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    local_usage = next(
        usage
        for usage in report["resource_usage_by_blind_arm"].values()
        if usage["not_applicable_operations"].get("list_rag_files")
    )

    assert local_usage["tokens"] is None
    assert local_usage["tokens_denominator"] == 0
    assert local_usage["observed_tokens_partial"] == 30
    assert local_usage["observed_tokens_partial_denominator"] == 1
    assert local_usage["unavailable_operations"] == {"retrieval_ranker": 1}


def test_retry_unknown_usage_remains_na_in_blind_report(synthetic_factory_inputs):
    class RetryableError(RuntimeError):
        def code(self):
            return 503

    class RetryGenAi(FakeGenAi):
        def generate_content(self, **kwargs):
            if not self.calls:
                self.calls.append(None)
                raise RetryableError()
            return super().generate_content(**kwargs)

    _tmp, config, auth = synthetic_factory_inputs
    factory = _factory(config, auth, RetryGenAi(), FakeRag(), FakeLangdockTransport())
    factory.retries_per_operation = 1
    result = factory.build()
    from legal_rag_chatbot.evaluation.benchmark_pipeline import run_provider_pipeline

    cases = json.loads(config.dataset.read_text(encoding="utf-8"))["questions"]
    output = run_provider_pipeline(
        config,
        cases,
        result.providers,
        result.provider_names,
        judge=result.judge,
        judge_name=result.judge_name,
        judge_token_reservation_per_call=result.judge_token_reservation_per_call,
        mock=True,
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    local = next(
        usage
        for usage in report["resource_usage_by_blind_arm"].values()
        if usage["unavailable_operations"]
    )
    assert local["tokens"] is None
    assert local["tokens_denominator"] == 0
    assert local["observed_tokens_partial"] == 33
    assert local["unavailable_operations"] == {"rewrite": 1}
    assert local["reserved_tokens"] == 25
    assert local["physical_calls"] == 5


def test_judge_token_cap_rejected_before_provider_client_construction(
    synthetic_factory_inputs,
):
    _tmp, config, auth = synthetic_factory_inputs
    factory = _factory(config, auth, object(), object(), FakeLangdockTransport())
    created = []
    factory.genai_client_factory = _mark_offline(
        lambda _timeout: created.append("genai")
    )
    factory.rag_client_factory = _mark_offline(lambda: created.append("rag"))
    factory.judge_token_reservation_per_call = 21

    with pytest.raises(Exception, match="reservations exceed"):
        factory.build()
    assert created == []


def test_injected_answer_eval_judge_reports_unavailable_usage(
    synthetic_factory_inputs,
):
    class FakeJudgeClient:
        __benchmark_offline__ = True

    calls = []

    @_mark_offline
    def fake_judge(_client, question, _answer):
        calls.append(question["question"])
        return {"correctness": "richtig"}

    _tmp, config, auth = synthetic_factory_inputs
    factory = _factory(config, auth, FakeGenAi(), FakeRag(), FakeLangdockTransport())
    factory.judge = None
    factory.judge_client = FakeJudgeClient()
    factory.judge_fn = fake_judge
    result = factory.build()
    from legal_rag_chatbot.evaluation.benchmark_pipeline import run_provider_pipeline

    cases = json.loads(config.dataset.read_text(encoding="utf-8"))["questions"]
    output = run_provider_pipeline(
        config,
        cases,
        result.providers,
        result.provider_names,
        judge=result.judge,
        judge_name=result.judge_name,
        judge_token_reservation_per_call=result.judge_token_reservation_per_call,
        mock=True,
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert len(calls) == 2
    assert report["judge_budget"]["unavailable_usage_calls"] == 2
    assert report["judge_budget"]["measured_tokens"] is None
    assert report["judge_budget"]["measured_tokens_denominator"] == 0
    assert report["judge_budget"]["total_token_reservation"] == 20
    assert report["judge_budget"]["token_reservation_is_hard_limit"] is False


def test_factory_checks_all_authorization_before_constructing_clients(
    synthetic_factory_inputs,
):
    _tmp, config, auth = synthetic_factory_inputs
    created = []
    denied = BenchmarkAuthorization(
        live_gate=False,
        external_question_consent=auth.external_question_consent,
        corpus_binding_confirmed=auth.corpus_binding_confirmed,
        role_binding_confirmed=auth.role_binding_confirmed,
        model_binding_confirmed=auth.model_binding_confirmed,
        dedicated_provider_scope_confirmed=auth.dedicated_provider_scope_confirmed,
        provider_spend_limit_confirmed=auth.provider_spend_limit_confirmed,
        external_judge_consent=auth.external_judge_consent,
    )
    factory = _factory(
        config,
        denied,
        genai=object(),
        rag=object(),
        transport=FakeLangdockTransport(),
    )
    factory.genai_client_factory = _mark_offline(
        lambda _timeout: created.append("genai")
    )
    factory.rag_client_factory = _mark_offline(lambda: created.append("rag"))

    with pytest.raises(Exception, match="authorization and bindings"):
        factory.build()

    assert created == []


def test_factory_live_mode_stays_closed_before_constructing_any_client(
    synthetic_factory_inputs,
):
    _tmp, config, auth = synthetic_factory_inputs
    created = []
    factory = _factory(
        config,
        auth,
        genai=object(),
        rag=object(),
        transport=FakeLangdockTransport(),
    )
    factory.offline_test_mode = False
    factory.genai_client_factory = lambda _timeout: created.append("genai")
    factory.rag_client_factory = lambda: created.append("rag")

    with pytest.raises(Exception, match="hard provider-side"):
        factory.build()

    assert created == []


def test_factory_rejects_unmarked_provider_factories_before_construction(
    synthetic_factory_inputs,
):
    _tmp, config, auth = synthetic_factory_inputs
    created = []
    factory = _factory(
        config,
        auth,
        genai=object(),
        rag=object(),
        transport=FakeLangdockTransport(),
    )
    factory.genai_client_factory = lambda _timeout: created.append("genai")

    with pytest.raises(Exception, match="explicitly marked offline"):
        factory.build()

    assert created == []


def test_default_genai_client_config_disables_sdk_retries(monkeypatch):
    from google import genai

    from legal_rag_chatbot.evaluation.benchmark_factory import (
        _default_genai_client,
    )

    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(genai, "Client", fake_client)
    _default_genai_client(timeout_seconds=4)

    assert captured["http_options"].retry_options.attempts == 1
    assert captured["http_options"].timeout == 4000


def test_cli_injected_pipeline_requires_consents_and_dry_run_never_builds_clients(
    synthetic_factory_inputs,
):
    _tmp, config, _auth = synthetic_factory_inputs
    args = [
        "--dataset",
        str(config.dataset),
        "--corpus-manifest",
        str(config.corpus_manifest),
        "--output",
        str(config.output),
        "--role",
        "a",
        "--phase",
        "dev",
        "--seed",
        "13",
        "--repetitions",
        "1",
        "--max-questions",
        "1",
        "--max-calls",
        "10",
        "--max-tokens",
        "100",
        "--max-cost-microunits",
        "20",
        "--live-gate",
    ]
    calls = []

    def factory(*_args):
        calls.append("built")
        raise AssertionError("must not build without separate consent")

    assert benchmark_runner.main(args, provider_factory=factory) == 1
    assert calls == []
    assert benchmark_runner.main(args + ["--dry-run"], provider_factory=factory) == 0
    assert calls == []


def test_cli_runs_factory_pipeline_with_explicit_synthetic_consents(
    synthetic_factory_inputs,
):
    _tmp, config, auth = synthetic_factory_inputs
    genai = FakeGenAi()
    rag = FakeRag()
    transport = FakeLangdockTransport()
    calls = []

    def factory(received_config, received_auth):
        calls.append(received_auth)
        return _factory(received_config, received_auth, genai, rag, transport).build()

    args = [
        "--dataset",
        str(config.dataset),
        "--corpus-manifest",
        str(config.corpus_manifest),
        "--output",
        str(config.output),
        "--role",
        "a",
        "--phase",
        "dev",
        "--seed",
        "13",
        "--repetitions",
        "1",
        "--max-questions",
        "1",
        "--max-calls",
        "10",
        "--max-tokens",
        "100",
        "--max-cost-microunits",
        "20",
        "--live-gate",
        "--external-question-consent",
        "--confirm-corpus-binding",
        "--confirm-role-binding",
        "--confirm-model-binding",
        "--confirm-dedicated-provider-scope",
        "--confirm-provider-spend-limit",
        "--external-judge-consent",
    ]

    assert benchmark_runner.main(args, provider_factory=factory) == 0
    assert calls == [auth]
