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
                prompt_token_count=10, candidates_token_count=5
            ),
        )


class FakeRag:
    def __init__(self):
        self.list_calls = []
        self.retrieve_calls = []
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
        return SimpleNamespace(
            contexts=SimpleNamespace(
                contexts=[
                    SimpleNamespace(
                        text="Synthetischer Vertragstext",
                        source_uri="https://example.invalid/synthetic",
                    )
                ]
            ),
            usage_metadata=SimpleNamespace(
                prompt_token_count=3, candidates_token_count=0
            ),
        )


class FakeLangdockTransport:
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
    return BenchmarkProviderFactory(
        config,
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
        genai_client_factory=lambda _timeout: genai,
        rag_client_factory=lambda: rag,
        langdock_transport=transport,
        langdock_cost_reservation_microunits=1,
        judge_cost_ceiling_microunits_per_call=1,
        judge=DeterministicMockJudge(),
    )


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
        mock=True,
    )

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    assert report["overall"]["denominator"] == 2
    assert report["paired_correctness_a_minus_b"]["n"] == 1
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
    factory.genai_client_factory = lambda _timeout: created.append("genai")
    factory.rag_client_factory = lambda: created.append("rag")

    with pytest.raises(Exception, match="authorization and bindings"):
        factory.build()

    assert created == []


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
