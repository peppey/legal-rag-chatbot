import copy
import json
import os
from dataclasses import replace

import pytest

from legal_rag_chatbot import prompts
from legal_rag_chatbot.evaluation import benchmark_runner as runner
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    BenchmarkResponse,
    BenchmarkSource,
    BenchmarkUsage,
)


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(runner, "PROJECT_ROOT", repo)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "SYN-001",
                        "question": "private question",
                        "history": [{"role": "user", "content": "private history"}],
                        "reference_answer": "must not be sent",
                        "category": "synthetic",
                        "difficulty": "leicht",
                    },
                    {
                        "id": "SYN-002",
                        "question": "another question",
                        "reference_answer": "Eine zweite Antwort.",
                        "category": "synthetic",
                        "difficulty": "mittel",
                    },
                ]
            }
        )
    )
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "confirmed": True,
                "corpus_sha256": "a" * 64,
                "groups": ["A", "Geteilt"],
            }
        )
    )
    config = runner.BenchmarkConfig(
        dataset=dataset,
        corpus_manifest=manifest,
        output=tmp_path,
        roles=("a",),
        phase="dev",
        frozen_consent=False,
        seed=7,
        repetitions=2,
        max_questions=2,
        max_calls=8,
        max_tokens=800,
        max_cost_microunits=80,
    )

    class MockProvider:
        def __init__(self, identity):
            self.spec = runner.ProviderSpec(
                identity, "a" * 64, prompts.fingerprint(), ("A", "Geteilt"), 100, 10
            )
            self.calls = []

        def run(self, request):
            history = [(turn.role, turn.content) for turn in request.history]
            self.calls.append((request.question, history))
            assert request.access.groups == {"A", "Geteilt"}
            return BenchmarkResponse(
                answer="private response",
                sources=(BenchmarkSource(number=1, text="private excerpt"),),
                usage=BenchmarkUsage(tokens=12, cost_microunits=3),
            )

    return config, MockProvider


def test_same_input_reproducibility_and_private_checkpoint(setup_run, capsys):
    config, provider = setup_run
    a, b = provider("a"), provider("b")
    path = runner.run_benchmark(config, (a, b))
    assert sorted(a.calls) == sorted(b.calls)
    assert len(a.calls) == 4
    assert os.stat(path).st_mode & 0o777 == 0o700
    checkpoint = path / "checkpoint.json"
    assert os.stat(checkpoint).st_mode & 0o777 == 0o600
    raw = checkpoint.read_text()
    assert "private question" not in raw
    assert "private history" not in raw
    assert "private response" in raw and "private excerpt" in raw
    assert "must not be sent" not in raw
    assert str(config.dataset) not in raw
    assert str(config.corpus_manifest) not in raw
    assert capsys.readouterr() == ("", "")
    c, d = provider("a"), provider("b")
    other = runner.run_benchmark(config, (c, d))
    results = json.loads(raw)["state"]["results"]
    other_results = json.loads((other / "checkpoint.json").read_text())
    assert results == other_results["state"]["results"]


def test_resume_and_binding(setup_run, monkeypatch):
    config, provider = setup_run
    a, b = provider("a"), provider("b")
    original = runner._write_state
    interrupted = []

    def interrupt(directory, state):
        original(directory, state)
        if len(state["results"]) == 1 and not interrupted:
            interrupted.append(directory)
            raise RuntimeError("interruption")

    monkeypatch.setattr(runner, "_write_state", interrupt)
    with pytest.raises(RuntimeError):
        runner.run_benchmark(config, (a, b))
    monkeypatch.setattr(runner, "_write_state", original)
    resumed = replace(config, output=interrupted[0])
    with pytest.raises(runner.BenchmarkError):
        runner.run_benchmark(replace(resumed, seed=8), (a, b), resume=True)
    assert runner.run_benchmark(resumed, (a, b), resume=True) == interrupted[0]
    assert len(a.calls) + len(b.calls) == 8
    copied_dataset = config.output / "dataset-copy.json"
    copied_manifest = config.output / "manifest-copy.json"
    copied_dataset.write_bytes(config.dataset.read_bytes())
    copied_manifest.write_bytes(config.corpus_manifest.read_bytes())
    runner.run_benchmark(
        replace(resumed, dataset=copied_dataset, corpus_manifest=copied_manifest),
        (a, b),
        resume=True,
    )
    assert len(a.calls) + len(b.calls) == 8


def test_error_sanitized_and_uncertain_call_is_never_retried(setup_run):
    config, provider = setup_run
    a, b = provider("a"), provider("b")

    def fail(_request):
        raise ValueError("private secret provider traceback")

    a.run = fail
    b.run = fail
    with pytest.raises(runner.BenchmarkError, match="Adapter failed") as error:
        runner.run_benchmark(config, (a, b))
    assert "private secret" not in str(error.value)
    path = next(config.output.glob("benchmark-*"))
    assert "private secret" not in (path / "checkpoint.json").read_text()
    with pytest.raises(runner.BenchmarkError, match="cannot resume"):
        runner.run_benchmark(replace(config, output=path), (a, b), resume=True)


def test_missing_usage_is_terminal(setup_run):
    config, provider = setup_run
    a, b = provider("a"), provider("b")
    a.run = b.run = lambda _: BenchmarkResponse(answer="private answer")
    with pytest.raises(runner.BenchmarkError, match="usage could not be bounded"):
        runner.run_benchmark(config, (a, b))
    path = next(config.output.glob("benchmark-*"))
    assert "private answer" not in (path / "checkpoint.json").read_text()
    with pytest.raises(runner.BenchmarkError, match="cannot resume"):
        runner.run_benchmark(replace(config, output=path), (a, b), resume=True)


def test_resume_rejects_malformed_results_even_with_recomputed_hash(setup_run):
    config, provider = setup_run
    a, b = provider("a"), provider("b")
    path = runner.run_benchmark(config, (a, b))
    checkpoint = path / "checkpoint.json"
    original = json.loads(checkpoint.read_text())["state"]
    calls = len(a.calls) + len(b.calls)
    resumed = replace(config, output=path)

    def remove_answer(result):
        del result["answer"]

    def invalid_index(result):
        result["question_index"] = True

    def excess_tokens(result):
        result["usage"]["tokens"] = 101

    def excess_cost(result):
        result["usage"]["cost_microunits"] = 11

    def invalid_source(result):
        result["sources"][0]["number"] = 0

    def extra_field(result):
        result["unexpected"] = "value"

    for mutate in (
        remove_answer,
        invalid_index,
        excess_tokens,
        excess_cost,
        invalid_source,
        extra_field,
    ):
        state = copy.deepcopy(original)
        mutate(state["results"][0])
        envelope = {"state": state, "sha256": runner._digest(runner._encoded(state))}
        checkpoint.write_bytes(runner._encoded(envelope))
        with pytest.raises(runner.BenchmarkError, match="Invalid checkpoint"):
            runner.run_benchmark(resumed, (a, b), resume=True)
    assert len(a.calls) + len(b.calls) == calls


def test_fail_closed_boundaries(setup_run):
    config, provider = setup_run
    a, b = provider("a"), provider("b")
    for bad in (
        replace(config, max_tokens=799),
        replace(config, max_cost_microunits=79),
        replace(config, phase="frozen"),
        replace(config, roles=("a", "unknown")),
        replace(config, output=runner.PROJECT_ROOT / "inside"),
    ):
        with pytest.raises(runner.BenchmarkError):
            runner.run_benchmark(bad, (a, b))
    link = config.output / "link"
    link.symlink_to(runner.PROJECT_ROOT, target_is_directory=True)
    with pytest.raises(runner.BenchmarkError):
        runner.run_benchmark(replace(config, output=link / "inside"), (a, b))
    outward_link = runner.PROJECT_ROOT / "outside-link"
    outward_link.symlink_to(config.output, target_is_directory=True)
    with pytest.raises(runner.BenchmarkError):
        runner.run_benchmark(replace(config, output=outward_link), (a, b))
    with pytest.raises(runner.BenchmarkError):
        runner.run_benchmark(config, (object(), b))
    assert not a.calls and not b.calls


def test_cli_dry_run_never_executes(setup_run, capsys):
    config, _ = setup_run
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
        "7",
        "--repetitions",
        "2",
        "--max-questions",
        "2",
        "--max-calls",
        "8",
        "--max-tokens",
        "800",
        "--max-cost-microunits",
        "80",
    ]
    assert runner.main(args + ["--dry-run"]) == 0
    assert runner.main(args) == 1
    assert not list(config.output.glob("benchmark-*"))
    assert capsys.readouterr() == (
        "",
        "Select --mock-demo for the offline pipeline or --dry-run to validate inputs.\n",
    )


def test_complete_mock_pipeline_has_blinding_report_and_no_gold_in_provider_calls(
    setup_run,
) -> None:
    config, _ = setup_run
    config = replace(config, repetitions=1)
    from legal_rag_chatbot.evaluation.benchmark_pipeline import run_mock_pipeline

    output = run_mock_pipeline(config)

    report = json.loads((output / "report.json").read_text())
    mapping = json.loads((output / "private-mapping.json").read_text())
    checkpoint = json.loads((output / "checkpoint.json").read_text())
    assert report["kind"] == "offline_mock_benchmark"
    assert report["overall"]["denominator"] == 4
    assert report["human_review"] == "required"
    assert "gold_leaked_to_answer_providers" in report
    assert report["gold_leaked_to_answer_providers"] is False
    assert len(mapping) == 2
    assert all(
        "reference_answer" not in str(result)
        for result in checkpoint["state"]["results"]
    )


def test_mock_pipeline_bootstraps_repetitions_at_case_level(setup_run) -> None:
    config, _ = setup_run
    from legal_rag_chatbot.evaluation.benchmark_pipeline import run_mock_pipeline

    output = run_mock_pipeline(config)

    report = json.loads((output / "report.json").read_text())
    assert report["overall"]["denominator"] == 8
    assert report["paired_correctness_a_minus_b"]["n"] == 2


def test_terminal_provider_error_is_reported_with_stratified_denominator(
    setup_run,
) -> None:
    config, _ = setup_run
    cases = json.loads(config.dataset.read_text())["questions"]
    from legal_rag_chatbot.evaluation.benchmark_pipeline import (
        DeterministicMockJudge,
        run_provider_pipeline,
    )

    class FailingProvider:
        def __init__(self, identity: str) -> None:
            self.spec = runner.ProviderSpec(
                identity,
                "a" * 64,
                prompts.fingerprint(),
                ("A", "Geteilt"),
                100,
                10,
            )

        def run(self, _request):
            raise RuntimeError("synthetic failure")

    output = run_provider_pipeline(
        config,
        cases,
        (FailingProvider("failure-a"), FailingProvider("failure-b")),
        ("failure-a", "failure-b"),
        judge=DeterministicMockJudge(),
        judge_name="offline-test-judge",
        mock=True,
    )

    report = json.loads((output / "report.json").read_text())
    assert report["overall"]["denominator"] == 0
    assert report["overall"]["missing_or_error"] == 8
    assert report["by_category"]["synthetic"]["missing_or_error"] == 8
    assert report["by_difficulty"]["leicht"]["missing_or_error"] > 0
    assert report["paired_correctness_a_minus_b"]["n"] == 0
    error_bounds = report["resource_usage_by_blind_arm"].values()
    assert (
        sum(usage["error_cost_upper_bound_microunits"] for usage in error_bounds) == 10
    )
    assert (
        sum(usage["error_cost_upper_bound_denominator"] for usage in error_bounds) == 1
    )


def test_cli_mock_demo_runs_offline_pipeline(setup_run) -> None:
    config, _ = setup_run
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
        "7",
        "--repetitions",
        "1",
        "--max-questions",
        "2",
        "--max-calls",
        "4",
        "--max-tokens",
        "800",
        "--max-cost-microunits",
        "80",
        "--mock-demo",
    ]

    assert runner.main(args) == 0
    output = next(path for path in config.output.glob("benchmark-*") if path.is_dir())
    assert (output / "report.json").is_file()
    assert (output / "private-mapping.json").is_file()


def test_cli_live_gate_fails_before_any_provider_call(setup_run, capsys) -> None:
    config, _ = setup_run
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
        "7",
        "--repetitions",
        "1",
        "--max-questions",
        "2",
        "--max-calls",
        "4",
        "--max-tokens",
        "800",
        "--max-cost-microunits",
        "80",
        "--live-gate",
    ]

    assert runner.main(args) == 1
    assert "explicit data, corpus, role, model" in capsys.readouterr().err
    assert not list(config.output.glob("benchmark-*"))
