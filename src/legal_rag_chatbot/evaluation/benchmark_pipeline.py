"""Offline-only mock benchmark pipeline and human-reviewable report."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

from legal_rag_chatbot import prompts
from legal_rag_chatbot.access import access_for_roles
from legal_rag_chatbot.evaluation.benchmark_adapters import (
    BenchmarkResponse,
    BenchmarkSource,
    BenchmarkUsage,
)
from legal_rag_chatbot.evaluation.benchmark_metrics import (
    create_blind_benchmark,
    create_judge_records,
    numeric_date_checks,
    paired_bootstrap,
)
from legal_rag_chatbot.evaluation.benchmark_runner import (
    BenchmarkConfig,
    BenchmarkError,
    ProviderSpec,
    run_benchmark,
)


class MockJudge(Protocol):
    def judge(self, record: Mapping[str, object]) -> dict:
        """Return independent synthetic judgments without provider identity."""


class DeterministicMockJudge:
    """Offline judge with deterministic, documented synthetic verdicts."""

    __benchmark_offline__ = True

    def judge(self, record: Mapping[str, object]) -> dict:
        answer = str(record.get("answer") or "")
        reference = str(record.get("reference_answer") or "")
        check = numeric_date_checks(answer, reference)
        if not answer.strip():
            correctness = "falsch"
        elif reference.lower() in answer.lower():
            correctness = "richtig"
        elif check["consistent"]:
            correctness = "teilweise"
        else:
            correctness = "falsch"
        return {
            "correctness": correctness,
            "completeness": "teilweise",
            "groundedness": "teilweise_belegt"
            if record.get("sources")
            else "nicht_beurteilbar",
            "citation_accuracy": "keine_zitate",
            "hallucination": False,
            "abstained": False,
            "human_review": "pending",
        }


class AnswerEvalJudgeAdapter:
    """Independently injectable wrapper around the existing answer_eval judge."""

    def __init__(
        self,
        *,
        live_gate: bool = False,
        external_consent: bool = False,
        client: object | None = None,
        judge_fn: Callable[..., object] | None = None,
        cost_ceiling_microunits_per_call: int | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.live_gate = live_gate
        self.external_consent = external_consent
        self.client = client
        self.judge_fn = judge_fn
        self.cost_ceiling_microunits_per_call = cost_ceiling_microunits_per_call
        self.timeout_seconds = timeout_seconds

    def judge(self, record: Mapping[str, object]) -> dict:
        if not self.live_gate or not self.external_consent:
            raise BenchmarkError(
                "External judge calls require a separately opened live gate and consent."
            )
        if (
            not isinstance(self.cost_ceiling_microunits_per_call, int)
            or self.cost_ceiling_microunits_per_call < 1
        ):
            raise BenchmarkError(
                "A judge cost ceiling is required before external calls."
            )
        from legal_rag_chatbot.evaluation import answer_eval
        from legal_rag_chatbot.llm.chat import Answer, Source

        if self.client is None:
            from google import genai
            from google.genai import types

            self.client = genai.Client(
                vertexai=True,
                project=answer_eval.PROJECT_ID,
                location=answer_eval.JUDGE_LOCATION,
                http_options=types.HttpOptions(
                    timeout=round(self.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        judge_fn = self.judge_fn or answer_eval.judge
        sources: list[Source] = []
        for source in record.get("sources", []):
            citation = source.get("citation")
            match = re.fullmatch(r"\[(\d+)\]", citation or "")
            if match is None:
                continue
            sources.append(
                Source(
                    number=int(match.group(1)),
                    document_id=None,
                    source_uri=None,
                    text=str(source.get("text", "")),
                )
            )
        question = {
            "question": str(record.get("question", "")),
            "reference_answer": str(record.get("reference_answer", "")),
            "category": (
                "nicht_im_korpus"
                if record.get("unanswerable")
                else str(record.get("category", ""))
            ),
        }
        answer = Answer(text=str(record.get("answer", "")), sources=sources)
        try:
            judgement = judge_fn(self.client, question, answer)
        except Exception:
            raise BenchmarkError("External judge call failed.") from None
        if hasattr(judgement, "model_dump"):
            return judgement.model_dump()
        if isinstance(judgement, dict):
            return judgement
        raise BenchmarkError("External judge returned an invalid judgment.")


class MockProvider:
    def __init__(
        self,
        identity: str,
        corpus_sha256: str,
        groups: tuple[str, ...],
        suffix: str,
    ) -> None:
        self.spec = ProviderSpec(
            identity=identity,
            corpus_sha256=corpus_sha256,
            prompt_hash=prompts.fingerprint(),
            groups=groups,
            max_tokens=100,
            max_cost_microunits=10,
        )
        self.suffix = suffix
        self.calls: list[tuple[str, tuple[tuple[str, str], ...]]] = []

    def run(self, request) -> BenchmarkResponse:
        history = tuple((turn.role, turn.content) for turn in request.history)
        self.calls.append((request.question, history))
        return BenchmarkResponse(
            answer=f"Synthetische Mock-Antwort {self.suffix}",
            sources=(BenchmarkSource(number=1, text="Synthetischer Auszug"),),
            usage=BenchmarkUsage(tokens=12, cost_microunits=3),
        )


def _aggregate(records: Sequence[Mapping[str, object]]) -> dict:
    complete = [r for r in records if r.get("status") == "complete"]
    missing = len(records) - len(complete)
    counts = defaultdict(int)
    for record in complete:
        counts[str(record.get("correctness"))] += 1
    denominator = len(complete)
    return {
        "denominator": denominator,
        "missing_or_error": missing,
        "macro": {
            label: counts[label] / denominator if denominator else None
            for label in ("richtig", "teilweise", "falsch")
        },
        "micro": {
            "micro_correctness": (
                sum(1 for record in complete if record.get("correctness") == "richtig")
                / denominator
                if denominator
                else None
            )
        },
    }


def run_mock_pipeline(
    config: BenchmarkConfig,
    *,
    judge: MockJudge | None = None,
    judge_name: str = "deterministic_mock",
    resume: bool = False,
) -> Path:
    """Run a completely offline synthetic two-provider A/B benchmark."""
    dataset = json.loads(config.dataset.read_text(encoding="utf-8"))
    manifest = json.loads(config.corpus_manifest.read_text(encoding="utf-8"))
    cases = dataset["questions"][: config.max_questions]
    access = access_for_roles("benchmark", config.roles)
    providers = (
        MockProvider(
            "mock-alpha",
            manifest["corpus_sha256"],
            tuple(sorted(access.groups)),
            "Alpha",
        ),
        MockProvider(
            "mock-beta",
            manifest["corpus_sha256"],
            tuple(sorted(access.groups)),
            "Beta",
        ),
    )
    return run_provider_pipeline(
        config,
        cases,
        providers,
        ("mock-alpha", "mock-beta"),
        judge=judge or DeterministicMockJudge(),
        judge_name=judge_name,
        resume=resume,
        mock=True,
    )


def run_provider_pipeline(
    config: BenchmarkConfig,
    cases: Sequence[Mapping[str, object]],
    providers: tuple[object, object],
    provider_names: tuple[str, str],
    *,
    judge: MockJudge,
    judge_name: str,
    judge_token_reservation_per_call: int | None = None,
    resume: bool = False,
    mock: bool = False,
) -> Path:
    """Run answer adapters, blinded judging and the common private report pipeline."""
    if isinstance(judge, AnswerEvalJudgeAdapter) and (
        not judge.live_gate
        or not judge.external_consent
        or not isinstance(judge.cost_ceiling_microunits_per_call, int)
        or judge.cost_ceiling_microunits_per_call < 1
    ):
        raise BenchmarkError("Judge authorization and budget are not complete.")
    maximum_judge_calls = len(cases) * 2 * config.repetitions
    if judge_token_reservation_per_call is not None:
        if (
            type(judge_token_reservation_per_call) is not int
            or judge_token_reservation_per_call < 1
        ):
            raise BenchmarkError("Judge token reservation must be positive.")
        provider_tokens = (
            sum(provider.spec.max_tokens for provider in providers)
            * len(cases)
            * config.repetitions
        )
        if (
            provider_tokens + maximum_judge_calls * judge_token_reservation_per_call
            > config.max_tokens
        ):
            raise BenchmarkError("Provider and judge token reservations exceed budget.")
    if isinstance(judge, AnswerEvalJudgeAdapter):
        if (
            type(judge_token_reservation_per_call) is not int
            or judge_token_reservation_per_call < 1
        ):
            raise BenchmarkError("Judge token reservation is required.")
        judge_total_cost = maximum_judge_calls * judge.cost_ceiling_microunits_per_call
        if judge_total_cost > config.max_cost_microunits:
            raise BenchmarkError(
                "Judge cost ceiling exceeds the configured total budget."
            )
    blind_requests, private_mapping = create_blind_benchmark(
        cases,
        provider_names,
        config.seed,
        repetitions=config.repetitions,
    )

    output = run_benchmark(config, providers, resume=resume, allow_terminal=True)
    checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    results = checkpoint["state"]["results"]

    id_to_case = {str(case["id"]): case for case in cases if "id" in case}
    blind_responses: list[dict] = []
    for result in results:
        case_index = int(result["question_index"])
        case = cases[case_index]
        case_id = str(case.get("id", f"index-{case_index}"))
        blind_id = next(
            (
                blind_id
                for blind_id, identity in private_mapping.items()
                if identity["case_id"] == case_id
            ),
            None,
        )
        if blind_id is None:
            continue
        system_name = provider_names[int(result["provider"])]
        arm = next(
            (
                arm
                for arm, name in private_mapping[blind_id]["systems"].items()
                if name == system_name
            ),
            None,
        )
        if arm is None:
            continue
        if result["status"] != "ok":
            blind_responses.append(
                {
                    "blind_case_id": blind_id,
                    "arm": arm,
                    "repetition": int(result["repetition"]),
                    "status": "error",
                }
            )
            continue
        blind_responses.append(
            {
                "blind_case_id": blind_id,
                "arm": arm,
                "repetition": int(result["repetition"]),
                "status": "ok",
                "answer": result["answer"],
                "sources": [
                    {
                        "number": source["number"],
                        "text": source["text"],
                    }
                    for source in result["sources"]
                ],
            }
        )

    judge_records = create_judge_records(
        blind_requests,
        blind_responses,
        [
            case if "id" in case else {**case, "id": f"index-{index}"}
            for index, case in enumerate(cases)
        ],
        private_mapping,
        repetitions=config.repetitions,
    )
    judged: list[dict] = []
    for record in judge_records:
        if record["status"] != "complete":
            judged.append(record)
            continue
        verdict = judge.judge(record)
        judged.append({**record, **verdict})

    by_category: dict[str, list[dict]] = defaultdict(list)
    by_difficulty: dict[str, list[dict]] = defaultdict(list)
    paired: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in judged:
        blind_id = record["blind_case_id"]
        case_id = private_mapping[blind_id]["case_id"]
        case = id_to_case.get(case_id)
        if case is None and case_id.startswith("index-"):
            case = cases[int(case_id.removeprefix("index-"))]
        if case:
            by_category[str(case.get("category", "unknown"))].append(record)
            by_difficulty[str(case.get("difficulty", "unknown"))].append(record)
        if record["status"] == "complete":
            score = {"richtig": 1.0, "teilweise": 0.5, "falsch": 0.0}.get(
                record.get("correctness")
            )
            if score is not None:
                paired[blind_id][record["arm"]].append(score)

    scores_a = [
        {"case_id": case_id, "score": sum(scores["A"]) / len(scores["A"])}
        for case_id, scores in paired.items()
        if len(scores.get("A", [])) == config.repetitions
        and len(scores.get("B", [])) == config.repetitions
    ]
    scores_b = [
        {"case_id": case_id, "score": sum(scores["B"]) / len(scores["B"])}
        for case_id, scores in paired.items()
        if len(scores.get("A", [])) == config.repetitions
        and len(scores.get("B", [])) == config.repetitions
    ]
    resource_usage = {
        arm: {
            "expected_answers": len(cases) * config.repetitions,
            "observed_answers": 0,
            "errors": 0,
            "unattempted_answers": len(cases) * config.repetitions,
            "tokens": 0,
            "tokens_denominator": 0,
            "observed_tokens_partial": 0,
            "observed_tokens_partial_denominator": 0,
            "physical_calls": 0,
            "physical_calls_denominator": 0,
            "reserved_tokens": 0,
            "reserved_tokens_denominator": 0,
            "reserved_cost_microunits": 0,
            "cost_denominator": 0,
            "error_cost_upper_bound_microunits": 0,
            "error_cost_upper_bound_denominator": 0,
            "error_token_upper_bound": 0,
            "error_token_upper_bound_denominator": 0,
            "error_attempt_upper_bound": 0,
            "error_attempt_upper_bound_denominator": 0,
            "latency_ms_total": 0,
            "latency_denominator": 0,
            "unavailable_operations": defaultdict(int),
            "not_applicable_operations": defaultdict(int),
            "cost_basis_counts": defaultdict(int),
        }
        for arm in ("A", "B")
    }
    for result in results:
        case_index = int(result["question_index"])
        case_id = str(cases[case_index].get("id", f"index-{case_index}"))
        blind_id = next(
            (
                candidate
                for candidate, identity in private_mapping.items()
                if identity["case_id"] == case_id
            ),
            None,
        )
        if blind_id is None:
            continue
        system_name = provider_names[int(result["provider"])]
        arm = next(
            (
                candidate
                for candidate, identity in private_mapping[blind_id]["systems"].items()
                if identity == system_name
            ),
            None,
        )
        if arm is None:
            continue
        stats = resource_usage[arm]
        stats["observed_answers"] += 1
        if result["status"] != "ok":
            stats["errors"] += 1
            bound = result.get("error_usage_bound")
            if isinstance(bound, dict) and all(
                type(bound.get(key)) is int and bound[key] >= 0
                for key in (
                    "max_tokens",
                    "max_cost_microunits",
                    "max_attempts",
                )
            ):
                stats["error_cost_upper_bound_microunits"] += bound[
                    "max_cost_microunits"
                ]
                stats["error_cost_upper_bound_denominator"] += 1
                stats["error_token_upper_bound"] += bound["max_tokens"]
                stats["error_token_upper_bound_denominator"] += 1
                stats["error_attempt_upper_bound"] += bound["max_attempts"]
                stats["error_attempt_upper_bound_denominator"] += 1
            continue
        usage = result["usage"]
        stats["physical_calls"] += usage["physical_calls"]
        stats["physical_calls_denominator"] += 1
        stats["reserved_cost_microunits"] += usage["cost_microunits"]
        stats["cost_denominator"] += 1
        stats["cost_basis_counts"][usage["cost_basis"]] += 1
        if usage["tokens"] is not None:
            stats["tokens"] += usage["tokens"]
            stats["tokens_denominator"] += 1
        partial = usage.get("observed_tokens_partial")
        if partial is not None:
            stats["observed_tokens_partial"] += partial
            stats["observed_tokens_partial_denominator"] += 1
        if usage["reserved_tokens"] is not None:
            stats["reserved_tokens"] += usage["reserved_tokens"]
            stats["reserved_tokens_denominator"] += 1
        if usage["latency_ms"] is not None:
            stats["latency_ms_total"] += usage["latency_ms"]
            stats["latency_denominator"] += 1
        for operation in usage["unavailable_operations"]:
            stats["unavailable_operations"][operation] += 1
        for operation in usage["not_applicable_operations"]:
            stats["not_applicable_operations"][operation] += 1
    for stats in resource_usage.values():
        stats["unattempted_answers"] -= stats["observed_answers"]
        stats["tokens"] = (
            stats["tokens"]
            if stats["tokens_denominator"] == stats["expected_answers"]
            else None
        )
        stats["reserved_tokens"] = (
            stats["reserved_tokens"]
            if stats["reserved_tokens_denominator"] == stats["expected_answers"]
            else None
        )
        if not stats["observed_tokens_partial_denominator"]:
            stats["observed_tokens_partial"] = None
        stats["mean_latency_ms"] = (
            stats["latency_ms_total"] / stats["latency_denominator"]
            if stats["latency_denominator"]
            else None
        )
        stats["unavailable_operations"] = dict(stats["unavailable_operations"])
        stats["not_applicable_operations"] = dict(stats["not_applicable_operations"])
        stats["cost_basis_counts"] = dict(stats["cost_basis_counts"])
        stats["total_cost_upper_bound_microunits"] = (
            stats["reserved_cost_microunits"]
            + stats["error_cost_upper_bound_microunits"]
        )
        del stats["latency_ms_total"]
    report = {
        "kind": "offline_mock_benchmark" if mock else "private_benchmark",
        "phase": config.phase,
        "seed": config.seed,
        "provider_count": 2,
        "judge": judge_name,
        "judge_budget": {
            "expected_calls": len(cases) * 2 * config.repetitions,
            "completed_calls": sum(
                record["status"] == "complete" for record in judge_records
            ),
            "token_reservation_per_call": judge_token_reservation_per_call,
            "total_token_reservation": (
                maximum_judge_calls * judge_token_reservation_per_call
                if judge_token_reservation_per_call is not None
                else None
            ),
            "token_reservation_is_hard_limit": False,
            "measured_tokens": None,
            "measured_tokens_denominator": 0,
            "unavailable_usage_calls": sum(
                record["status"] == "complete" for record in judge_records
            ),
            "cost_ceiling_microunits_per_call": getattr(
                judge, "cost_ceiling_microunits_per_call", None
            ),
            "total_cost_ceiling_microunits": (
                len(cases)
                * 2
                * config.repetitions
                * judge.cost_ceiling_microunits_per_call
                if isinstance(judge, AnswerEvalJudgeAdapter)
                else None
            ),
            "cost_is_estimated": isinstance(judge, AnswerEvalJudgeAdapter),
        },
        "human_review": "required",
        "overall": _aggregate(judged),
        "paired_correctness_a_minus_b": paired_bootstrap(
            scores_a,
            scores_b,
            "score",
            seed=config.seed,
            resamples=1000,
        ),
        "by_category": {
            name: _aggregate(records) for name, records in sorted(by_category.items())
        },
        "by_difficulty": {
            name: _aggregate(records) for name, records in sorted(by_difficulty.items())
        },
        "resource_usage_by_blind_arm": resource_usage,
        "gold_leaked_to_answer_providers": False,
        "caveat": (
            "Offline synthetic demonstration only; no external calls were made."
            if mock
            else "Private benchmark; verify provider-specific limits and external approvals."
        ),
        "missing_and_error_denominator": len(judged),
    }
    os.chmod(output, 0o700)
    mapping_path = output / "private-mapping.json"
    mapping_path.write_text(
        json.dumps(private_mapping, ensure_ascii=False), encoding="utf-8"
    )
    os.chmod(mapping_path, 0o600)
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.chmod(report_path, 0o600)
    return output
