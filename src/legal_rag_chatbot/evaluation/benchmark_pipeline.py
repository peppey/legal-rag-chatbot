"""Offline-only mock benchmark pipeline and human-reviewable report."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Protocol, Sequence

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
    if config.repetitions != 1:
        raise BenchmarkError(
            "The offline mock pipeline currently supports exactly one repetition."
        )
    dataset = json.loads(config.dataset.read_text(encoding="utf-8"))
    cases = dataset["questions"][: config.max_questions]
    manifest = json.loads(config.corpus_manifest.read_text(encoding="utf-8"))
    blind_requests, private_mapping = create_blind_benchmark(
        cases,
        ("mock-alpha", "mock-beta"),
        config.seed,
    )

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
    output = run_benchmark(config, providers, resume=resume)
    checkpoint = json.loads((output / "checkpoint.json").read_text(encoding="utf-8"))
    results = checkpoint["state"]["results"]

    id_to_case = {str(case["id"]): case for case in cases if "id" in case}
    blind_responses: list[dict] = []
    seen_blind_arms: set[tuple[str, str]] = set()
    for result in results:
        if result["status"] != "ok":
            continue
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
        system_name = ("mock-alpha", "mock-beta")[int(result["provider"])]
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
        key = (blind_id, arm)
        if key in seen_blind_arms:
            continue
        seen_blind_arms.add(key)
        blind_responses.append(
            {
                "blind_case_id": blind_id,
                "arm": arm,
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
    )
    selected_judge = judge or DeterministicMockJudge()
    judged: list[dict] = []
    for record in judge_records:
        if record["status"] != "complete":
            judged.append(record)
            continue
        verdict = selected_judge.judge(record)
        judged.append({**record, **verdict})

    by_category: dict[str, list[dict]] = defaultdict(list)
    by_difficulty: dict[str, list[dict]] = defaultdict(list)
    for record in judged:
        if record["status"] == "complete":
            blind_id = record["blind_case_id"]
            case_id = private_mapping[blind_id]["case_id"]
            case = id_to_case.get(case_id)
            if case is None:
                case = (
                    cases[int(case_id.removeprefix("index-"))]
                    if case_id.startswith("index-")
                    else None
                )
            if case:
                by_category[str(case.get("category", "unknown"))].append(record)
                by_difficulty[str(case.get("difficulty", "unknown"))].append(record)

    report = {
        "kind": "offline_mock_benchmark",
        "phase": config.phase,
        "seed": config.seed,
        "provider_count": 2,
        "judge": judge_name,
        "human_review": "required",
        "overall": _aggregate(judged),
        "by_category": {
            name: _aggregate(records) for name, records in sorted(by_category.items())
        },
        "by_difficulty": {
            name: _aggregate(records) for name, records in sorted(by_difficulty.items())
        },
        "gold_leaked_to_answer_providers": False,
        "caveat": (
            "Offline synthetic demonstration only. No Langdock or local live "
            "provider was invoked."
        ),
        "missing_and_error_denominator": len(judged),
    }
    os.chmod(output, 0o700)
    mapping_path = output / "private-mapping.json"
    mapping_path.write_text(
        json.dumps(private_mapping, ensure_ascii=False),
        encoding="utf-8",
    )
    os.chmod(mapping_path, 0o600)
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.chmod(report_path, 0o600)
    return output
