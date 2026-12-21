import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from legal_rag_chatbot.evaluation import answer_eval, metrics
from legal_rag_chatbot.evaluation.retrieval_eval import map_chunk_to_document
from legal_rag_chatbot.llm.chat import Answer, Source

RELEVANCE = {"A": 3, "B": 2, "C": 1}


def test_perfect_ranking() -> None:
    ranked = ["A", "B", "C", "X"]
    assert metrics.recall_at_k(ranked, RELEVANCE, 3) == 1.0
    assert metrics.ndcg_at_k(ranked, RELEVANCE, 3) == 1.0
    assert metrics.reciprocal_rank(ranked, RELEVANCE) == 1.0


def test_partial_ranking() -> None:
    ranked = ["X", "B", "Y", "A"]
    assert metrics.reciprocal_rank(ranked, RELEVANCE) == 0.5
    assert metrics.recall_at_k(ranked, RELEVANCE, 2) == 1 / 3
    assert metrics.precision_at_k(ranked, RELEVANCE, 4) == 0.5
    assert metrics.core_recall_at_k(ranked, RELEVANCE, 2) == 0.0
    assert metrics.hit_at_k(ranked, RELEVANCE, 1) == 0.0
    assert 0 < metrics.ndcg_at_k(ranked, RELEVANCE, 4) < 1


def test_no_relevant_retrieved() -> None:
    assert metrics.reciprocal_rank(["X"], RELEVANCE) == 0.0
    assert metrics.ndcg_at_k(["X"], RELEVANCE, 5) == 0.0
    assert math.isnan(metrics.core_recall_at_k(["A"], {"B": 2}, 5))


def test_dedupe_keeps_first_rank() -> None:
    assert metrics.dedupe(["A", "B", "A", "C"]) == ["A", "B", "C"]


def test_map_chunk_by_header_and_content() -> None:
    corpus = {"CASE-1-01": "erster text zum fall", "CASE-1-02": "zweiter langer text"}
    assert (
        map_chunk_to_document("document_id CASE-1-02\ncase_id CASE-1", corpus)
        == "CASE-1-02"
    )
    assert map_chunk_to_document("zweiter  langer\ntext", corpus) == "CASE-1-02"
    assert map_chunk_to_document("unbekannt", corpus) is None


def test_judge_receives_source_excerpts_and_returns_added_dimensions() -> None:
    judgement = answer_eval.Judgement(
        reasoning="Die Aussage wird von Quelle 1 gestützt.",
        correctness="richtig",
        completeness="vollständig",
        groundedness="belegt",
        citation_accuracy="korrekt",
        hallucination=False,
        abstained=False,
    )
    prompts: list[str] = []
    client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: (
                prompts.append(kwargs["contents"])
                or SimpleNamespace(parsed=judgement)
            )
        )
    )

    result = answer_eval.judge(
        client,
        {
            "question": "Wann wurde der Vertrag unterzeichnet?",
            "reference_answer": "Am 3. Mai.",
            "category": "faktenabfrage",
        },
        Answer(
            text="Am 3. Mai [1].",
            sources=[
                Source(
                    number=1,
                    document_id="SYN-001",
                    source_uri=None,
                    text="Unterzeichnung am 3. Mai.",
                )
            ],
        ),
    )

    assert result is judgement
    assert "[1] SYN-001\nUnterzeichnung am 3. Mai." in prompts[0]
    assert "citation_accuracy" in prompts[0]


def test_calibration_summary_reports_field_and_case_agreement() -> None:
    summary = answer_eval.calibration_summary(
        [
            {"matches": {"correctness": True, "groundedness": True}},
            {"matches": {"correctness": True, "groundedness": False}},
        ]
    )

    assert summary == {
        "n": 2,
        "agreement": {"correctness": 1.0, "groundedness": 0.5},
        "fully_matched_cases": 0.5,
    }


def test_aggregate_includes_grounding_and_citation_distributions() -> None:
    summary = answer_eval.aggregate(
        [
            {
                "correctness": "richtig",
                "hallucination": False,
                "abstained": False,
                "completeness": "vollständig",
                "groundedness": "belegt",
                "citation_accuracy": "korrekt",
            }
        ]
    )

    assert summary["completeness"]["vollständig"] == 1.0
    assert summary["groundedness"]["belegt"] == 1.0
    assert summary["citation_accuracy"]["korrekt"] == 1.0


def test_human_labeled_calibration_cases_match_their_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calibration_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "evaluation"
        / "judge_calibration.json"
    )
    cases = json.loads(calibration_path.read_text(encoding="utf-8"))["cases"]
    monkeypatch.setattr(
        answer_eval,
        "judge",
        lambda client, question, answer: answer_eval.Judgement(
            reasoning="Testurteil", **question["expected"]
        ),
    )

    results = [
        answer_eval.evaluate_calibration_case(object(), case) for case in cases
    ]

    assert len(results) == 4
    assert all(all(result["matches"].values()) for result in results)
