from legal_rag_chatbot.evaluation.benchmark_metrics import (
    create_blind_benchmark,
    create_judge_records,
    normalize_sources,
    numeric_date_checks,
    paired_bootstrap,
    retrieval_metrics,
)


def test_blind_requests_are_reproducible_and_exclude_gold_and_identity() -> None:
    cases = [
        {
            "id": "case-17",
            "question": "Wann wurde der Vertrag geschlossen?",
            "reference_answer": "Am 3. Mai 2020.",
            "sources": [{"text": "vertraulicher Auszug"}],
        }
    ]

    first, private = create_blind_benchmark(
        cases, ["provider-alpha", "provider-beta"], 41
    )
    repeated, repeated_private = create_blind_benchmark(
        cases, ["provider-alpha", "provider-beta"], 41
    )

    assert first == repeated
    assert private == repeated_private
    assert {record["arm"] for record in first} == {"A", "B"}
    assert all("case-17" not in str(record) for record in first)
    assert all("provider-" not in str(record) for record in first)
    assert all(
        "reference_answer" not in record and "sources" not in record for record in first
    )
    assert private[next(iter(private))]["case_id"] == "case-17"


def test_judge_records_are_blinded_and_sources_do_not_gain_citations() -> None:
    cases = [
        {
            "id": "internal-case",
            "question": "Was steht im Vertrag?",
            "history": [{"role": "user", "content": "Bitte prüfe den Kontext."}],
            "category": "nicht_im_korpus",
            "reference_answer": "Laufzeit: 12 Monate.",
        }
    ]
    requests, private = create_blind_benchmark(cases, ["system-one", "system-two"], 7)
    responses = [
        {
            "blind_case_id": request["blind_case_id"],
            "arm": request["arm"],
            "status": "ok" if request["arm"] == "A" else "success",
            "answer": "Laufzeit: 12 Monate [1].",
            "sources": [
                {
                    "number": 1,
                    "document_id": "private-doc",
                    "text": "Laufzeit: 12 Monate.",
                },
                {"text": "Auszug ohne Zitat"},
            ],
        }
        for request in requests
    ]

    judged = create_judge_records(requests, responses, cases, private)

    assert len(judged) == 2
    assert all(
        not {
            "case_id",
            "system",
            "document_id",
            "document_name",
        }
        & record.keys()
        for record in judged
    )
    assert judged[0]["history"] == cases[0]["history"]
    assert judged[0]["category"] == "nicht_im_korpus"
    assert judged[0]["unanswerable"] is True
    assert all(record["status"] == "complete" for record in judged)
    assert judged[0]["sources"] == [
        {"citation": "[1]", "text": "Laufzeit: 12 Monate."},
        {"citation": None, "text": "Auszug ohne Zitat"},
    ]


def test_missing_judge_arms_have_explicit_status_only_records() -> None:
    cases = [{"id": "case-1", "question": "Frage?", "reference_answer": "Antwort."}]
    requests, private = create_blind_benchmark(cases, ["sys-a", "sys-b"], 2)
    blind_id = requests[0]["blind_case_id"]
    response_a = {
        "blind_case_id": blind_id,
        "arm": "A",
        "status": "success",
        "answer": "Antwort.",
        "sources": [{"text": "Auszug"}],
    }

    records = create_judge_records(
        [request for request in requests if request["arm"] != "A"],
        [response_a],
        cases,
        private,
    )

    assert len(records) == 2
    by_arm = {record["arm"]: record for record in records}
    assert by_arm["A"] == {
        "blind_case_id": blind_id,
        "arm": "A",
        "repetition": 0,
        "status": "missing_request",
    }
    assert by_arm["B"] == {
        "blind_case_id": blind_id,
        "arm": "B",
        "repetition": 0,
        "status": "missing_response",
    }


def test_missing_repetitions_have_explicit_status_only_records() -> None:
    cases = [{"id": "case-1", "question": "Frage?", "reference_answer": "Antwort."}]
    requests, private = create_blind_benchmark(
        cases, ["sys-a", "sys-b"], 2, repetitions=2
    )

    records = create_judge_records(requests, [], cases, private, repetitions=2)

    assert len(records) == 4
    assert {record["status"] for record in records} == {"missing_response"}
    assert {record["repetition"] for record in records} == {0, 1}


def test_judge_records_reject_error_missing_or_unmarked_answers() -> None:
    cases = [{"id": "case-1", "question": "Frage?", "reference_answer": "Antwort."}]
    requests, private = create_blind_benchmark(cases, ["sys-a", "sys-b"], 2)
    blind_id = requests[0]["blind_case_id"]
    responses = [
        {
            "blind_case_id": blind_id,
            "arm": "A",
            "status": "error",
        },
        {
            "blind_case_id": blind_id,
            "arm": "B",
            "status": "success",
            "answer": None,
        },
    ]

    records = create_judge_records(requests, responses, cases, private)

    by_arm = {record["arm"]: record for record in records}
    assert by_arm["A"]["status"] == "response_error"
    assert "answer" not in by_arm["A"]
    assert by_arm["B"]["status"] == "missing_answer"

    unmarked = [
        {
            "blind_case_id": blind_id,
            "arm": "A",
            "answer": "Antwort.",
        },
        {
            "blind_case_id": blind_id,
            "arm": "B",
            "status": "success",
            "answer": "Antwort.",
        },
    ]
    unmarked_records = create_judge_records(requests, unmarked, cases, private)
    assert {record["arm"]: record["status"] for record in unmarked_records}[
        "A"
    ] == "response_status_missing_or_invalid"


def test_source_normalization_preserves_explicit_labels_only() -> None:
    assert normalize_sources(
        [
            {"citation": "[4]", "text": "  Abschnitt  "},
            {"text": "Ohne Label"},
            {"number": 7, "text": ""},
        ]
    ) == [
        {"citation": "[4]", "text": "Abschnitt"},
        {"citation": None, "text": "Ohne Label"},
    ]


def test_retrieval_metrics_deduplicate_documents_and_report_denominators() -> None:
    result = retrieval_metrics(
        ["irrelevant", "relevant", "relevant"],
        {"relevant": 2, "not-found": 1},
        ks=(1, 2),
    )

    assert result["retrieval_available"] is True
    assert result["relevant_document_count"] == 2
    assert result["recall@1"] == 0.0
    assert result["recall@2"] == 0.5
    assert result["recall@2_denominator"] == 2
    assert result["mrr"] == 0.5
    assert result["ndcg@2"] > 0
    assert result["ndcg@2_denominator"] == 1


def test_missing_retrieval_and_empty_gold_have_null_scores() -> None:
    unavailable = retrieval_metrics(None, {"doc": 1}, ks=(1,))
    no_gold = retrieval_metrics(["doc"], {}, ks=(1,))

    assert unavailable["retrieval_available"] is False
    assert unavailable["recall@1"] is None
    assert unavailable["recall@1_denominator"] == 0
    assert no_gold["retrieval_available"] is True
    assert no_gold["mrr"] is None
    assert no_gold["ndcg@1"] is None


def test_paired_bootstrap_uses_only_matching_available_per_case_scores() -> None:
    a = [
        {"case_id": "one", "retrieval_available": True, "recall@5": 1.0},
        {"case_id": "two", "retrieval_available": True, "recall@5": 0.5},
        {"case_id": "three", "retrieval_available": False, "recall@5": None},
        {"case_id": "four", "recall@5": 1.0},
    ]
    b = [
        {"case_id": "one", "retrieval_available": True, "recall@5": 0.5},
        {"case_id": "two", "retrieval_available": True, "recall@5": 0.5},
        {"case_id": "three", "retrieval_available": True, "recall@5": 1.0},
        {"case_id": "four", "retrieval_available": True, "recall@5": 0.0},
    ]

    result = paired_bootstrap(a, b, "recall@5", seed=12, resamples=100)
    repeated = paired_bootstrap(a, b, "recall@5", seed=12, resamples=100)

    assert result == repeated
    assert result["n"] == 2
    assert result["mean_difference"] == 0.25


def test_paired_bootstrap_supports_answer_metrics_without_retrieval_status() -> None:
    result = paired_bootstrap(
        [
            {"case_id": "one", "retrieval_available": False, "correctness": 1.0},
            {"case_id": "two", "correctness": float("nan")},
            {"case_id": "three", "correctness": float("inf")},
        ],
        [
            {"case_id": "one", "retrieval_available": False, "correctness": 0.0},
            {"case_id": "two", "correctness": 0.0},
            {"case_id": "three", "correctness": 0.0},
        ],
        "correctness",
        resamples=20,
    )

    assert result["n"] == 1
    assert result["mean_difference"] == 1.0


def test_numeric_date_checks_are_normalized_and_deterministic() -> None:
    consistent = numeric_date_checks(
        "Der Betrag beträgt 1.250,00 Euro am 3. Mai 2020 [1].",
        "Am 03.05.2020 waren es 1250 Euro.",
    )
    inconsistent = numeric_date_checks(
        "Der Betrag beträgt 1.250 Euro am 4. Mai 2020.",
        "Am 3. Mai 2020 waren es 1250 Euro.",
    )

    assert consistent == {
        "consistent": True,
        "unsupported_dates": [],
        "unsupported_numbers": [],
    }
    assert inconsistent["consistent"] is False
    assert inconsistent["unsupported_dates"] == ["2020-05-04"]
