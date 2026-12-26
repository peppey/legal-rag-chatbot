"""Offline helpers for paired, blinded A/B benchmark evaluations.

These helpers deliberately do not call providers or log their inputs. Keep the
returned private mapping separate from answer-provider and judge-ready records.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

_CITATION_RE = re.compile(r"\[(\d+)\]")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_NUMERIC_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](\d{2,4})(?!\d)")
_TEXT_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\.?\s+"
    r"(Januar|Februar|März|Maerz|April|Mai|Juni|Juli|August|"
    r"September|Oktober|November|Dezember)\s+(\d{4})(?!\d)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![\w/.-])([+-]?\d[\d.,]*)(\s*%)?(?![\w/.-])")
_GERMAN_MONTHS = {
    "januar": 1,
    "februar": 2,
    "märz": 3,
    "maerz": 3,
    "april": 4,
    "mai": 5,
    "juni": 6,
    "juli": 7,
    "august": 8,
    "september": 9,
    "oktober": 10,
    "november": 11,
    "dezember": 12,
}


def create_blind_benchmark(
    cases: Sequence[Mapping[str, Any]],
    systems: Sequence[str],
    seed: int,
    repetitions: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Create question-only A/B answer requests and a separate private mapping.

    Each input case needs ``id`` and ``question``; optional ``history`` is passed
    through. Exactly two distinct system names are randomly assigned to A/B for
    every case. The seeded randomization controls both aliases and request order.
    """
    if len(systems) != 2 or systems[0] == systems[1]:
        raise ValueError("Exactly two distinct systems are required.")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer.")

    rng = random.Random(seed)
    requests: list[dict[str, Any]] = []
    private_mapping: dict[str, dict[str, Any]] = {}
    seen_case_ids: set[str] = set()
    seen_blind_ids: set[str] = set()

    for case in cases:
        case_id = str(case["id"])
        if case_id in seen_case_ids:
            raise ValueError("Duplicate benchmark case.")
        seen_case_ids.add(case_id)

        blind_id = f"blind-{rng.getrandbits(64):016x}"
        while blind_id in seen_blind_ids:
            blind_id = f"blind-{rng.getrandbits(64):016x}"
        seen_blind_ids.add(blind_id)

        assigned = list(systems)
        rng.shuffle(assigned)
        private_mapping[blind_id] = {
            "case_id": case_id,
            "systems": {"A": assigned[0], "B": assigned[1]},
        }
        for repetition in range(repetitions):
            for arm in ("A", "B"):
                request: dict[str, Any] = {
                    "blind_case_id": blind_id,
                    "arm": arm,
                    "repetition": repetition,
                    "question": case["question"],
                }
                if "history" in case:
                    request["history"] = case["history"]
                requests.append(request)

    rng.shuffle(requests)
    return requests, private_mapping


def create_judge_records(
    requests: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    private_mapping: Mapping[str, Mapping[str, Any]],
    repetitions: int | None = None,
) -> list[dict[str, Any]]:
    """Join blinded answers to gold references for judging, without identities.

    Responses use ``blind_case_id``, ``arm``, ``answer`` and optional ``sources``.
    Missing arms are represented by status-only records, not silently omitted.
    The original case/system identifiers remain only in ``private_mapping``.
    """
    cases_by_id = {str(case["id"]): case for case in cases}
    if repetitions is not None and (type(repetitions) is not int or repetitions < 1):
        raise ValueError("repetitions must be a positive integer.")
    request_index: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for item in requests:
        key = (
            str(item["blind_case_id"]),
            str(item["arm"]),
            int(item.get("repetition", 0)),
        )
        if key in request_index:
            raise ValueError("Duplicate request for blinded arm.")
        request_index[key] = item
    response_index: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for response in responses:
        key = (
            str(response["blind_case_id"]),
            str(response["arm"]),
            int(response.get("repetition", 0)),
        )
        if key in response_index:
            raise ValueError("Duplicate response for blinded arm.")
        response_index[key] = response

    records: list[dict[str, Any]] = []
    for blind_id, identity in private_mapping.items():
        case_id = str(identity["case_id"])
        if case_id not in cases_by_id:
            raise ValueError("Private mapping references an unknown case.")
        case = cases_by_id[case_id]
        case_repetitions = sorted(
            {key[2] for key in request_index if key[0] == blind_id}
            | {key[2] for key in response_index if key[0] == blind_id}
        )
        if repetitions is not None:
            case_repetitions = list(range(repetitions))
        elif not case_repetitions:
            case_repetitions = [0]
        for repetition in case_repetitions:
            for arm in ("A", "B"):
                key = (blind_id, arm, repetition)
                has_request = key in request_index
                has_response = key in response_index
                if not (has_request and has_response):
                    if not has_request and not has_response:
                        status = "missing_request_and_response"
                    elif not has_request:
                        status = "missing_request"
                    else:
                        status = "missing_response"
                    records.append(
                        {
                            "blind_case_id": blind_id,
                            "arm": arm,
                            "repetition": repetition,
                            "status": status,
                        }
                    )
                    continue
                response = response_index[key]
                if response.get("status") not in {"ok", "success"}:
                    records.append(
                        {
                            "blind_case_id": blind_id,
                            "arm": arm,
                            "repetition": repetition,
                            "status": (
                                "response_error"
                                if response.get("status") == "error"
                                else "response_status_missing_or_invalid"
                            ),
                        }
                    )
                    continue
                if response.get("answer") is None:
                    records.append(
                        {
                            "blind_case_id": blind_id,
                            "arm": arm,
                            "repetition": repetition,
                            "status": "missing_answer",
                        }
                    )
                    continue
                record: dict[str, Any] = {
                    "blind_case_id": blind_id,
                    "arm": arm,
                    "repetition": repetition,
                    "status": "complete",
                    "question": request_index[key]["question"],
                    "reference_answer": case["reference_answer"],
                    "answer": str(response["answer"]),
                    "sources": normalize_sources(response.get("sources", [])),
                    "unanswerable": bool(
                        case.get(
                            "unanswerable",
                            case.get("category") == "nicht_im_korpus",
                        )
                    ),
                }
                if "history" in request_index[key]:
                    record["history"] = request_index[key]["history"]
                if "category" in case:
                    record["category"] = case["category"]
                records.append(record)
    return records


def normalize_sources(
    sources: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Keep citation labels only when explicitly supplied; never number sources.

    Document IDs, names and URIs are omitted so normalized judge evidence carries
    only an explicit citation label and the exact excerpt text.
    """
    normalized: list[dict[str, Any]] = []
    for source in sources or ():
        text = str(source.get("text") or "").strip()
        if not text:
            continue
        citation: str | None = None
        explicit = source.get("citation", source.get("number"))
        if explicit is not None and str(explicit).strip():
            label = str(explicit).strip()
            citation = label if _CITATION_RE.fullmatch(label) else f"[{label}]"
        normalized.append({"citation": citation, "text": text})
    return normalized


def _deduplicate_documents(ranked_documents: Sequence[str] | None) -> list[str]:
    return list(dict.fromkeys(str(doc) for doc in ranked_documents or () if doc))


def retrieval_metrics(
    ranked_documents: Sequence[str] | None,
    relevance: Mapping[str, int],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Compute deduplicated document-level recall, MRR and graded nDCG.

    ``ranked_documents=None`` means retrieval was unavailable and yields null
    scores. An empty list means retrieval ran and found nothing. Metric-specific
    denominators are reported; recall's denominator is the number of relevant
    documents, while MRR/nDCG use one query when scorable.
    """
    if any(k <= 0 for k in ks):
        raise ValueError("All cutoffs must be positive integers.")
    relevant = {str(doc): int(score) for doc, score in relevance.items() if score > 0}
    available = ranked_documents is not None
    ranked = _deduplicate_documents(ranked_documents)
    relevant_count = len(relevant)
    scoreable = available and relevant_count > 0
    first_rank = next(
        (rank for rank, doc in enumerate(ranked, start=1) if doc in relevant), None
    )

    result: dict[str, Any] = {
        "retrieval_available": available,
        "relevant_document_count": relevant_count,
        "mrr": 1 / first_rank
        if scoreable and first_rank is not None
        else (0.0 if scoreable else None),
        "mrr_denominator": int(scoreable),
    }
    for k in ks:
        found = set(ranked[:k]) & relevant.keys()
        recall = len(found) / relevant_count if scoreable else None
        actual_dcg = sum(
            (2 ** relevant[doc] - 1) / math.log2(rank + 1)
            for rank, doc in enumerate(ranked[:k], start=1)
            if doc in relevant
        )
        ideal_dcg = sum(
            (2**gain - 1) / math.log2(rank + 1)
            for rank, gain in enumerate(
                sorted(relevant.values(), reverse=True)[:k], start=1
            )
        )
        result[f"recall@{k}"] = recall
        result[f"recall@{k}_denominator"] = relevant_count if scoreable else 0
        result[f"ndcg@{k}"] = (
            actual_dcg / ideal_dcg
            if scoreable and ideal_dcg
            else (0.0 if scoreable else None)
        )
        result[f"ndcg@{k}_denominator"] = int(scoreable)
    return result


def paired_bootstrap(
    results_a: Sequence[Mapping[str, Any]],
    results_b: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    seed: int = 0,
    resamples: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap paired per-case ``A - B`` differences, excluding missing ranks.

    Only IDs present in both inputs and with non-null scores on both sides are
    resampled. Ranking metrics additionally require ``retrieval_available`` true
    on both sides. Answer metrics ignore retrieval availability entirely. The
    input records must already contain one per-case metric; aggregate rankings
    are never bootstrapped.
    """
    if resamples < 1:
        raise ValueError("resamples must be positive.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")

    def index(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
        indexed: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            case_id = str(row["case_id"])
            if case_id in indexed:
                raise ValueError("Duplicate case in bootstrap input.")
            indexed[case_id] = row
        return indexed

    a_by_id = index(results_a)
    b_by_id = index(results_b)
    ranking_metric = metric == "mrr" or metric.startswith(("recall@", "ndcg@"))

    def finite_score(row: Mapping[str, Any]) -> float | None:
        value = row.get(metric)
        if value is None:
            return None
        try:
            score = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return score if math.isfinite(score) else None

    differences: list[float] = []
    for case_id in sorted(a_by_id.keys() & b_by_id.keys()):
        if ranking_metric and not (
            a_by_id[case_id].get("retrieval_available") is True
            and b_by_id[case_id].get("retrieval_available") is True
        ):
            continue
        score_a = finite_score(a_by_id[case_id])
        score_b = finite_score(b_by_id[case_id])
        if score_a is None or score_b is None:
            continue
        difference = score_a - score_b
        if math.isfinite(difference):
            differences.append(difference)
    if not differences:
        return {
            "metric": metric,
            "n": 0,
            "mean_difference": None,
            "confidence_interval": None,
            "confidence": confidence,
        }

    rng = random.Random(seed)
    n = len(differences)
    estimates = sorted(
        sum(rng.choice(differences) for _ in range(n)) / n for _ in range(resamples)
    )
    tail = (1 - confidence) / 2

    def quantile(probability: float) -> float:
        position = (len(estimates) - 1) * probability
        lower = math.floor(position)
        upper = math.ceil(position)
        fraction = position - lower
        return estimates[lower] * (1 - fraction) + estimates[upper] * fraction

    return {
        "metric": metric,
        "n": n,
        "mean_difference": sum(differences) / n,
        "confidence_interval": [quantile(tail), quantile(1 - tail)],
        "confidence": confidence,
    }


def _canonical_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _extract_dates(text: str) -> tuple[set[str], str]:
    """Return normalized dates and text with date spans removed."""
    dates: set[str] = set()
    spans: list[tuple[int, int]] = []
    for pattern, order in ((_ISO_DATE_RE, "ymd"), (_NUMERIC_DATE_RE, "dmy")):
        for match in pattern.finditer(text):
            parts = [int(part) for part in match.groups()]
            if order == "ymd":
                year, month, day = parts
            else:
                day, month, year = parts
                if year < 100:
                    year += 2000 if year < 50 else 1900
            normalized = _canonical_date(year, month, day)
            if normalized:
                dates.add(normalized)
                spans.append(match.span())
    for match in _TEXT_DATE_RE.finditer(text):
        day, month_name, year = match.groups()
        normalized = _canonical_date(
            int(year), _GERMAN_MONTHS[month_name.lower()], int(day)
        )
        if normalized:
            dates.add(normalized)
            spans.append(match.span())
    cleaned = text
    for start, end in sorted(spans, reverse=True):
        cleaned = cleaned[:start] + " " * (end - start) + cleaned[end:]
    return dates, cleaned


def _canonical_number(raw: str, is_percent: bool) -> tuple[Decimal, bool] | None:
    number = raw.replace(" ", "")
    if "," in number:
        number = number.replace(".", "").replace(",", ".")
    elif number.count(".") > 1:
        number = number.replace(".", "")
    try:
        return Decimal(number).normalize(), is_percent
    except InvalidOperation:
        return None


def _extract_numbers(text: str) -> set[tuple[Decimal, bool]]:
    without_citations = _CITATION_RE.sub(" ", text)
    _, without_dates = _extract_dates(without_citations)
    found: set[tuple[Decimal, bool]] = set()
    for match in _NUMBER_RE.finditer(without_dates):
        canonical = _canonical_number(match.group(1), bool(match.group(2)))
        if canonical is not None:
            found.add(canonical)
    return found


def numeric_date_checks(answer: str, reference_answer: str) -> dict[str, Any]:
    """Deterministically flag answer numbers/dates absent from the reference.

    This checks literal normalized values only; it does not infer equivalence
    (for example, words such as ``zwölf`` and digits such as ``12``).
    """
    answer_dates, _ = _extract_dates(answer)
    reference_dates, _ = _extract_dates(reference_answer)
    answer_numbers = _extract_numbers(answer)
    reference_numbers = _extract_numbers(reference_answer)
    unsupported_dates = sorted(answer_dates - reference_dates)
    unsupported_numbers = sorted(
        (str(value) + ("%" if percent else ""))
        for value, percent in answer_numbers - reference_numbers
    )
    return {
        "consistent": not unsupported_dates and not unsupported_numbers,
        "unsupported_dates": unsupported_dates,
        "unsupported_numbers": unsupported_numbers,
    }
