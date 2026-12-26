"""Private, provider-neutral benchmark orchestration.

Adapters must enforce the declared per-call limits, corpus and access policy themselves.
This module cannot verify a remote corpus, provider billing, or adapter behavior.
Answers and excerpts are private; questions and exception messages are not persisted.
"""

import argparse
import copy
import fcntl
import hashlib
import json
import os
import random
import secrets
import stat
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

from legal_rag_chatbot import prompts
from legal_rag_chatbot.access import access_for_roles, load_policy

if TYPE_CHECKING:
    from legal_rag_chatbot.evaluation.benchmark_adapters import (
        BenchmarkRequest,
        BenchmarkResponse,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class BenchmarkError(Exception):
    """A deliberately non-sensitive benchmark failure."""


@dataclass(frozen=True)
class ProviderSpec:
    """Trusted adapter's immutable identity, binding and enforced per-call ceilings."""

    identity: str
    corpus_sha256: str
    prompt_hash: str
    groups: tuple[str, ...]
    max_tokens: int
    max_cost_microunits: int
    max_attempts: int = 1


class Provider(Protocol):
    spec: ProviderSpec

    def run(self, request: "BenchmarkRequest") -> "BenchmarkResponse":
        """Enforce declared limits and return measured usage and normalized results."""
        ...


@dataclass(frozen=True)
class BenchmarkConfig:
    dataset: Path
    corpus_manifest: Path
    output: Path
    roles: tuple[str, ...]
    phase: str
    frozen_consent: bool
    seed: int
    repetitions: int
    max_questions: int
    max_calls: int
    max_tokens: int
    max_cost_microunits: int
    top_k: int = 20
    context_k: int = 5


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _positive(value: object) -> bool:
    return type(value) is int and value > 0


def _nonnegative(value: object) -> bool:
    return type(value) is int and value >= 0


def _outside_repo(path: Path) -> Path:
    lexical = Path(os.path.abspath(path))
    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    if any(p == root or root in p.parents for p in (lexical, resolved)):
        raise BenchmarkError("Output must be outside the repository")
    return resolved


def _inputs(config: BenchmarkConfig) -> tuple[list[dict], dict]:
    if config.phase not in ("dev", "frozen"):
        raise BenchmarkError("Invalid phase")
    if type(config.frozen_consent) is not bool or (
        config.phase == "frozen" and not config.frozen_consent
    ):
        raise BenchmarkError("Frozen phase requires explicit consent")
    if (
        type(config.seed) is not int
        or not all(
            _positive(x)
            for x in (
                config.repetitions,
                config.max_questions,
                config.max_calls,
                config.max_tokens,
                config.max_cost_microunits,
                config.top_k,
                config.context_k,
            )
        )
        or config.context_k > config.top_k
    ):
        raise BenchmarkError("Invalid limits")
    if not config.roles or any(r not in load_policy() for r in config.roles):
        raise BenchmarkError("Invalid roles")
    access = access_for_roles("benchmark", config.roles)
    _outside_repo(config.output)
    try:
        dataset_bytes = config.dataset.read_bytes()
        manifest_bytes = config.corpus_manifest.read_bytes()
        data = json.loads(dataset_bytes)
        manifest = json.loads(manifest_bytes)
        questions = data["questions"]
        corpus_hash = manifest["corpus_sha256"]
        groups = manifest["groups"]
        if (
            manifest["confirmed"] is not True
            or not isinstance(corpus_hash, str)
            or len(corpus_hash) != 64
            or any(c not in "0123456789abcdef" for c in corpus_hash)
            or not isinstance(groups, list)
            or not all(isinstance(g, str) for g in groups)
            or len(set(groups)) != len(groups)
            or set(groups) != set(access.groups)
            or not isinstance(questions, list)
            or not questions
        ):
            raise ValueError
        payloads = []
        for item in questions[: config.max_questions]:
            question = item["question"]
            history = item.get("history", [])
            if not isinstance(question, str) or not question.strip():
                raise ValueError
            if not isinstance(history, list):
                raise ValueError
            if any(
                not isinstance(turn, dict)
                or set(turn) != {"role", "content"}
                or turn["role"] not in ("user", "assistant")
                or not isinstance(turn["content"], str)
                for turn in history
            ):
                raise ValueError
            payloads.append({"question": question, "history": history})
    except (OSError, ValueError, TypeError, KeyError, UnicodeError):
        raise BenchmarkError("Invalid dataset or confirmed corpus manifest") from None
    if len(payloads) * config.repetitions * 2 > config.max_calls:
        raise BenchmarkError("Call limit cannot bound the complete run")
    binding = {
        "dataset_sha256": _digest(dataset_bytes),
        "manifest_sha256": _digest(manifest_bytes),
        "corpus_sha256": corpus_hash,
        "groups": sorted(access.groups),
        "roles": sorted(config.roles),
        "phase": config.phase,
        "frozen_consent": config.frozen_consent,
        "seed": config.seed,
        "repetitions": config.repetitions,
        "max_questions": config.max_questions,
        "max_calls": config.max_calls,
        "max_tokens": config.max_tokens,
        "max_cost_microunits": config.max_cost_microunits,
        "top_k": config.top_k,
        "context_k": config.context_k,
        "prompt_version": prompts.VERSION,
        "prompt_hash": prompts.fingerprint(),
        "prompt_sha256": _digest(
            _encoded(
                [
                    [p.name, _digest(p.read_bytes())]
                    for p in sorted(
                        (prompts.PROMPTS_DIR / prompts.VERSION).glob("*.md")
                    )
                ]
            )
        ),
        "policy_sha256": _digest(
            _encoded({k: sorted(v) for k, v in load_policy().items()})
        ),
        "caveat": (
            "Corpus and adapter limits are attestations, not independently verified. "
            "Checkpoint hashes are unkeyed and do not authenticate its contents."
        ),
    }
    return payloads, binding


def _write_state(directory: Path, state: dict) -> None:
    raw = _encoded(state)
    envelope = _encoded({"state": state, "sha256": _digest(raw)})
    name = ".checkpoint-" + secrets.token_hex(16)
    fd = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(envelope)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(directory / name, directory / "checkpoint.json")
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        (directory / name).unlink(missing_ok=True)


def _private_directory(path: Path) -> None:
    info = path.stat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise BenchmarkError("Resume directory is not private")


def _read_state(directory: Path) -> dict:
    try:
        fd = os.open(directory / "checkpoint.json", os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600
            ):
                raise ValueError
            envelope = json.load(stream)
        state = envelope["state"]
        if not isinstance(state, dict):
            raise ValueError
        if envelope["sha256"] != _digest(_encoded(state)):
            raise ValueError
        return state
    except (OSError, ValueError, KeyError, TypeError):
        raise BenchmarkError("Invalid checkpoint") from None


def _valid_result(
    result: object, question: int, repetition: int, provider: int, spec: ProviderSpec
) -> bool:
    if not isinstance(result, dict) or set(result) != {
        "question_index",
        "repetition",
        "provider",
        "status",
        "answer",
        "sources",
        "usage",
    }:
        return False
    for key, expected in (
        ("question_index", question),
        ("repetition", repetition),
        ("provider", provider),
    ):
        if type(result[key]) is not int or result[key] != expected:
            return False
    if result["status"] != "ok" or not isinstance(result["answer"], str):
        return False
    usage = result["usage"]
    if (
        not isinstance(usage, dict)
        or set(usage)
        != {
            "tokens",
            "cost_microunits",
            "physical_calls",
            "latency_ms",
            "reserved_tokens",
            "operations",
            "unavailable_operations",
            "not_applicable_operations",
            "cost_basis",
            "observed_tokens_partial",
        }
        or (usage["tokens"] is not None and not _nonnegative(usage["tokens"]))
        or (
            usage.get("observed_tokens_partial") is not None
            and not _nonnegative(usage["observed_tokens_partial"])
        )
        or (
            usage["reserved_tokens"] is not None
            and not _nonnegative(usage["reserved_tokens"])
        )
        or not _nonnegative(usage["cost_microunits"])
        or not _positive(usage["physical_calls"])
        or (usage["latency_ms"] is not None and not _nonnegative(usage["latency_ms"]))
        or (usage["tokens"] is not None and usage["tokens"] > spec.max_tokens)
        or (
            usage.get("observed_tokens_partial") is not None
            and usage["observed_tokens_partial"] > spec.max_tokens
        )
        or (
            usage["reserved_tokens"] is not None
            and usage["reserved_tokens"] > spec.max_tokens
        )
        or usage["cost_microunits"] > spec.max_cost_microunits
        or usage["physical_calls"] > spec.max_attempts
    ):
        return False
    if any(
        not isinstance(usage[key], list)
        or any(not isinstance(value, str) for value in usage[key])
        for key in (
            "operations",
            "unavailable_operations",
            "not_applicable_operations",
        )
    ):
        return False
    if not isinstance(usage["cost_basis"], str) or not usage["cost_basis"]:
        return False
    sources = result["sources"]
    if not isinstance(sources, list):
        return False
    for source in sources:
        if (
            not isinstance(source, dict)
            or set(source) != {"number", "text", "document_id", "document_name", "page"}
            or not _positive(source["number"])
            or not isinstance(source["text"], str)
            or any(
                source[key] is not None and not isinstance(source[key], str)
                for key in ("document_id", "document_name")
            )
            or (source["page"] is not None and not _positive(source["page"]))
        ):
            return False
    return True


def run_benchmark(
    config: BenchmarkConfig,
    providers: tuple[Provider, Provider],
    *,
    resume: bool = False,
    allow_terminal: bool = False,
) -> Path:
    """Run or resume; output is a private directory containing answers and excerpts.

    ``config.output`` is an existing parent directory for a new run, or the exact
    run directory when resuming. Reservations are never refunded. Uncertain calls
    make the checkpoint terminal so a crash/error cannot cause a double charge.
    """
    payloads, binding = _inputs(config)
    if len(providers) != 2:
        raise BenchmarkError("Exactly two adapters are required")
    specs = [getattr(p, "spec", None) for p in providers]
    if (
        any(not isinstance(s, ProviderSpec) for s in specs)
        or any(not s.identity or not isinstance(s.identity, str) for s in specs)
        or specs[0].identity == specs[1].identity
        or any(
            s.corpus_sha256 != binding["corpus_sha256"]
            or s.prompt_hash != binding["prompt_hash"]
            or sorted(s.groups) != binding["groups"]
            or not _positive(s.max_tokens)
            or not _positive(s.max_cost_microunits)
            or not _positive(s.max_attempts)
            for s in specs
        )
    ):
        raise BenchmarkError("Invalid or unbounded adapter")
    if any(s.identity.lower().startswith("langdock") for s in specs):
        if os.environ.get("LANGDOCK_SPEND_LIMIT_CONFIRMED") != "1":
            raise BenchmarkError(
                "Langdock requires a confirmed provider-side spend limit."
            )
        try:
            provider_spend_limit = int(os.environ["LANGDOCK_SPEND_LIMIT_MICROUNITS"])
        except (KeyError, ValueError):
            raise BenchmarkError(
                "Langdock requires a provider-side spend limit."
            ) from None
        if provider_spend_limit < config.max_cost_microunits:
            raise BenchmarkError(
                "The configured run ceiling exceeds the provider-side spend limit."
            )
    from legal_rag_chatbot.evaluation.benchmark_adapters import (
        BenchmarkRequest,
        BenchmarkResponse,
        BenchmarkSource,
        BenchmarkUsage,
        Turn,
    )

    binding["providers"] = json.loads(_encoded([asdict(spec) for spec in specs]))
    binding["output_parent"] = str(
        _outside_repo(config.output).parent if resume else _outside_repo(config.output)
    )
    call_count = len(payloads) * config.repetitions * sum(s.max_attempts for s in specs)
    if (
        call_count > config.max_calls
        or len(payloads) * config.repetitions * sum(s.max_tokens for s in specs)
        > config.max_tokens
        or len(payloads)
        * config.repetitions
        * sum(s.max_cost_microunits for s in specs)
        > config.max_cost_microunits
    ):
        raise BenchmarkError("Budget cannot bound the complete run")
    order = [
        (i, rep, provider)
        for i in range(len(payloads))
        for rep in range(config.repetitions)
        for provider in range(2)
    ]
    random.Random(config.seed).shuffle(order)
    binding_hash = _digest(_encoded(binding))
    path = _outside_repo(config.output)
    if not resume:
        path = path / ("benchmark-" + secrets.token_hex(16))
        path.mkdir(mode=0o700)
    _private_directory(path)
    lock_fd = os.open(path / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state = _read_state(path)
            if set(state) != {
                "binding",
                "binding_hash",
                "results",
                "pending",
                "terminal",
            }:
                raise BenchmarkError("Invalid checkpoint")
            if (
                state.get("binding_hash") != binding_hash
                or state.get("binding") != binding
            ):
                raise BenchmarkError("Checkpoint does not match configuration")
            if state["pending"] is not False or state["terminal"] is not False:
                raise BenchmarkError("Checkpoint has uncertain usage and cannot resume")
        else:
            state = {
                "binding": binding,
                "binding_hash": binding_hash,
                "results": [],
                "pending": False,
                "terminal": False,
            }
            _write_state(path, state)
        results = state["results"]
        if not isinstance(results, list) or len(results) > len(order):
            raise BenchmarkError("Invalid checkpoint")
        for result, (question, repetition, provider) in zip(results, order):
            if not _valid_result(
                result, question, repetition, provider, specs[provider]
            ):
                raise BenchmarkError("Invalid checkpoint")
        for index in range(len(results), len(order)):
            question, repetition, provider = order[index]
            state["pending"] = True
            _write_state(path, state)
            try:
                payload = copy.deepcopy(payloads[question])
                request = BenchmarkRequest(
                    question=payload["question"],
                    history=tuple(Turn(**turn) for turn in payload["history"]),
                    access=access_for_roles("benchmark", config.roles),
                    top_k=config.top_k,
                    context_k=config.context_k,
                )
                response = providers[provider].run(request)
                spec = specs[provider]
                if not isinstance(response, BenchmarkResponse):
                    raise ValueError
                usage = response.usage
                if (
                    not isinstance(response.answer, str)
                    or not isinstance(response.sources, tuple)
                    or not isinstance(usage, BenchmarkUsage)
                    or (usage.tokens is not None and not _nonnegative(usage.tokens))
                    or not _nonnegative(usage.cost_microunits)
                    or (usage.tokens is not None and usage.tokens > spec.max_tokens)
                    or (
                        usage.observed_tokens_partial is not None
                        and usage.observed_tokens_partial > spec.max_tokens
                    )
                    or (
                        usage.reserved_tokens is not None
                        and (
                            not _nonnegative(usage.reserved_tokens)
                            or usage.reserved_tokens > spec.max_tokens
                        )
                    )
                    or usage.cost_microunits > spec.max_cost_microunits
                ):
                    raise ValueError
                sources = []
                for source in response.sources:
                    if (
                        not isinstance(source, BenchmarkSource)
                        or not _positive(source.number)
                        or not isinstance(source.text, str)
                        or any(
                            value is not None and not isinstance(value, str)
                            for value in (
                                source.document_id,
                                source.source_uri,
                                source.document_name,
                            )
                        )
                        or (source.page is not None and not _positive(source.page))
                    ):
                        raise ValueError
                    sources.append(
                        {
                            "number": source.number,
                            "text": source.text,
                            "document_id": source.document_id,
                            "document_name": source.document_name,
                            "page": source.page,
                        }
                    )
            except Exception:
                results.append(
                    {
                        "question_index": question,
                        "repetition": repetition,
                        "provider": provider,
                        "status": "error",
                        "error_usage_bound": {
                            "max_tokens": specs[provider].max_tokens,
                            "max_cost_microunits": specs[provider].max_cost_microunits,
                            "max_attempts": specs[provider].max_attempts,
                        },
                    }
                )
                state["pending"] = False
                state["terminal"] = True
                _write_state(path, state)
                if allow_terminal:
                    return path
                raise BenchmarkError(
                    "Adapter failed or usage could not be bounded"
                ) from None
            results.append(
                {
                    "question_index": question,
                    "repetition": repetition,
                    "provider": provider,
                    "status": "ok",
                    "answer": response.answer,
                    "sources": sources,
                    "usage": asdict(usage),
                }
            )
            state["pending"] = False
            _write_state(path, state)
        return path
    finally:
        os.close(lock_fd)


def main(
    argv: list[str] | None = None,
    *,
    provider_factory: Callable[..., object] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a private benchmark configuration"
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--corpus-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--role", required=True, action="append")
    parser.add_argument("--phase", required=True, choices=("dev", "frozen"))
    parser.add_argument("--frozen-consent", action="store_true")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--repetitions", required=True, type=int)
    parser.add_argument("--max-questions", required=True, type=int)
    parser.add_argument("--max-calls", required=True, type=int)
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--max-cost-microunits", required=True, type=int)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--context-k", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--mock-demo",
        action="store_true",
        help="Run two synthetic mock providers and a mock judge outside the repo.",
    )
    parser.add_argument(
        "--live-gate",
        action="store_true",
        help="Request live execution; currently blocked unless end-to-end usage is measurable.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing mock or live benchmark checkpoint.",
    )
    parser.add_argument("--external-question-consent", action="store_true")
    parser.add_argument("--confirm-corpus-binding", action="store_true")
    parser.add_argument("--confirm-role-binding", action="store_true")
    parser.add_argument("--confirm-model-binding", action="store_true")
    parser.add_argument("--confirm-dedicated-provider-scope", action="store_true")
    parser.add_argument("--confirm-provider-spend-limit", action="store_true")
    parser.add_argument("--external-judge-consent", action="store_true")
    args = parser.parse_args(argv)
    config = BenchmarkConfig(
        args.dataset,
        args.corpus_manifest,
        args.output,
        tuple(args.role),
        args.phase,
        args.frozen_consent,
        args.seed,
        args.repetitions,
        args.max_questions,
        args.max_calls,
        args.max_tokens,
        args.max_cost_microunits,
        args.top_k,
        args.context_k,
    )
    try:
        _inputs(config)
        if args.dry_run:
            return 0
        if args.mock_demo:
            if args.live_gate:
                raise BenchmarkError(
                    "The mock pipeline cannot be combined with the live gate."
                )
            from legal_rag_chatbot.evaluation.benchmark_pipeline import (
                run_mock_pipeline,
            )

            run_mock_pipeline(config, resume=args.resume)
            return 0
        if args.live_gate:
            from legal_rag_chatbot.evaluation.benchmark_factory import (
                BenchmarkAuthorization,
            )

            authorization = BenchmarkAuthorization(
                live_gate=True,
                external_question_consent=args.external_question_consent,
                corpus_binding_confirmed=args.confirm_corpus_binding,
                role_binding_confirmed=args.confirm_role_binding,
                model_binding_confirmed=args.confirm_model_binding,
                dedicated_provider_scope_confirmed=args.confirm_dedicated_provider_scope,
                provider_spend_limit_confirmed=args.confirm_provider_spend_limit,
                external_judge_consent=args.external_judge_consent,
            )
            if not all(
                (
                    authorization.external_question_consent,
                    authorization.corpus_binding_confirmed,
                    authorization.role_binding_confirmed,
                    authorization.model_binding_confirmed,
                    authorization.dedicated_provider_scope_confirmed,
                    authorization.provider_spend_limit_confirmed,
                    authorization.external_judge_consent,
                )
            ):
                raise BenchmarkError(
                    "Live execution is blocked: explicit data, corpus, role, model, "
                    "provider-scope, spend-limit and judge approvals are required."
                )
            if provider_factory is None:
                raise BenchmarkError(
                    "Live execution remains disabled in the standalone CLI; "
                    "an explicitly injected and authorized provider factory is required."
                )
            factory_result = provider_factory(config, authorization)
            dataset = json.loads(config.dataset.read_text(encoding="utf-8"))
            from legal_rag_chatbot.evaluation.benchmark_pipeline import (
                run_provider_pipeline,
            )

            run_provider_pipeline(
                config,
                dataset["questions"][: config.max_questions],
                factory_result.providers,
                factory_result.provider_names,
                judge=factory_result.judge,
                judge_name=factory_result.judge_name,
                judge_token_reservation_per_call=(
                    factory_result.judge_token_reservation_per_call
                ),
                resume=args.resume,
            )
            return 0
        raise BenchmarkError(
            "Select --mock-demo for the offline pipeline or --dry-run to validate inputs."
        )
    except BenchmarkError as error:
        print(str(error), file=sys.stderr)
        return 1
    except OSError:
        print("Benchmark input/output failed.", file=sys.stderr)
        return 1
    except Exception:
        print("Benchmark execution failed; details suppressed.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
