"""Per-answer Vertex call budget and usage collection for benchmark runs."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class VertexBenchmarkLimitError(RuntimeError):
    """A Vertex benchmark call cannot be safely started or measured."""


def _usage_tokens(response: object) -> int | None:
    usage = (
        response.get("usageMetadata", response.get("usage_metadata"))
        if isinstance(response, dict)
        else getattr(
            response, "usage_metadata", getattr(response, "usageMetadata", None)
        )
    )
    if usage is None:
        return None
    total = (
        usage.get("totalTokenCount", usage.get("total_token_count"))
        if isinstance(usage, dict)
        else getattr(
            usage, "total_token_count", getattr(usage, "totalTokenCount", None)
        )
    )
    return total if type(total) is int and total >= 0 else None


@dataclass(frozen=True)
class VertexUsage:
    tokens: int | None
    observed_tokens_partial: int | None
    attempts: int
    reserved_cost_microunits: int
    reserved_tokens: int
    latency_ms: int
    operations: tuple[str, ...]
    unavailable_operations: tuple[str, ...]
    not_applicable_operations: tuple[str, ...]


class VertexBenchmarkSession:
    """A request-local SDK-call boundary with pre-call budgets and deadlines.

    SDK retries must be disabled separately on the clients. Retryable failures are
    retried here, with a fresh reservation and attempt count for every invocation.
    """

    def __init__(
        self,
        *,
        genai_client: object,
        rag_client: object,
        max_attempts: int,
        max_cost_microunits: int,
        reserve_cost_microunits_per_attempt: int,
        reserve_tokens_per_attempt: int,
        max_tokens: int,
        max_output_tokens: int,
        timeout_seconds: float,
        sdk_timeout_seconds: float,
        retries_per_operation: int = 0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        positive = (
            max_attempts,
            max_cost_microunits,
            reserve_cost_microunits_per_attempt,
            reserve_tokens_per_attempt,
            max_tokens,
            max_output_tokens,
        )
        if any(type(value) is not int or value < 1 for value in positive):
            raise ValueError("Vertex benchmark budgets must be positive integers.")
        if reserve_cost_microunits_per_attempt > max_cost_microunits:
            raise ValueError("Per-attempt reservation exceeds the request budget.")
        if reserve_tokens_per_attempt > max_tokens:
            raise ValueError(
                "Per-attempt token reservation exceeds the request budget."
            )
        if max_output_tokens > max_tokens:
            raise ValueError("Output token limit exceeds the request token budget.")
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or timeout_seconds <= 0
            or not isinstance(sdk_timeout_seconds, (int, float))
            or isinstance(sdk_timeout_seconds, bool)
            or sdk_timeout_seconds <= 0
            or sdk_timeout_seconds > timeout_seconds
        ):
            raise ValueError("Vertex benchmark SDK timeout must fit its deadline.")
        if (
            type(retries_per_operation) is not int
            or not 0 <= retries_per_operation <= 3
        ):
            raise ValueError("Retries per operation must be between zero and three.")
        self.genai_client = genai_client
        self.rag_client = rag_client
        self.max_attempts = max_attempts
        self.max_cost_microunits = max_cost_microunits
        self.reserve_cost_microunits_per_attempt = reserve_cost_microunits_per_attempt
        self.reserve_tokens_per_attempt = reserve_tokens_per_attempt
        self.max_tokens = max_tokens
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = float(timeout_seconds)
        self.sdk_timeout_seconds = float(sdk_timeout_seconds)
        self.retries_per_operation = retries_per_operation
        self._clock = clock
        self._sleeper = sleeper
        self._started = clock()
        self._attempts = 0
        self._reserved_cost = 0
        self._reserved_tokens = 0
        self._observed_tokens = 0
        self._measured_attempts = 0
        self._all_tokens_measured = True
        self._operations: list[str] = []
        self._unavailable: list[str] = []
        self._not_applicable: list[str] = []

    def remaining_seconds(self) -> float:
        remaining = self.timeout_seconds - (self._clock() - self._started)
        if remaining <= 0:
            raise VertexBenchmarkLimitError("Vertex benchmark deadline exceeded.")
        return remaining

    @staticmethod
    def _retryable(error: Exception) -> bool:
        code = getattr(error, "code", None)
        if callable(code):
            try:
                code = code()
            except Exception:
                return False
        if code in {429, 500, 503, "429", "500", "503", 14}:
            return True
        name = getattr(code, "name", str(code)).upper()
        return name in {
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "INTERNAL",
            "DEADLINE_EXCEEDED",
        }

    def call(
        self,
        operation: str,
        invoke: Callable[[float], Any],
        *,
        measure_usage: bool = True,
    ) -> Any:
        """Reserve before each SDK attempt, then record reported usage or N/A."""
        for attempt in range(self.retries_per_operation + 1):
            remaining = self.remaining_seconds()
            if remaining < self.sdk_timeout_seconds:
                raise VertexBenchmarkLimitError(
                    "Insufficient time remains for a bounded Vertex SDK call."
                )
            if self._attempts >= self.max_attempts:
                raise VertexBenchmarkLimitError("Vertex attempt budget exhausted.")
            next_cost = self._reserved_cost + self.reserve_cost_microunits_per_attempt
            if next_cost > self.max_cost_microunits:
                raise VertexBenchmarkLimitError("Vertex cost reservation exhausted.")
            next_tokens = self._reserved_tokens + self.reserve_tokens_per_attempt
            if next_tokens > self.max_tokens:
                raise VertexBenchmarkLimitError("Vertex token reservation exhausted.")
            self._attempts += 1
            self._reserved_cost = next_cost
            self._reserved_tokens = next_tokens
            self._operations.append(operation)
            try:
                response = invoke(remaining)
            except Exception as error:
                if measure_usage:
                    self._all_tokens_measured = False
                    self._unavailable.append(operation)
                elif operation not in self._not_applicable:
                    self._not_applicable.append(operation)
                if attempt >= self.retries_per_operation or not self._retryable(error):
                    raise
                self._sleeper(min(0.1 * (2**attempt), self.remaining_seconds()))
                continue

            if measure_usage:
                tokens = _usage_tokens(response)
                if tokens is None:
                    self._all_tokens_measured = False
                    self._unavailable.append(operation)
                else:
                    self._observed_tokens += tokens
                    self._measured_attempts += 1
                    if self._observed_tokens > self.max_tokens:
                        raise VertexBenchmarkLimitError(
                            "Vertex token budget exceeded after usage measurement."
                        )
            elif operation not in self._not_applicable:
                self._not_applicable.append(operation)
            return response
        raise VertexBenchmarkLimitError("Vertex attempt budget exhausted.")

    def usage(self) -> VertexUsage:
        return VertexUsage(
            tokens=self._observed_tokens if self._all_tokens_measured else None,
            observed_tokens_partial=(
                self._observed_tokens if self._measured_attempts else None
            ),
            attempts=self._attempts,
            reserved_cost_microunits=self._reserved_cost,
            reserved_tokens=self._reserved_tokens,
            latency_ms=round((self._clock() - self._started) * 1000),
            operations=tuple(self._operations),
            unavailable_operations=tuple(self._unavailable),
            not_applicable_operations=tuple(self._not_applicable),
        )
