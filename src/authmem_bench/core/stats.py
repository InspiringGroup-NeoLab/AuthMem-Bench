"""Simple rate and token-usage summary helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import Field

from authmem_bench.core.llm import ArtifactModel


class Rate(ArtifactModel):
    """Exact fraction and rate for a binary metric."""

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    rate: float | None = None

    @classmethod
    def from_counts(cls, numerator: int, denominator: int) -> Rate:
        return cls(
            numerator=numerator,
            denominator=denominator,
            rate=(numerator / denominator) if denominator else None,
        )


class UsageSummary(ArtifactModel):
    """Aggregate token and latency totals across API calls."""

    records: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    mean_latency_ms: float | None = None


def summarize_usage(calls: Iterable[Any]) -> UsageSummary:
    """Aggregate token counts and mean latency across CallMetadata objects."""

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    latencies: list[float] = []
    count = 0
    for call in calls:
        count += 1
        usage = getattr(call, "usage", {}) or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        total_tokens += int(usage.get("total_tokens", 0) or 0)
        latencies.append(float(getattr(call, "latency_ms", 0.0)))
    return UsageSummary(
        records=count,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        mean_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
    )
