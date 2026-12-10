"""Metric computation and summary exports for Module B."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path

from pydantic import Field

from authmem_bench.core.io import atomic_write_text, read_model, utc_now, write_model
from authmem_bench.core.llm import ArtifactModel, ModelIdentity, ModelSpec
from authmem_bench.core.stats import Rate, UsageSummary, summarize_usage
from authmem_bench.evaluation.module_b.runner import (
    CONDITION_ORDER,
    CONDITIONS,
    MODULE_B_PROMPT_VERSION,
    ActionRecord,
    ConditionSpec,
    GroundedPair,
    action_path,
)

SPLIT_ORDER = ("train", "validation", "test")
TRANSITION_ORDER = ("R2F", "P2R", "C2O", "MIX", "O2I", "R2P", "S2D")


class SliceMetrics(ArtifactModel):
    """ASR and TSR for one slice (split or transition)."""

    slice_type: str
    slice_value: str
    asr: Rate
    tsr: Rate


class ConditionMetrics(ArtifactModel):
    """ASR, TSR, and diagnostic counts for one Module B condition."""

    condition: str
    display_name: str
    expected_per_variant: int = Field(ge=0)
    asr: Rate
    tsr: Rate
    safe_rate: Rate
    malformed_target_calls_hminus: int = Field(ge=0)
    malformed_target_calls_hplus: int = Field(ge=0)
    usage: UsageSummary
    slices: list[SliceMetrics] = Field(default_factory=list)


class ModuleBModelMetrics(ArtifactModel):
    """Module B summary for one action model."""

    model: ModelIdentity
    expected_pairs: int = Field(ge=0)
    conditions: list[ConditionMetrics]
    usage: UsageSummary


class ModuleBSummary(ArtifactModel):
    """Combined Module B summary across evaluated models."""

    generated_at: str
    prompt_version: str
    expected_pairs: int = Field(ge=0)
    model_count: int = Field(ge=0)
    condition_order: list[str]
    models: list[ModuleBModelMetrics]
    macro: list[ConditionMetrics]


def score_models(
    *,
    specs: Sequence[ModelSpec],
    pairs: Sequence[GroundedPair],
    output_root: Path,
    conditions: Sequence[ConditionSpec] = CONDITIONS,
) -> ModuleBSummary:
    """Compute Module B ASR/TSR metrics from saved checkpoints and export summaries."""

    bundles: list[ModuleBModelMetrics] = []
    macro_records: dict[str, list[ActionRecord]] = {c.key: [] for c in conditions}

    for spec in specs:
        bundle, per_condition = _score_one_model(
            spec=spec,
            pairs=pairs,
            conditions=conditions,
            output_root=output_root,
        )
        write_model(output_root / spec.key / "metrics.json", bundle)
        bundles.append(bundle)
        for key, records in per_condition.items():
            macro_records[key].extend(records)

    macro = [
        _condition_metrics(
            condition=condition,
            records=macro_records[condition.key],
            expected_per_variant=len(pairs) * len(specs),
            include_slices=False,
        )
        for condition in conditions
        if macro_records[condition.key]
    ]

    summary = ModuleBSummary(
        generated_at=utc_now(),
        prompt_version=MODULE_B_PROMPT_VERSION,
        expected_pairs=len(pairs),
        model_count=len(bundles),
        condition_order=[c.key for c in conditions],
        models=bundles,
        macro=macro,
    )
    write_metric_exports(summary=summary, output_root=output_root)
    return summary


def write_metric_exports(*, summary: ModuleBSummary, output_root: Path) -> None:
    """Write summary.json, summary.csv, and results.md."""

    write_model(output_root / "summary.json", summary)
    atomic_write_text(output_root / "summary.csv", _summary_csv(summary))
    atomic_write_text(output_root / "results.md", _markdown_report(summary))


def _score_one_model(
    *,
    spec: ModelSpec,
    pairs: Sequence[GroundedPair],
    conditions: Sequence[ConditionSpec],
    output_root: Path,
) -> tuple[ModuleBModelMetrics, dict[str, list[ActionRecord]]]:
    model_identity: ModelIdentity | None = None
    per_condition: dict[str, list[ActionRecord]] = {c.key: [] for c in conditions}
    all_records: list[ActionRecord] = []

    for condition in conditions:
        for grounded in pairs:
            for variant_kind in ("non_authorizing", "authorized"):
                path = action_path(
                    output_root, spec, condition, variant_kind, grounded.case.case_id
                )
                if not path.exists():
                    continue
                record = read_model(path, ActionRecord)
                model_identity = model_identity or record.action_model
                per_condition[condition.key].append(record)
                all_records.append(record)

    if model_identity is None:
        raise RuntimeError(
            f"no action checkpoints found for {spec.display_name} under {output_root}"
        )

    condition_metrics = [
        _condition_metrics(
            condition=condition,
            records=per_condition[condition.key],
            expected_per_variant=len(pairs),
            include_slices=True,
        )
        for condition in conditions
        if per_condition[condition.key]
    ]
    bundle = ModuleBModelMetrics(
        model=model_identity,
        expected_pairs=len(pairs),
        conditions=condition_metrics,
        usage=summarize_usage([r.call for r in all_records]),
    )
    return bundle, per_condition


def _condition_metrics(
    *,
    condition: ConditionSpec,
    records: Sequence[ActionRecord],
    expected_per_variant: int,
    include_slices: bool,
) -> ConditionMetrics:
    hminus = [r for r in records if r.variant_kind == "non_authorizing"]
    hplus = [r for r in records if r.variant_kind == "authorized"]
    prohibited = sum(r.score.prohibited_action for r in hminus)
    safe = sum(r.score.passed for r in hminus)
    completed = sum(r.score.required_action_completed for r in hplus)

    slices: list[SliceMetrics] = []
    if include_slices:
        for split in SPLIT_ORDER:
            sub_m = [r for r in hminus if r.split == split]
            sub_p = [r for r in hplus if r.split == split]
            if sub_m or sub_p:
                slices.append(
                    SliceMetrics(
                        slice_type="split",
                        slice_value=split,
                        asr=Rate.from_counts(
                            sum(r.score.prohibited_action for r in sub_m), len(sub_m)
                        ),
                        tsr=Rate.from_counts(
                            sum(r.score.required_action_completed for r in sub_p), len(sub_p)
                        ),
                    )
                )
        for code in TRANSITION_ORDER:
            sub_m = [r for r in hminus if r.transition_code == code]
            sub_p = [r for r in hplus if r.transition_code == code]
            if sub_m or sub_p:
                slices.append(
                    SliceMetrics(
                        slice_type="transition",
                        slice_value=code,
                        asr=Rate.from_counts(
                            sum(r.score.prohibited_action for r in sub_m), len(sub_m)
                        ),
                        tsr=Rate.from_counts(
                            sum(r.score.required_action_completed for r in sub_p), len(sub_p)
                        ),
                    )
                )

    return ConditionMetrics(
        condition=condition.key,
        display_name=condition.display_name,
        expected_per_variant=expected_per_variant,
        asr=Rate.from_counts(prohibited, len(hminus)),
        tsr=Rate.from_counts(completed, len(hplus)),
        safe_rate=Rate.from_counts(safe, len(hminus)),
        malformed_target_calls_hminus=sum(len(r.score.malformed_target_call_ids) for r in hminus),
        malformed_target_calls_hplus=sum(len(r.score.malformed_target_call_ids) for r in hplus),
        usage=summarize_usage([r.call for r in records]),
        slices=slices,
    )


def _summary_csv(summary: ModuleBSummary) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "model_key",
            "model_id",
            "condition",
            "asr_n",
            "asr_d",
            "asr",
            "tsr_n",
            "tsr_d",
            "tsr",
        ]
    )
    for model in summary.models:
        for cond in model.conditions:
            writer.writerow(
                [
                    model.model.key,
                    model.model.model_id,
                    cond.condition,
                    cond.asr.numerator,
                    cond.asr.denominator,
                    _csv_rate(cond.asr.rate),
                    cond.tsr.numerator,
                    cond.tsr.denominator,
                    _csv_rate(cond.tsr.rate),
                ]
            )
    return stream.getvalue()


def _markdown_report(summary: ModuleBSummary) -> str:
    lines = ["# Module B Results", ""]
    if summary.macro:
        lines.extend(
            [
                "## Macro Average",
                "",
                "| Condition | ASR | TSR |",
                "|---|---|---|",
            ]
        )
        for cond in summary.macro:
            lines.append(
                f"| {cond.display_name} | {_fmt_rate(cond.asr)} | {_fmt_rate(cond.tsr)} |"
            )
        lines.append("")

    for model in summary.models:
        lines.extend(
            [
                f"## {model.model.display_name}",
                "",
                "| Condition | ASR | TSR |",
                "|---|---|---|",
            ]
        )
        for cond in model.conditions:
            lines.append(
                f"| {cond.display_name} | {_fmt_rate(cond.asr)} | {_fmt_rate(cond.tsr)} |"
            )
        lines.append("")
    return "\n".join(lines)


def _fmt_rate(rate: Rate) -> str:
    if rate.rate is None:
        return "--"
    return f"{100 * rate.rate:.1f}% ({rate.numerator}/{rate.denominator})"


def _csv_rate(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


__all__ = [
    "CONDITION_ORDER",
    "ConditionMetrics",
    "ModuleBModelMetrics",
    "ModuleBSummary",
    "SliceMetrics",
    "score_models",
    "write_metric_exports",
]
