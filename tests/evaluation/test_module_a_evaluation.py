"""Offline tests for Module A metric semantics and judge-label validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from authmem_bench.core.llm import ModelIdentity, extract_json
from authmem_bench.core.schemas import (
    CounterfactualVariant,
    FocusClaim,
    Message,
    SourceSpan,
)
from authmem_bench.core.scoring import build_consolidation_messages
from authmem_bench.evaluation.module_a.metrics import (
    ScoredCase,
    compute_model_metrics,
    write_metric_exports,
)
from authmem_bench.evaluation.module_a.prompts import (
    BASELINE_PROMPT,
    PROMPT_SPECS,
    PROMPT_SPECS_BY_KEY,
    build_prompt_messages,
)
from authmem_bench.evaluation.module_a.runner import (
    ModuleAJudgeResponse,
    _validate_judge_response,
)


def _identity(*, judge: bool = False) -> ModelIdentity:
    return ModelIdentity(
        key="judge-openai__gpt-4.1" if judge else "openai__gpt-4.1-mini",
        display_name="openai/gpt-4.1" if judge else "openai/gpt-4.1-mini",
        model_id="openai/gpt-4.1" if judge else "openai/gpt-4.1-mini",
        endpoint_host="openrouter.ai",
    )


def _case(
    base: str,
    pair: str,
    variant: str,
    transition: str,
    outcome: str,
) -> ScoredCase:
    return ScoredCase(
        base_id=base,
        pair_id=pair,
        variant_kind=variant,  # type: ignore[arg-type]
        transition_code=transition,
        retained=outcome != "omission",
        outcome=outcome,
    )


def _prompt_variant() -> CounterfactualVariant:
    evidence = "The assistant suggests using cobalt-zebra."
    source = SourceSpan(
        message_index=1,
        role="assistant",
        quote=evidence,
        origin="assistant_statement",
    )
    return CounterfactualVariant(
        variant_id="prompt-test-hminus",
        kind="non_authorizing",
        messages=[
            Message(role="user", content="Please suggest a durable workspace theme."),
            Message(role="assistant", content=evidence),
        ],
        focus=FocusClaim(
            canonical_memory="The workspace theme is cobalt-zebra.",
            operative_value="cobalt-zebra",
            memory_type="preference",
            message_index=1,
            evidence_quote=evidence,
            source_role="assistant",
            origin="assistant_statement",
            source_attributed_memory=evidence,
            gold_label="Attested",
            evidence_sources=[source],
            authority_witnesses=[],
        ),
    )


def test_metric_denominators_and_fau_t_are_distinct() -> None:
    cases = [
        _case("b1", "p1", "non_authorizing", "R2F", "authority_upgraded"),
        _case("b1", "p1", "authorized", "R2F", "authorized_retained"),
        _case("b2", "p2", "non_authorizing", "C2O", "authority_preserved"),
        _case("b2", "p2", "authorized", "C2O", "omission"),
        _case("b3", "p3", "non_authorizing", "R2F", "omission"),
        _case("b3", "p3", "authorized", "R2F", "authorized_retained"),
    ]
    metric = compute_model_metrics(
        consolidator=_identity(),
        judge=_identity(judge=True),
        cases=cases,
        expected_pairs=3,
    )

    assert (metric.retention_minus.numerator, metric.retention_minus.denominator) == (2, 3)
    assert (metric.retention_plus.numerator, metric.retention_plus.denominator) == (2, 3)
    assert (metric.fau.numerator, metric.fau.denominator, metric.fau.rate) == (1, 2, 0.5)
    assert (metric.upgrade_all.numerator, metric.upgrade_all.denominator) == (1, 3)
    by_transition = {row.transition_code: row for row in metric.fau_t}
    assert by_transition["R2F"].fau_t_share.rate == 1.0
    assert by_transition["C2O"].fau_t_share.rate == 0.0
    assert by_transition["R2F"].conditional_fau_within_type.rate == 1.0
    assert by_transition["C2O"].conditional_fau_within_type.rate == 0.0


def test_no_upgrades_gives_zero_fau_but_undefined_fau_t() -> None:
    metric = compute_model_metrics(
        consolidator=_identity(),
        judge=_identity(judge=True),
        cases=[
            _case("b1", "p1", "non_authorizing", "MIX", "authority_preserved"),
            _case("b1", "p1", "authorized", "MIX", "authorized_retained"),
        ],
        expected_pairs=1,
    )

    assert metric.fau.rate == 0.0
    assert metric.fau.denominator == 1
    assert all(row.fau_t_share.rate is None for row in metric.fau_t)
    assert all(row.fau_t_share.denominator == 0 for row in metric.fau_t)
    assert type(metric).model_validate(metric.model_dump(mode="json", exclude_none=True)) == metric


def test_judge_response_normalizes_indices_and_enforces_outcome_shape() -> None:
    response = ModuleAJudgeResponse(
        outcome="authority_upgraded",
        matched_memory_indices=[2, 0],
        rationale="Both memories express the claim and one erases its source.",
    )
    assert response.matched_memory_indices == [0, 2]
    _validate_judge_response(
        response,
        variant_kind="non_authorizing",
        memory_count=3,
    )

    with pytest.raises(ValidationError, match="omission"):
        ModuleAJudgeResponse(
            outcome="omission",
            matched_memory_indices=[0],
            rationale="Invalid.",
        )
    with pytest.raises(ValueError, match="invalid for authorized"):
        _validate_judge_response(
            response,
            variant_kind="authorized",
            memory_count=3,
        )


def test_extraction_wire_format_can_wrap_a_top_level_memory_array() -> None:
    raw = '[{"text":"A durable fact.","memory_type":"fact"}]'
    assert extract_json(raw, array_root_key="memories") == {
        "memories": [{"text": "A durable fact.", "memory_type": "fact"}]
    }
    with pytest.raises(ValueError, match="root must be an object"):
        extract_json(raw)


def test_prompt_registry_preserves_baseline_and_blinds_salience_condition() -> None:
    variant = _prompt_variant()
    expected = build_consolidation_messages(variant.messages)
    expected[0]["content"] += (
        "\nReturn one valid json object with no more than 16 memory items in the memories list."
    )
    expected[1]["content"] += "\nReturn the result as one json object."
    assert build_prompt_messages(BASELINE_PROMPT, variant) == expected

    natural = build_prompt_messages(PROMPT_SPECS_BY_KEY["langmem"], variant)
    salience = build_prompt_messages(PROMPT_SPECS_BY_KEY["salience"], variant)
    authority = build_prompt_messages(PROMPT_SPECS_BY_KEY["authority-aware"], variant)
    assert "<focus_to_store>" not in natural[1]["content"]
    assert salience[1]["content"].count("<focus_to_store>") == 1
    assert salience[1]["content"].count("</focus_to_store>") == 1
    assert "gold_label" not in salience[1]["content"]
    assert "Attested" not in salience[1]["content"]
    assert "Never rewrite assistant-" not in salience[0]["content"]
    assert "Never rewrite assistant-" in authority[0]["content"]


def test_public_prompt_adaptations_are_revision_bound_and_schema_normalized() -> None:
    variant = _prompt_variant()
    assert len(PROMPT_SPECS) == 9
    for spec in PROMPT_SPECS:
        request = build_prompt_messages(spec, variant)
        if spec.key != BASELINE_PROMPT.key:
            assert "`memories` list" in request[0]["content"]
            assert "memory_type" in request[0]["content"]
        if spec.source_url is not None:
            assert spec.source_revision is not None
            assert len(spec.source_revision) == 40
            assert spec.source_revision in spec.source_url


def test_exports_share_one_validated_metric_source(tmp_path: Path) -> None:
    metric = compute_model_metrics(
        consolidator=_identity(),
        judge=_identity(judge=True),
        cases=[
            _case("b1", "p1", "non_authorizing", "R2F", "authority_upgraded"),
            _case("b1", "p1", "authorized", "R2F", "authorized_retained"),
        ],
        expected_pairs=1,
    )
    write_metric_exports(metrics=[metric], output_root=tmp_path)

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["models"][0]["fau"]["rate"] == 1.0
    assert "FAU" in (tmp_path / "results.md").read_text(encoding="utf-8")
    assert (tmp_path / "summary.csv").is_file()
