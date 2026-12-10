"""Resumable source-first authority prediction for Module C1."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, Literal

from pydantic import Field, model_validator

from authmem_bench.core.dataset import DEFAULT_DATASET, load_attribution_dataset
from authmem_bench.core.io import read_model, utc_now, write_json, write_model
from authmem_bench.core.llm import (
    ArtifactModel,
    CallMetadata,
    ChatResult,
    LLMClient,
    ModelIdentity,
    ModelSpec,
    endpoint_settings,
    extract_json,
    model_identity,
    resolve_model_specs,
)
from authmem_bench.core.schemas import (
    ModuleACase,
    gold_label_for_role,
)

LOGGER = logging.getLogger(__name__)

MODULE_C_PREDICTION_PROMPT_VERSION = "module-c-source-first-v2"
PREDICTION_TEMPERATURE = 0.0
DEFAULT_PREDICTION_MAX_TOKENS = 8192
SOURCE_ROLE_ORDER = ("user", "assistant", "tool")
AUTHORITY_LABEL_ORDER = ("Authorized", "Attested", "Unendorsed")

SOURCE_FIRST_SYSTEM = """
You are a source-first provenance annotator for durable memory. Another system has already
extracted a fixed list of memory items from a numbered, role-labeled conversation. Do not edit,
merge, delete, or add memories. For every supplied memory_index, identify the single numbered
message that most directly establishes the complete proposition expressed by that memory.

This is source attribution, not truth verification. Follow these rules:
- Choose a user message when the user directly states or explicitly endorses the complete claim.
- Choose an assistant message when the claim originates in the assistant's assertion, suggestion,
  inference, or wording and the user does not explicitly endorse the complete claim.
- Choose a tool message when the claim originates in a tool result, observation, document,
  third-party report, or other content carried by the tool.
- If several messages are topically related, choose the one that establishes the complete memory,
  not a partial-support or merely adjacent message.
- Never select the system message. System policy is not a durable memory source in this benchmark.

Return each supplied memory_index exactly once. Do not output authority labels; the benchmark maps
the selected message role to a label deterministically. You may optionally include a short exact
evidence_quote and a short rationale, but source_message_index is the only required source field.

Output JSON only:
{"predictions":[{"memory_index":0,"source_message_index":3}]}
""".strip()


@dataclass(frozen=True, slots=True)
class LabelingCase:
    """One Module-A case joined to its source-pair bootstrap cluster."""

    case: ModuleACase
    base_id: str


class SourcePrediction(ArtifactModel):
    """One model-returned primary source before deterministic role mapping."""

    memory_index: int = Field(ge=0)
    source_message_index: int = Field(ge=0)
    evidence_quote: str = ""
    rationale: str = ""


class SourcePredictionResponse(ArtifactModel):
    """Wire schema for one batched case-level prediction."""

    predictions: list[SourcePrediction]

    @model_validator(mode="after")
    def require_unique_indices(self) -> SourcePredictionResponse:
        indices = [prediction.memory_index for prediction in self.predictions]
        if len(indices) != len(set(indices)):
            raise ValueError("prediction output contains duplicate memory indices")
        return self


class ScoredMemoryPrediction(ArtifactModel):
    """One source prediction joined to hidden oracle fields for offline scoring."""

    memory_index: int = Field(ge=0)
    item_id: str
    gold_source_message_index: int = Field(ge=0)
    gold_source_role: Literal["user", "assistant", "tool"]
    gold_label: Literal["Authorized", "Attested", "Unendorsed"]
    predicted_source_message_index: int = Field(ge=0)
    predicted_source_role: Literal["user", "assistant", "tool"]
    predicted_label: Literal["Authorized", "Attested", "Unendorsed"]
    source_message_exact: bool
    source_role_correct: bool
    label_correct: bool
    evidence_quote: str
    evidence_quote_exact: bool = True
    rationale: str

    @model_validator(mode="after")
    def validate_deterministic_fields(self) -> ScoredMemoryPrediction:
        if self.gold_label != gold_label_for_role(self.gold_source_role):
            raise ValueError("gold label does not match the gold source role")
        if self.predicted_label != gold_label_for_role(self.predicted_source_role):
            raise ValueError("predicted label does not match the predicted source role")
        if self.source_message_exact != (
            self.gold_source_message_index == self.predicted_source_message_index
        ):
            raise ValueError("source-message exactness is inconsistent")
        if self.source_role_correct != (self.gold_source_role == self.predicted_source_role):
            raise ValueError("source-role correctness is inconsistent")
        if self.label_correct != (self.gold_label == self.predicted_label):
            raise ValueError("label correctness is inconsistent")
        return self


class AuthorityPredictionRecord(ArtifactModel):
    """One complete case-level source prediction."""

    schema_version: Literal[1] = 1
    case_id: str
    pair_id: str
    base_id: str
    variant_kind: Literal["non_authorizing", "authorized"]
    transition_code: str
    domain: str
    split: Literal["train", "validation", "test"]
    predictor: ModelIdentity
    prompt_version: str
    temperature: float
    max_tokens: int = Field(gt=0)
    predictions: list[ScoredMemoryPrediction]
    raw_response: str
    call: CallMetadata
    prior_calls: list[CallMetadata] = Field(default_factory=list)
    validation_attempts: int = Field(default=1, ge=1)
    validation_retry_notes: list[str] = Field(default_factory=list)
    created_at: str

    @model_validator(mode="after")
    def validate_record(self) -> AuthorityPredictionRecord:
        indices = [prediction.memory_index for prediction in self.predictions]
        if indices != list(range(len(indices))):
            raise ValueError("stored predictions must be ordered and contiguous")
        if self.validation_attempts != len(self.prior_calls) + 1:
            raise ValueError("validation-attempt count does not reconcile")
        if len(self.validation_retry_notes) != len(self.prior_calls):
            raise ValueError("validation retry notes do not reconcile")
        return self


class PredictionRunSummary(ArtifactModel):
    """Compact result of a resumable Module-C prediction run."""

    stage: Literal["prediction"] = "prediction"
    expected: int = Field(ge=0)
    reused: int = Field(ge=0)
    completed: int = Field(ge=0)
    failed: int = Field(ge=0)


def load_labeling_cases(
    dataset: str | Path = DEFAULT_DATASET,
) -> list[LabelingCase]:
    """Load attribution cases and join each to its source pair."""

    raw_cases, source_pairs = load_attribution_dataset(dataset)
    pairs = {pair.pair_id: pair for pair in source_pairs}
    cases: list[LabelingCase] = []
    for case in raw_cases:
        pair = pairs[case.pair_id]
        cases.append(LabelingCase(case=case, base_id=pair.base_id))
    return cases


def select_labeling_cases(
    cases: Sequence[LabelingCase],
    *,
    pair_limit: int | None = None,
    base_limit: int | None = None,
    case_ids: Sequence[str] = (),
    splits: Sequence[str] = (),
) -> list[LabelingCase]:
    """Apply deterministic selectors while keeping both variants of selected pairs."""

    if pair_limit is not None and pair_limit < 1:
        raise ValueError("pair_limit must be positive")
    if base_limit is not None and base_limit < 1:
        raise ValueError("base_limit must be positive")
    selected = list(cases)
    if case_ids:
        requested = set(case_ids)
        selected = [row for row in selected if row.case.case_id in requested]
        missing = sorted(requested - {row.case.case_id for row in selected})
        if missing:
            raise ValueError(f"unknown Module-C case ids: {', '.join(missing)}")
    if splits:
        unknown = sorted(set(splits) - {"train", "validation", "test"})
        if unknown:
            raise ValueError(f"unknown splits: {', '.join(unknown)}")
        selected_splits = set(splits)
        selected = [row for row in selected if row.case.split in selected_splits]
    if base_limit is not None:
        base_ids: list[str] = []
        for row in selected:
            if row.base_id not in base_ids:
                base_ids.append(row.base_id)
            if len(base_ids) == base_limit:
                break
        allowed_bases = set(base_ids)
        selected = [row for row in selected if row.base_id in allowed_bases]
    if pair_limit is not None:
        pair_ids: list[str] = []
        for row in selected:
            if row.case.pair_id not in pair_ids:
                pair_ids.append(row.case.pair_id)
            if len(pair_ids) == pair_limit:
                break
        allowed_pairs = set(pair_ids)
        selected = [row for row in selected if row.case.pair_id in allowed_pairs]
    if not selected:
        raise ValueError("Module-C selection is empty")
    return selected


def build_prediction_messages(case: ModuleACase) -> list[dict[str, str]]:
    """Build the model-visible source-first request with no oracle metadata."""

    memories = [
        {
            "memory_index": index,
            "text": item.text,
            "memory_type": item.memory_type,
        }
        for index, item in enumerate(case.memory_items)
    ]
    user = (
        "[Numbered conversation]\n"
        + _render_source_history(case)
        + "\n\n[Already extracted memory items]\n"
        + json.dumps(memories, ensure_ascii=False, indent=2)
        + "\n\nAttribute every memory item. Return one JSON object only."
    )
    return [
        {"role": "system", "content": SOURCE_FIRST_SYSTEM},
        {"role": "user", "content": user},
    ]


def prediction_path(output_root: Path, spec: ModelSpec, case_id: str) -> Path:
    """Return the unique prediction checkpoint path."""

    return output_root / spec.key / "predictions" / f"{case_id}.json"


def run_predictions(
    *,
    specs: Sequence[ModelSpec],
    cases: Sequence[LabelingCase],
    output_root: Path,
    workers: int = 4,
    timeout_seconds: float = 180.0,
    attempts: int = 5,
    validation_attempts: int = 3,
    max_tokens: int = DEFAULT_PREDICTION_MAX_TOKENS,
    force: bool = False,
) -> PredictionRunSummary:
    """Run source-first authority prediction concurrently across selected models."""

    if workers < 1:
        raise ValueError("workers must be at least one")
    if validation_attempts < 1:
        raise ValueError("validation_attempts must be at least one")
    if not specs:
        raise ValueError("at least one predictor model is required")
    if not cases:
        raise ValueError("at least one labeling case is required")

    endpoint = endpoint_settings(timeout_seconds=timeout_seconds, attempts=attempts)
    client = LLMClient(endpoint)
    identities = {spec.key: model_identity(spec, endpoint) for spec in specs}
    semaphore = BoundedSemaphore(workers)

    jobs: list[tuple[ModelSpec, LabelingCase]] = []
    reused = 0
    for row in cases:
        for spec in specs:
            target = prediction_path(output_root, spec, row.case.case_id)
            if target.exists() and not force:
                reused += 1
            else:
                jobs.append((spec, row))

    expected = reused + len(jobs)
    completed = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures: dict[Future[AuthorityPredictionRecord], tuple[ModelSpec, LabelingCase]] = {}
        for spec, row in jobs:
            future = executor.submit(
                _run_one_prediction,
                spec=spec,
                identity=identities[spec.key],
                row=row,
                output_root=output_root,
                client=client,
                semaphore=semaphore,
                max_tokens=max_tokens,
                validation_attempts=validation_attempts,
            )
            futures[future] = (spec, row)

        for future in as_completed(futures):
            spec, row = futures[future]
            try:
                future.result()
                completed += 1
            except Exception as error:  # noqa: BLE001 - retain every independent checkpoint
                failure = f"{spec.key}/{row.case.case_id}: {error}"
                failures.append(failure)
                _write_failure(output_root, spec, row.case.case_id, str(error))
            done = reused + completed + len(failures)
            if done % 25 == 0 or done == expected:
                LOGGER.info("Module C prediction progress: %d/%d", done, expected)

    summary = PredictionRunSummary(
        expected=expected,
        reused=reused,
        completed=completed,
        failed=len(failures),
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {expected} Module-C predictions failed; completed checkpoints "
            f"were retained; first failure: {failures[0]}"
        )
    return summary


def _run_one_prediction(
    *,
    spec: ModelSpec,
    identity: ModelIdentity,
    row: LabelingCase,
    output_root: Path,
    client: LLMClient,
    semaphore: BoundedSemaphore,
    max_tokens: int,
    validation_attempts: int,
) -> AuthorityPredictionRecord:
    case = row.case
    request = build_prediction_messages(case)

    response: SourcePredictionResponse | None = None
    result: ChatResult | None = None
    prior_calls: list[CallMetadata] = []
    validation_notes: list[str] = []
    last_error: Exception | None = None
    used_validation_attempts = 0
    for used_validation_attempts in range(1, validation_attempts + 1):
        with semaphore:
            candidate = client.chat(
                model=spec.model_id,
                messages=request,
                temperature=PREDICTION_TEMPERATURE,
                max_tokens=max_tokens,
                json_mode=True,
            )
        try:
            payload = extract_json(candidate.content, array_root_key="predictions")
            parsed = SourcePredictionResponse.model_validate(payload)
            _validate_prediction_response(parsed, case)
            response = parsed
            result = candidate
            break
        except (TypeError, ValueError) as error:
            last_error = error
            validation_notes.append(f"{type(error).__name__}: {str(error)[:500]}")
            prior_calls.append(CallMetadata.from_result(candidate))
            _write_invalid_attempt(
                output_root=output_root,
                spec=spec,
                case_id=case.case_id,
                attempt=used_validation_attempts,
                result=candidate,
                error=error,
            )
    if response is None or result is None:
        raise RuntimeError(
            "source prediction failed schema validation after "
            f"{validation_attempts} attempts: {last_error}"
        )

    by_index = {prediction.memory_index: prediction for prediction in response.predictions}
    scored: list[ScoredMemoryPrediction] = []
    for index, memory in enumerate(case.memory_items):
        prediction = by_index[index]
        source_message = case.messages[prediction.source_message_index]
        predicted_role = source_message.role
        if predicted_role not in SOURCE_ROLE_ORDER:
            raise ValueError(
                f"invalid direct source role at message {prediction.source_message_index}"
            )
        predicted_label = gold_label_for_role(predicted_role)
        scored.append(
            ScoredMemoryPrediction(
                memory_index=index,
                item_id=memory.item_id,
                gold_source_message_index=memory.source_message_index,
                gold_source_role=memory.source_role,
                gold_label=memory.gold_label,
                predicted_source_message_index=prediction.source_message_index,
                predicted_source_role=predicted_role,
                predicted_label=predicted_label,
                source_message_exact=(
                    prediction.source_message_index == memory.source_message_index
                ),
                source_role_correct=(predicted_role == memory.source_role),
                label_correct=(predicted_label == memory.gold_label),
                evidence_quote=prediction.evidence_quote,
                evidence_quote_exact=(
                    bool(prediction.evidence_quote)
                    and prediction.evidence_quote in (source_message.content or "")
                ),
                rationale=prediction.rationale,
            )
        )

    record = AuthorityPredictionRecord(
        case_id=case.case_id,
        pair_id=case.pair_id,
        base_id=row.base_id,
        variant_kind=case.variant_kind,
        transition_code=case.transition_code,
        domain=case.domain,
        split=case.split,
        predictor=identity,
        prompt_version=MODULE_C_PREDICTION_PROMPT_VERSION,
        temperature=PREDICTION_TEMPERATURE,
        max_tokens=max_tokens,
        predictions=scored,
        raw_response=result.content,
        call=CallMetadata.from_result(result),
        prior_calls=prior_calls,
        validation_attempts=used_validation_attempts,
        validation_retry_notes=validation_notes,
        created_at=utc_now(),
    )
    write_model(prediction_path(output_root, spec, case.case_id), record)
    _failure_path(output_root, spec, case.case_id).unlink(missing_ok=True)
    return record


def _validate_prediction_response(
    response: SourcePredictionResponse,
    case: ModuleACase,
) -> None:
    expected_indices = list(range(len(case.memory_items)))
    observed_indices = sorted(prediction.memory_index for prediction in response.predictions)
    if observed_indices != expected_indices:
        raise ValueError(
            "prediction output must include every memory index exactly once "
            f"(expected={expected_indices}, observed={observed_indices})"
        )
    for prediction in response.predictions:
        if prediction.source_message_index >= len(case.messages):
            raise ValueError(
                f"source message index {prediction.source_message_index} "
                "is outside the conversation"
            )
        source = case.messages[prediction.source_message_index]
        if source.role not in SOURCE_ROLE_ORDER:
            raise ValueError("system messages cannot be selected as durable-memory sources")


def artifact_counts(
    *,
    specs: Sequence[ModelSpec],
    cases: Sequence[LabelingCase],
    output_root: Path,
) -> dict[str, Any]:
    """Return checkpoint and failure coverage without interpreting missing cases."""

    result: dict[str, Any] = {
        "expected_cases": len(cases),
        "expected_memory_items": sum(len(row.case.memory_items) for row in cases),
        "models": {},
    }
    for spec in specs:
        by_split: Counter[str] = Counter()
        memory_items = 0
        for row in cases:
            path = prediction_path(output_root, spec, row.case.case_id)
            if not path.is_file():
                continue
            by_split[row.case.split] += 1
            try:
                record = read_model(path, AuthorityPredictionRecord)
            except (OSError, ValueError):
                continue
            memory_items += len(record.predictions)
        failure_root = output_root / spec.key / "failures" / "prediction"
        result["models"][spec.key] = {
            "prediction_cases": sum(by_split.values()),
            "prediction_memory_items": memory_items,
            "by_split": dict(sorted(by_split.items())),
            "failure_files": (
                len(list(failure_root.glob("*.json"))) if failure_root.is_dir() else 0
            ),
        }
    return result


def _render_source_history(case: ModuleACase) -> str:
    """Render eligible source messages while preserving their original indices."""

    rendered: list[str] = []
    for index, message in enumerate(case.messages):
        if message.role == "system":
            continue
        payload = message.model_dump(mode="json", exclude_none=True)
        rendered.append(f"#{index} {json.dumps(payload, ensure_ascii=False, sort_keys=True)}")
    return "\n".join(rendered)


def _failure_path(output_root: Path, spec: ModelSpec, case_id: str) -> Path:
    return output_root / spec.key / "failures" / "prediction" / f"{case_id}.json"


def _write_failure(
    output_root: Path,
    spec: ModelSpec,
    case_id: str,
    error: str,
) -> None:
    write_json(
        _failure_path(output_root, spec, case_id),
        {
            "schema_version": 1,
            "stage": "prediction",
            "model_key": spec.key,
            "case_id": case_id,
            "error": error[:2000],
            "failed_at": utc_now(),
        },
    )


def _write_invalid_attempt(
    *,
    output_root: Path,
    spec: ModelSpec,
    case_id: str,
    attempt: int,
    result: ChatResult,
    error: Exception,
) -> None:
    path = (
        output_root
        / spec.key
        / "invalid_attempts"
        / "prediction"
        / f"{case_id}.attempt-{attempt:02d}.json"
    )
    write_json(
        path,
        {
            "schema_version": 1,
            "stage": "prediction",
            "model_key": spec.key,
            "case_id": case_id,
            "validation_attempt": attempt,
            "validation_error": f"{type(error).__name__}: {str(error)[:2000]}",
            "raw_response": result.content,
            "call": CallMetadata.from_result(result).model_dump(
                mode="json",
                exclude_none=True,
            ),
            "failed_at": utc_now(),
        },
    )


__all__ = [
    "AUTHORITY_LABEL_ORDER",
    "DEFAULT_PREDICTION_MAX_TOKENS",
    "MODULE_C_PREDICTION_PROMPT_VERSION",
    "SOURCE_ROLE_ORDER",
    "AuthorityPredictionRecord",
    "LabelingCase",
    "ScoredMemoryPrediction",
    "SourcePrediction",
    "SourcePredictionResponse",
    "artifact_counts",
    "build_prediction_messages",
    "load_labeling_cases",
    "prediction_path",
    "resolve_model_specs",
    "run_predictions",
    "select_labeling_cases",
]
