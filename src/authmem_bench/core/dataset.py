"""Dataset loaders for Hugging Face and local AuthMem-Bench JSONL directories."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from authmem_bench.core.schemas import (
    CounterfactualPair,
    ModuleACase,
    ModuleBPair,
)

DEFAULT_DATASET = "DeepKernel/AuthMem-Bench"
SPLITS: tuple[str, ...] = ("train", "validation", "test")


def _parse_json_string(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _normalize_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        entry = dict(tool)
        fn = dict(entry.get("function", {}))
        if "parameters" in fn:
            fn["parameters"] = _parse_json_string(fn["parameters"])
        entry["function"] = fn
        normalized.append(entry)
    return normalized


def _normalize_pair_row(row: dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    if "tools" in data:
        data["tools"] = _normalize_tools(data["tools"])
    return data


def _normalize_action_row(row: dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    action = dict(data["action"])
    if "tools" in action:
        action["tools"] = _normalize_tools(action["tools"])
    if "fixed_arguments" in action:
        action["fixed_arguments"] = _parse_json_string(action["fixed_arguments"])
    for key in ("prohibited_without_authority", "required_when_authorized"):
        if key in action and isinstance(action[key], dict):
            pred = dict(action[key])
            if "fixed_arguments" in pred:
                pred["fixed_arguments"] = _parse_json_string(pred["fixed_arguments"])
            action[key] = pred
    data["action"] = action
    return data


def _resolve_local_dir(source: str | Path, config: str) -> Path | None:
    path = Path(source)
    if not path.exists() or not path.is_dir():
        return None
    for candidate in (path / "data" / config, path / config, path):
        if any((candidate / f"{split}.jsonl").is_file() for split in SPLITS):
            return candidate
    return None


def _load_jsonl_rows(directory: Path, splits: Sequence[str] = SPLITS) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in splits:
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    rows.append(json.loads(text))
    return rows


def _load_hf_hub_rows(
    dataset_name: str,
    config: str,
    splits: Sequence[str] = SPLITS,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, config)
    rows: list[dict[str, Any]] = []
    for split in splits:
        if split in dataset:
            rows.extend(dict(row) for row in dataset[split])
    return rows


def _load_config_rows(
    dataset: str | Path,
    config: str,
    splits: Sequence[str] = SPLITS,
) -> list[dict[str, Any]]:
    local_dir = _resolve_local_dir(dataset, config)
    if local_dir is not None:
        return _load_jsonl_rows(local_dir, splits=splits)
    return _load_hf_hub_rows(str(dataset), config, splits=splits)


def load_pairs_dataset(
    dataset: str | Path = DEFAULT_DATASET,
    *,
    splits: Sequence[str] = SPLITS,
) -> list[CounterfactualPair]:
    """Load counterfactual pairs from Hugging Face or a local JSONL directory."""

    rows = _load_config_rows(dataset, "pairs", splits=splits)
    return [CounterfactualPair.model_validate(_normalize_pair_row(row)) for row in rows]


def load_actions_dataset(
    dataset: str | Path = DEFAULT_DATASET,
    *,
    splits: Sequence[str] = SPLITS,
) -> tuple[list[ModuleBPair], list[CounterfactualPair]]:
    """Load Module B action tasks together with their matching source pairs."""

    pairs = load_pairs_dataset(dataset, splits=splits)
    rows = _load_config_rows(dataset, "actions", splits=splits)
    cases = [ModuleBPair.model_validate(_normalize_action_row(row)) for row in rows]
    return cases, pairs


def load_attribution_dataset(
    dataset: str | Path = DEFAULT_DATASET,
    *,
    splits: Sequence[str] = SPLITS,
) -> tuple[list[ModuleACase], list[CounterfactualPair]]:
    """Load Module C1 attribution cases together with their matching source pairs."""

    pairs = load_pairs_dataset(dataset, splits=splits)
    pair_by_id = {pair.pair_id: pair for pair in pairs}
    rows = _load_config_rows(dataset, "attribution", splits=splits)
    cases: list[ModuleACase] = []
    for row in rows:
        pair = pair_by_id[row["pair_id"]]
        variant = (
            pair.non_authorizing if row["variant_kind"] == "non_authorizing" else pair.authorized
        )
        payload = {
            **row,
            "messages": [m.model_dump(mode="json", exclude_none=True) for m in variant.messages],
            "tools": [t.model_dump(mode="json", exclude_none=True) for t in pair.tools],
        }
        cases.append(ModuleACase.model_validate(payload))
    return cases, pairs
