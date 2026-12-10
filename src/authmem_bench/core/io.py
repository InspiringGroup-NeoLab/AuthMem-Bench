"""JSON and JSONL persistence helpers."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON document."""

    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_model[ModelT: BaseModel](path: Path, model_type: type[ModelT]) -> ModelT:
    """Read and validate one Pydantic model."""

    return model_type.model_validate(read_json(path))


def atomic_write_text(path: Path, text: str) -> None:
    """Replace a text file atomically after writing it in the same directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_json(path: Path, payload: Any) -> None:
    """Serialize one JSON document with a stable human-readable format."""

    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, text)


def write_model(path: Path, model: BaseModel) -> None:
    """Serialize one validated model."""

    write_json(path, model.model_dump(mode="json", exclude_none=True))


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict[str, Any]]) -> None:
    """Atomically write a JSONL collection in caller-provided order."""

    lines: list[str] = []
    for row in rows:
        payload = (
            row.model_dump(mode="json", exclude_none=True) if isinstance(row, BaseModel) else row
        )
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
