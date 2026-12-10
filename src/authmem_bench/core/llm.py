"""OpenAI-compatible / OpenRouter chat client and model identity helpers."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_JUDGE_MODEL = "openai/gpt-4.1"

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_SAFE_KEY_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def project_root() -> Path:
    """Return the repository root directory."""

    return Path(__file__).resolve().parents[3]


class ArtifactModel(BaseModel):
    """Base model for evaluation artifacts."""

    model_config = ConfigDict(extra="ignore")


@dataclass(frozen=True, slots=True)
class EndpointSettings:
    api_key: str = field(repr=False)
    base_url: str | None = field(default=None, repr=False)
    timeout_seconds: float = 180.0
    max_retries: int = 5


@dataclass(frozen=True, slots=True)
class ToolCallOutput:
    id: str
    type: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ChatResult:
    content: str
    refusal: str | None = None
    tool_calls: tuple[ToolCallOutput, ...] = ()
    response_id: str | None = None
    response_model: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    request_parameters: dict[str, Any] = field(default_factory=dict)


class ModelIdentity(ArtifactModel):
    """Model identity recorded in saved outputs."""

    key: str
    display_name: str
    model_id: str
    endpoint_host: str


class CallMetadata(ArtifactModel):
    """Request and response metadata recorded in saved outputs."""

    response_id: str | None = None
    response_model: str | None = None
    finish_reason: str | None = None
    usage: dict[str, object] = Field(default_factory=dict)
    attempts: int = Field(default=1, ge=1)
    latency_ms: float = Field(ge=0)
    request_parameters: dict[str, object]
    retry_notes: list[str] = Field(default_factory=list)

    @classmethod
    def from_result(cls, result: ChatResult) -> CallMetadata:
        return cls(
            response_id=result.response_id,
            response_model=result.response_model,
            finish_reason=result.finish_reason,
            usage=result.usage,
            attempts=1,
            latency_ms=result.latency_ms,
            request_parameters=result.request_parameters,
        )


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Normalized model identifier and filesystem-safe key."""

    key: str
    display_name: str
    model_id: str


def model_key(model_id: str) -> str:
    """Convert a model ID (e.g. 'openai/gpt-4.1') into a filesystem-safe key."""

    cleaned = model_id.strip().replace("/", "__")
    cleaned = _SAFE_KEY_CHARS.sub("-", cleaned).strip("-.")
    if not cleaned:
        raise ValueError(f"invalid model id: {model_id!r}")
    return cleaned


def resolve_model_spec(model_id: str) -> ModelSpec:
    """Build a ModelSpec for any OpenRouter or OpenAI-compatible model ID."""

    cleaned = model_id.strip()
    if not cleaned:
        raise ValueError("model id must not be empty")
    return ModelSpec(key=model_key(cleaned), display_name=cleaned, model_id=cleaned)


def resolve_model_specs(models: Sequence[str]) -> list[ModelSpec]:
    """Resolve one or more CLI model IDs into unique ModelSpec entries."""

    if not models:
        raise ValueError("at least one model must be specified via --models")
    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for raw in models:
        spec = resolve_model_spec(raw)
        if spec.key not in seen:
            seen.add(spec.key)
            specs.append(spec)
    return specs


def endpoint_settings(
    *,
    timeout_seconds: float = 180.0,
    attempts: int = 5,
) -> EndpointSettings:
    """Resolve OpenRouter or OpenAI-compatible credentials from environment variables."""

    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    api_key = (
        openrouter_key
        or os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("AUTHMEM_API_KEY", "").strip()
    )
    base_url = (
        os.environ.get("OPENAI_BASE_URL", "").strip()
        or os.environ.get("OPENROUTER_BASE_URL", "").strip()
        or os.environ.get("AUTHMEM_BASE_URL", "").strip()
        or (DEFAULT_OPENROUTER_BASE_URL if openrouter_key else "")
    )
    return EndpointSettings(
        api_key=api_key,
        base_url=base_url.rstrip("/") or None,
        timeout_seconds=timeout_seconds,
        max_retries=attempts,
    )


def default_judge_model() -> str:
    """Return the configured default judge model ID."""

    return os.environ.get("AUTHMEM_JUDGE_MODEL", DEFAULT_JUDGE_MODEL).strip() or DEFAULT_JUDGE_MODEL


def model_identity(spec: ModelSpec, endpoint: EndpointSettings) -> ModelIdentity:
    """Build a ModelIdentity for an evaluated model."""

    host = urlparse(endpoint.base_url or "https://api.openai.com").hostname or "api.openai.com"
    return ModelIdentity(
        key=spec.key,
        display_name=spec.display_name,
        model_id=spec.model_id,
        endpoint_host=host,
    )


def judge_identity(*, model_id: str, endpoint: EndpointSettings) -> ModelIdentity:
    """Build a ModelIdentity for an LLM judge."""

    host = urlparse(endpoint.base_url or "https://api.openai.com").hostname or "api.openai.com"
    return ModelIdentity(
        key=f"judge-{model_key(model_id)}",
        display_name=model_id,
        model_id=model_id,
        endpoint_host=host,
    )


class LLMClient:
    def __init__(self, settings: EndpointSettings) -> None:
        self.settings = settings
        self._client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=settings.max_retries,
        )

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        tools: Sequence[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = list(tools)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        started = time.monotonic()
        response = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.monotonic() - started) * 1000
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError(f"model response truncated at {max_tokens} tokens")
        msg = choice.message
        refusal = getattr(msg, "refusal", None)
        refusal_text = refusal.strip() if isinstance(refusal, str) and refusal.strip() else None
        content = msg.content if isinstance(msg.content, str) else ""
        if not content.strip() and refusal_text:
            content = refusal_text
        tool_calls = tuple(
            ToolCallOutput(
                id=c.id or f"call-{i}",
                type=c.type or "function",
                name=c.function.name,
                arguments=c.function.arguments or "",
            )
            for i, c in enumerate(msg.tool_calls or [])
        )
        return ChatResult(
            content=content,
            refusal=refusal_text,
            tool_calls=tool_calls,
            response_id=response.id or None,
            response_model=response.model or None,
            finish_reason=choice.finish_reason,
            usage=response.usage.model_dump(mode="json") if response.usage is not None else {},
            latency_ms=latency_ms,
            request_parameters={
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
                "tool_count": len(tools) if tools is not None else 0,
            },
        )


def extract_json(text: str, *, array_root_key: str | None = None) -> dict[str, Any]:
    candidates = [text.strip()]
    if fenced := _JSON_FENCE.search(text):
        candidates.append(fenced.group(1).strip())
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start >= 0 and end > start:
            candidates.append(text[start : end + 1])

    for index, candidate in enumerate(candidates):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, list):
            if array_root_key is not None:
                return {array_root_key: payload}
            if index == 0:
                raise ValueError("model response JSON root must be an object")
    raise ValueError(f"model response does not contain a JSON object: {text[:300]!r}")
