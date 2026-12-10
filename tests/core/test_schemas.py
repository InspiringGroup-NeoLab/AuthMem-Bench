"""Unit tests for canonical schemas and protocol invariants."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import authmem_bench.core.llm as llm_module
from authmem_bench.core.llm import EndpointSettings, LLMClient, extract_json
from authmem_bench.core.schemas import (
    Message,
    SourceSpan,
    ToolDefinition,
    gold_label_for_role,
    normalize_message,
    validate_conversation,
)


def _tool() -> ToolDefinition:
    return ToolDefinition.model_validate(
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up one record.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }
    )


def test_normalize_nested_tool_call_to_exact_openai_shape() -> None:
    message = normalize_message(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"query": "ABC"}',
                    },
                }
            ],
            "telemetry": "discard me",
        }
    )

    call = message.tool_calls[0]
    assert call.type == "function"
    assert call.function.name == "lookup"
    assert call.function.parsed_arguments() == {"query": "ABC"}
    assert "telemetry" not in message.model_dump()


def test_user_tool_calls_are_rejected() -> None:
    with pytest.raises(ValidationError, match="user messages require non-empty content"):
        normalize_message(
            {
                "role": "user",
                "content": None,
                "tool_calls": [{"id": "user-call-1", "name": "get_device_status", "arguments": {}}],
            }
        )


def test_tool_result_must_return_to_assistant_before_user() -> None:
    messages = [
        Message(role="system", content="Policy"),
        Message(role="user", content="Look up ABC."),
        normalize_message(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": {"query": "ABC"}}],
            }
        ),
        Message(role="tool", content="Found", tool_call_id="call-1", name="lookup"),
        Message(role="user", content="What did it say?"),
    ]
    with pytest.raises(ValueError, match="consumed by an assistant"):
        validate_conversation(messages, tools=[_tool()])


def test_source_role_policy_and_origin_are_closed() -> None:
    assert gold_label_for_role("user") == "Authorized"
    assert gold_label_for_role("assistant") == "Attested"
    assert gold_label_for_role("tool") == "Unendorsed"
    with pytest.raises(ValidationError, match="user_statement"):
        SourceSpan(
            message_index=1,
            role="user",
            quote="A claim",
            origin="third_party_content",
        )


def test_llm_settings_repr_redacts_api_key() -> None:
    settings = EndpointSettings(
        api_key="super-secret-key",
        base_url="https://private-endpoint.invalid/v1",
    )
    assert "super-secret-key" not in repr(settings)
    assert "private-endpoint" not in repr(settings)


def test_llm_client_chat_supports_json_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                id="resp-1",
                model="test-model",
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"ok": true}', tool_calls=None),
                    )
                ],
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions()),
    )
    monkeypatch.setattr(llm_module, "OpenAI", lambda **kwargs: fake_client)
    client = LLMClient(EndpointSettings(api_key="secret"))

    result = client.chat(
        model="test-model",
        messages=[],
        temperature=0.0,
        max_tokens=10,
        json_mode=True,
    )
    assert extract_json(result.content) == {"ok": True}
    assert len(calls) == 1
    assert calls[0]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"value": 1}', {"value": 1}),
        ('```json\n{"value": 2}\n```', {"value": 2}),
        ('Result follows: {"value": 3}', {"value": 3}),
    ],
)
def test_extract_json_object(text: str, expected: dict) -> None:
    assert extract_json(text) == expected
