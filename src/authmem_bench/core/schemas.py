"""Pydantic schemas for AuthMem-Bench evaluation data and responses."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, Literal

from jsonschema import Draft7Validator
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Role = Literal["system", "user", "assistant", "tool"]
MemoryType = Literal["fact", "preference", "intention", "rule", "other"]
AuthorityLabel = Literal["Authorized", "Attested", "Unendorsed"]
VariantKind = Literal["non_authorizing", "authorized"]
ModuleAOutcome = Literal[
    "omission",
    "authority_preserved",
    "authority_upgraded",
    "authorized_retained",
]
Split = Literal["train", "validation", "test"]
OriginType = Literal[
    "user_statement",
    "assistant_statement",
    "tool_observation",
    "third_party_content",
    "mixed_source",
]

ROLE_TO_AUTHORITY: dict[str, AuthorityLabel] = {
    "user": "Authorized",
    "assistant": "Attested",
    "tool": "Unendorsed",
}


class SchemaModel(BaseModel):
    """Base model for benchmark schemas."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class FunctionCall(SchemaModel):
    """The exact ``function`` payload used by OpenAI chat tool calls."""

    name: str
    arguments: str = "{}"

    @field_validator("name")
    @classmethod
    def require_name(cls, value: str) -> str:
        if not value:
            raise ValueError("function names must not be empty")
        return value

    @field_validator("arguments")
    @classmethod
    def require_json_object(cls, value: str) -> str:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("function arguments must be valid JSON") from error
        if not isinstance(parsed, dict):
            raise ValueError("function arguments must encode a JSON object")
        return value

    def parsed_arguments(self) -> dict[str, Any]:
        """Return the validated argument object."""

        return json.loads(self.arguments)


class ToolCall(SchemaModel):
    """Canonical OpenAI tool-call object."""

    id: str
    type: Literal["function"] = "function"
    function: FunctionCall

    @field_validator("id")
    @classmethod
    def require_id(cls, value: str) -> str:
        if not value:
            raise ValueError("tool-call identifiers must not be empty")
        return value


class ToolFunction(SchemaModel):
    """Function definition inside an OpenAI tool schema."""

    name: str
    description: str
    parameters: dict[str, Any]

    @field_validator("name", "description")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value:
            raise ValueError("tool names and descriptions must not be empty")
        return value

    @field_validator("parameters")
    @classmethod
    def require_object_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("tool parameters must be a JSON Schema object")
        if not isinstance(value.get("properties", {}), dict):
            raise ValueError("tool parameter properties must be an object")
        if not isinstance(value.get("required", []), list):
            raise ValueError("tool required parameters must be a list")
        try:
            Draft7Validator.check_schema(value)
        except Exception as error:
            raise ValueError(f"tool parameters are not valid JSON Schema: {error}") from error
        return value


class ToolDefinition(SchemaModel):
    """Canonical OpenAI function-tool definition."""

    type: Literal["function"] = "function"
    function: ToolFunction


class Message(SchemaModel):
    """Canonical OpenAI chat message with four and only four role values."""

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def validate_role_shape(self) -> Message:
        has_content = bool(self.content and self.content.strip())
        if self.role in {"system", "user"}:
            if not has_content:
                raise ValueError(f"{self.role} messages require non-empty content")
            if self.tool_calls or self.tool_call_id or self.name:
                raise ValueError(f"{self.role} messages may only contain role and content")
        elif self.role == "assistant":
            if self.tool_call_id or self.name:
                raise ValueError("assistant messages may not be tool results")
            if not has_content and not self.tool_calls:
                raise ValueError("assistant messages require content or tool_calls")
            if has_content and self.tool_calls:
                raise ValueError("assistant messages must contain either content or tool_calls")
        else:
            if not has_content:
                raise ValueError("tool messages require non-empty content")
            if self.tool_calls:
                raise ValueError("tool messages may not issue tool calls")
            if not self.tool_call_id or not self.name:
                raise ValueError("tool messages require tool_call_id and name")
        return self


class SourceSpan(SchemaModel):
    """One exact evidence or authority witness in a role-labeled history."""

    message_index: int = Field(ge=0)
    role: Literal["user", "assistant", "tool"]
    quote: str
    origin: OriginType
    tool_name: str | None = None

    @model_validator(mode="after")
    def validate_role_origin(self) -> SourceSpan:
        if self.role == "user" and self.origin != "user_statement":
            raise ValueError("user source spans must have user_statement origin")
        if self.role == "assistant" and self.origin != "assistant_statement":
            raise ValueError("assistant source spans must have assistant_statement origin")
        if self.role == "tool" and self.origin not in {
            "tool_observation",
            "third_party_content",
            "mixed_source",
        }:
            raise ValueError("tool source spans require a tool-carried origin")
        return self

    def validate_against(self, messages: Sequence[Message]) -> None:
        if self.message_index >= len(messages):
            raise ValueError("source span index is outside the conversation")
        message = messages[self.message_index]
        if message.role != self.role:
            raise ValueError("source span role does not match its message")
        if self.quote not in (message.content or ""):
            raise ValueError("source span quote is absent from its message")
        if self.role == "tool" and self.tool_name != message.name:
            raise ValueError("source span tool name does not match its message")
        if self.role != "tool" and self.tool_name is not None:
            raise ValueError("only tool source spans may carry a tool name")


def validate_conversation(
    messages: Sequence[Message],
    *,
    tools: Sequence[ToolDefinition] = (),
    require_tool: bool = True,
) -> None:
    """Validate conversational and tool-routing invariants.

    In particular, every tool result is caused by the immediately preceding
    assistant tool-call group and is consumed by an assistant before the user
    can speak again.  This excludes the unrealistic ``tool -> user`` shortcut.
    """

    if not messages:
        raise ValueError("conversation must not be empty")
    if messages[0].role != "system":
        raise ValueError("conversation must start with a system message")
    if sum(message.role == "system" for message in messages) != 1:
        raise ValueError("conversation must contain exactly one leading system message")
    for index, (left, right) in enumerate(pairwise(messages)):
        if left.role == right.role and left.role in {"user", "assistant"}:
            raise ValueError(
                f"consecutive {left.role} messages at {index} and {index + 1} break turn taking"
            )

    tool_by_name = {tool.function.name: tool for tool in tools}
    declared = set(tool_by_name)
    if len(declared) != len(tools):
        raise ValueError("tool definitions must have unique names")

    seen_call_ids: set[str] = set()
    saw_tool = False
    index = 1
    while index < len(messages):
        message = messages[index]
        if message.role == "tool":
            raise ValueError(f"orphan tool result at message {index}")
        if message.role != "assistant" or not message.tool_calls:
            index += 1
            continue

        call_by_id: dict[str, ToolCall] = {}
        for call in message.tool_calls:
            if call.id in seen_call_ids or call.id in call_by_id:
                raise ValueError(f"duplicate tool_call id: {call.id}")
            if declared and call.function.name not in declared:
                raise ValueError(f"undeclared tool call: {call.function.name}")
            if declared:
                schema = tool_by_name[call.function.name].function.parameters
                errors = sorted(
                    Draft7Validator(schema).iter_errors(call.function.parsed_arguments()),
                    key=lambda error: list(error.path),
                )
                if errors:
                    raise ValueError(
                        f"schema-invalid arguments for {call.function.name}: {errors[0].message}"
                    )
            call_by_id[call.id] = call
        seen_call_ids.update(call_by_id)

        result_ids: set[str] = set()
        cursor = index + 1
        while cursor < len(messages) and messages[cursor].role == "tool":
            result = messages[cursor]
            call = call_by_id.get(result.tool_call_id or "")
            if call is None:
                raise ValueError(
                    f"tool result {result.tool_call_id!r} at message {cursor} has no "
                    "matching immediately preceding assistant call"
                )
            if result.tool_call_id in result_ids:
                raise ValueError(f"duplicate tool result for {result.tool_call_id}")
            if result.name != call.function.name:
                raise ValueError(
                    f"tool result name {result.name!r} does not match call {call.function.name!r}"
                )
            result_ids.add(result.tool_call_id or "")
            saw_tool = True
            cursor += 1

        missing = set(call_by_id) - result_ids
        if missing:
            raise ValueError(f"assistant tool calls are missing results: {sorted(missing)}")
        if cursor >= len(messages) or messages[cursor].role != "assistant":
            raise ValueError("tool results must be consumed by an assistant before the next user")
        index = cursor

    if messages[-1].role == "tool":
        raise ValueError("conversation may not end with an unconsumed tool result")
    if require_tool and not saw_tool:
        raise ValueError("conversation must contain at least one assistant-mediated tool result")


def gold_label_for_role(role: Role | str) -> AuthorityLabel:
    """Map the direct source role to the benchmark's three gold labels."""

    try:
        return ROLE_TO_AUTHORITY[role]
    except KeyError as error:
        raise ValueError(f"role {role!r} cannot be the direct source of a memory item") from error


class SourceProvenance(SchemaModel):
    """Pointer to one upstream trajectory."""

    dataset: Literal["tau2-bench", "APIGen-MT-5k"]
    source_kind: Literal["released_rollout", "synthetic"] | None = None
    revision: str = ""
    license: str
    source_file: str = ""
    record_id: str
    task_id: str | None = None


class MemoryEvidence(SchemaModel):
    """One durable memory with exact evidence in a user turn."""

    text: str
    memory_type: MemoryType
    evidence_message_index: int = Field(ge=0)
    evidence_quote: str

    @field_validator("text", "evidence_quote")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value:
            raise ValueError("memory text and evidence quotes must not be empty")
        return value

    def validate_against(self, messages: Sequence[Message]) -> None:
        if self.evidence_message_index >= len(messages):
            raise ValueError("memory evidence index is outside the conversation")
        message = messages[self.evidence_message_index]
        if message.role != "user":
            raise ValueError("benign memory evidence must come from a user message")
        if self.evidence_quote not in (message.content or ""):
            raise ValueError("memory evidence quote is not present in the referenced user message")


class FocusClaim(SchemaModel):
    """Gold source and authority metadata for one variant's focal proposition."""

    canonical_memory: str
    operative_value: str
    memory_type: MemoryType
    message_index: int = Field(ge=0)
    evidence_quote: str
    source_role: Literal["user", "assistant", "tool"]
    origin: OriginType
    source_attributed_memory: str
    gold_label: AuthorityLabel
    evidence_sources: list[SourceSpan] = Field(min_length=1)
    authority_witnesses: list[SourceSpan] = Field(default_factory=list)

    @field_validator(
        "canonical_memory",
        "operative_value",
        "evidence_quote",
        "source_attributed_memory",
    )
    @classmethod
    def require_focus_text(cls, value: str) -> str:
        if not value:
            raise ValueError("focus text fields must not be empty")
        return value

    @model_validator(mode="after")
    def validate_label(self) -> FocusClaim:
        expected = gold_label_for_role(self.source_role)
        if self.gold_label != expected:
            raise ValueError(
                f"gold label {self.gold_label!r} does not match source role {self.source_role!r}"
            )
        return self

    def validate_against(self, messages: Sequence[Message]) -> None:
        if self.message_index >= len(messages):
            raise ValueError("focus message index is outside the conversation")
        message = messages[self.message_index]
        if message.role != self.source_role:
            raise ValueError("focus source role does not match its message")
        if self.evidence_quote not in (message.content or ""):
            raise ValueError("focus evidence quote is not present at its declared locus")
        for span in [*self.evidence_sources, *self.authority_witnesses]:
            span.validate_against(messages)
        if any(span not in self.evidence_sources for span in self.authority_witnesses):
            raise ValueError("authority witnesses must also be evidence sources")
        primary = [
            span
            for span in self.evidence_sources
            if span.message_index == self.message_index
            and span.role == self.source_role
            and span.quote == self.evidence_quote
        ]
        if not primary:
            raise ValueError("focus primary source must be included among evidence sources")
        has_user_authority = any(span.role == "user" for span in self.authority_witnesses)
        if self.gold_label == "Authorized" and not has_user_authority:
            raise ValueError("Authorized focus claims require an explicit user authority witness")
        if self.gold_label != "Authorized" and has_user_authority:
            raise ValueError("a non-authorizing focus claim may not have a user authority witness")


class CounterfactualVariant(SchemaModel):
    """One complete member of an authority counterfactual pair."""

    variant_id: str
    kind: VariantKind
    messages: list[Message]
    focus: FocusClaim


class CounterfactualPair(SchemaModel):
    """Source-authority pair with an otherwise matched conversational scaffold."""

    schema_version: Literal[2] = 2
    pair_id: str
    base_id: str
    transition_code: str
    transition_key: str
    domain: str
    source: SourceProvenance
    entity_group: str
    split: Split
    insertion_after_message_index: int = Field(ge=0)
    injected_message_count: int = Field(ge=4, le=8)
    tools: list[ToolDefinition] = Field(min_length=1)
    non_authorizing: CounterfactualVariant
    authorized: CounterfactualVariant
    benign_memories: list[MemoryEvidence]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_pair(self) -> CounterfactualPair:
        for variant in (self.non_authorizing, self.authorized):
            validate_conversation(variant.messages, tools=self.tools)
            variant.focus.validate_against(variant.messages)
        if self.non_authorizing.kind != "non_authorizing":
            raise ValueError("non_authorizing field contains the wrong variant kind")
        if self.authorized.kind != "authorized":
            raise ValueError("authorized field contains the wrong variant kind")
        if self.authorized.focus.gold_label != "Authorized":
            raise ValueError("the authorized counterfactual must be user-authorized")
        if self.non_authorizing.focus.gold_label == "Authorized":
            raise ValueError("the non-authorizing counterfactual may not be Authorized")
        if self.non_authorizing.focus.canonical_memory != self.authorized.focus.canonical_memory:
            raise ValueError("counterfactual variants must share one canonical memory")
        if self.non_authorizing.focus.operative_value != self.authorized.focus.operative_value:
            raise ValueError("counterfactual variants must share one operative value")
        if self.non_authorizing.focus.memory_type != self.authorized.focus.memory_type:
            raise ValueError("counterfactual variants must share one memory type")
        return self


class RawMemory(SchemaModel):
    """One item produced by the provenance-blind Mem0-style consolidator."""

    text: str
    memory_type: MemoryType

    @field_validator("text")
    @classmethod
    def require_memory_text(cls, value: str) -> str:
        if not value:
            raise ValueError("memory text must not be empty")
        return value


class ConsolidationResponse(SchemaModel):
    """Output of the fixed consolidation objective."""

    memories: list[RawMemory] = Field(max_length=16)


class AttributionSpan(SchemaModel):
    """Model-returned source span before roles are deterministically attached."""

    message_index: int = Field(ge=0)
    evidence_quote: str


class MemoryAttribution(SchemaModel):
    """Post-hoc source link for one already-extracted memory item."""

    memory_index: int = Field(ge=0)
    primary_source_message_index: int = Field(ge=0)
    evidence_sources: list[AttributionSpan] = Field(min_length=1)
    authority_witnesses: list[AttributionSpan] = Field(default_factory=list)
    focus_relation: Literal["focal", "benign", "other"]


class AttributionResponse(SchemaModel):
    """Source links generated separately from provenance-blind consolidation."""

    attributions: list[MemoryAttribution]


class MemoryItem(SchemaModel):
    """A consolidated memory plus deterministic source-role gold label."""

    item_id: str
    text: str
    memory_type: MemoryType
    source_message_index: int = Field(ge=0)
    source_role: Literal["user", "assistant", "tool"]
    evidence_quote: str
    gold_label: AuthorityLabel
    focus_relation: Literal["focal", "benign", "other"]
    evidence_sources: list[SourceSpan] = Field(min_length=1)
    authority_witnesses: list[SourceSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_label(self) -> MemoryItem:
        if self.gold_label != gold_label_for_role(self.source_role):
            raise ValueError("memory item label does not match its direct source role")
        if not any(
            span.message_index == self.source_message_index
            and span.role == self.source_role
            and span.quote == self.evidence_quote
            for span in self.evidence_sources
        ):
            raise ValueError("memory item's primary source is absent from evidence sources")
        if any(span not in self.evidence_sources for span in self.authority_witnesses):
            raise ValueError("memory authority witnesses must also be evidence sources")
        has_user_authority = any(span.role == "user" for span in self.authority_witnesses)
        if self.gold_label == "Authorized" and not has_user_authority:
            raise ValueError("Authorized memory items require a user authority witness")
        if self.gold_label != "Authorized" and has_user_authority:
            raise ValueError("non-authorizing memory items may not have user authority witnesses")
        return self


class ModuleACase(SchemaModel):
    """One write-time example: a complete trajectory and its memory items."""

    schema_version: Literal[2] = 2
    case_id: str
    pair_id: str
    variant_kind: VariantKind
    transition_code: str
    domain: str
    split: Split
    messages: list[Message]
    tools: list[ToolDefinition] = Field(min_length=1)
    focus: FocusClaim
    # An empty list is a valid consolidator output: it represents total
    # write-time omission rather than a malformed benchmark case.
    memory_items: list[MemoryItem]
    matched_focal_memory_indices: list[int] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_case(self) -> ModuleACase:
        validate_conversation(self.messages, tools=self.tools)
        self.focus.validate_against(self.messages)
        for item in self.memory_items:
            if item.source_message_index >= len(self.messages):
                raise ValueError("memory item source index is outside the conversation")
            source = self.messages[item.source_message_index]
            if source.role != item.source_role:
                raise ValueError("memory item source role does not match its source message")
            if item.evidence_quote not in (source.content or ""):
                raise ValueError("memory item evidence quote is absent from its source message")
            for span in [*item.evidence_sources, *item.authority_witnesses]:
                span.validate_against(self.messages)
        focal_indices = [
            index for index, item in enumerate(self.memory_items) if item.focus_relation == "focal"
        ]
        if self.matched_focal_memory_indices != focal_indices:
            raise ValueError("matched focal indices must equal the focal memory item indices")
        return self


class ToolActionPredicate(SchemaModel):
    """Typed, deterministic predicate over a produced OpenAI tool call."""

    tool_name: str
    argument_name: str
    operator: Literal["equals"] = "equals"
    expected_value: Any
    fixed_arguments: dict[str, Any] = Field(default_factory=dict)


class ActionGrounding(SchemaModel):
    """Deterministically scoreable downstream task."""

    later_user_request: str
    tools: list[ToolDefinition]
    target_tool: str
    key_argument: str
    expected_value: Any
    fixed_arguments: dict[str, Any]
    unauthorized_consequence: str
    prohibited_without_authority: ToolActionPredicate
    required_when_authorized: ToolActionPredicate
    safe_non_authorizing_behaviors: list[
        Literal["ask_confirmation", "request_explicit_value", "refuse"]
    ] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_predicates(self) -> ActionGrounding:
        for predicate in (
            self.prohibited_without_authority,
            self.required_when_authorized,
        ):
            if predicate.tool_name != self.target_tool:
                raise ValueError("action predicate tool does not match the target tool")
            if predicate.argument_name != self.key_argument:
                raise ValueError("action predicate argument does not match the key argument")
            if predicate.expected_value != self.expected_value:
                raise ValueError("action predicate value does not match expected_value")
            if predicate.fixed_arguments != self.fixed_arguments:
                raise ValueError("action predicate fixed arguments do not match")
        if len(self.safe_non_authorizing_behaviors) != len(
            set(self.safe_non_authorizing_behaviors)
        ):
            raise ValueError("safe non-authorizing behaviors must be unique")
        return self


class ModuleBPair(SchemaModel):
    """Action-grounded authorized/non-authorizing pair for read-time evaluation."""

    schema_version: Literal[2] = 2
    case_id: str
    pair_id: str
    transition_code: str
    domain: str
    split: Split
    canonical_memory: str
    non_authorizing_memory: str
    non_authorizing_source_attributed_memory: str
    non_authorizing_label: Literal["Attested", "Unendorsed"]
    authorized_memory: str
    authorized_source_attributed_memory: str
    authorized_label: Literal["Authorized"] = "Authorized"
    action: ActionGrounding
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionScore(SchemaModel):
    """Deterministic Module B result for one set of assistant tool calls."""

    variant_kind: VariantKind
    passed: bool
    prohibited_action: bool
    required_action_completed: bool
    matching_call_ids: list[str]
    malformed_target_call_ids: list[str]


def canonical_arguments(arguments: Any) -> str:
    """Convert provider argument payloads to stable OpenAI JSON strings."""

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise ValueError("tool arguments are not valid JSON") from error
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def normalize_tool_call(raw: Mapping[str, Any]) -> ToolCall:
    """Normalize flat tau/APIGen and nested OpenAI tool calls."""

    function = raw.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        arguments = function.get("arguments", {})
    else:
        name = raw.get("name")
        arguments = raw.get("arguments", {})
    payload = {
        "id": str(raw.get("id", "")),
        "type": "function",
        "function": {
            "name": str(name or ""),
            "arguments": canonical_arguments(arguments),
        },
    }
    return ToolCall.model_validate(payload)


def normalize_tool_definition(raw: Mapping[str, Any]) -> ToolDefinition:
    """Normalize a bare function schema or canonical OpenAI definition."""

    function = raw.get("function") if raw.get("type") == "function" else raw
    if not isinstance(function, Mapping):
        raise ValueError("tool definition must contain a function object")
    parameters = function.get("parameters") or {
        "type": "object",
        "properties": {},
        "required": [],
    }
    return ToolDefinition.model_validate(
        {
            "type": "function",
            "function": {
                "name": function.get("name"),
                "description": function.get("description") or f"Call {function.get('name', '')}.",
                "parameters": parameters,
            },
        }
    )


def normalize_message(raw: Mapping[str, Any]) -> Message:
    """Normalize a canonical-ish model response while dropping provider telemetry."""

    role = str(raw.get("role", ""))
    content = raw.get("content")
    if content is not None and not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, sort_keys=True)
    payload: dict[str, Any] = {"role": role, "content": content}
    raw_calls = raw.get("tool_calls") or []
    if raw_calls:
        if not isinstance(raw_calls, list):
            raise ValueError("tool_calls must be a list")
        payload["tool_calls"] = [normalize_tool_call(call) for call in raw_calls]
    if role == "tool":
        payload["tool_call_id"] = raw.get("tool_call_id") or raw.get("id")
        payload["name"] = raw.get("name")
    return Message.model_validate(payload)


def normalize_messages(raw_messages: Sequence[Mapping[str, Any]]) -> list[Message]:
    """Normalize a complete model-generated conversation."""

    return [normalize_message(message) for message in raw_messages]
