"""Pydantic models for workflow and step definitions."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    field_validator,
    model_validator,
)

from agentloom.config import default_model
from agentloom.contracts.stable import Attachment as Attachment
from agentloom.contracts.stable import Message as Message
from agentloom.contracts.stable import ToolDefinition as ToolDefinition
from agentloom.resilience.retry import DEFAULT_RETRYABLE_STATUS_CODES


class StepType(StrEnum):
    """Supported step types."""

    LLM_CALL = "llm_call"
    TOOL = "tool"
    ROUTER = "router"
    SUBWORKFLOW = "subworkflow"
    APPROVAL_GATE = "approval_gate"
    EMBED = "embed"
    AGENT = "agent"


class RetryConfig(BaseModel):
    """Retry configuration for a step.

    ``retryable_status_codes`` controls whether a provider exception
    (anything exposing a ``status_code`` attribute, including
    ``ProviderError`` / ``RateLimitError`` / ``httpx.HTTPStatusError``)
    triggers a retry. Exceptions without a status code are retried by
    default — they're typically transient network errors. A 4xx client
    error not in this list (400/401/403/404) is **not** retried, which
    avoids burning the retry budget on permanent failures.

    Without ``max_retries``, a step takes its workflow's ``config.max_retries``.
    """

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=3, ge=0)
    backoff_base: float = 2.0
    backoff_max: float = 60.0
    jitter: bool = True
    retryable_status_codes: list[int] = Field(
        default_factory=lambda: list(DEFAULT_RETRYABLE_STATUS_CODES)
    )


class Condition(BaseModel):
    """A routing condition: expression + target step."""

    model_config = ConfigDict(extra="forbid")

    expression: str
    target: str


class WebhookConfig(BaseModel):
    """Webhook notification config for approval gates."""

    model_config = ConfigDict(extra="forbid")

    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    body_template: str | None = None
    # Base URL of a callback server: the default body then links to approve and reject the run
    callback_base_url: str = ""
    timeout: float = 30.0


class ThinkingConfig(BaseModel):
    """Reasoning / thinking configuration for a step.

    Activates provider-side reasoning from YAML so a workflow author doesn't
    have to drop into Python kwargs. The same config is translated per
    provider:

    - **OpenAI o-series and GPT-5** — reasoning is implicit in the model name;
      ``level`` is sent as ``reasoning_effort``, the rest is ignored.
    - **Anthropic** — sends ``thinking: {type: "adaptive"}`` to Claude 4.6
      and later, with ``display`` from ``capture_reasoning``; earlier models
      (see ``takes_thinking_budget``) get ``{type: "enabled", budget_tokens}``.
    - **Google Gemini 2.5+** — sends ``generationConfig.thinkingConfig``
      with ``thinkingBudget`` (from ``budget_tokens``), ``thinkingLevel``
      (from ``level``), ``includeThoughts`` (from ``capture_reasoning``).
    - **Ollama 0.9+** — sends top-level ``think: <level>`` if ``level`` is
      set, else ``think: true``.

    ``capture_reasoning`` controls whether the chain-of-thought trace is
    exposed via ``ProviderResponse.reasoning_content``. Honoured by all
    providers that surface a trace: Anthropic drops ``type="thinking"``
    blocks when set to ``False``; Gemini omits ``includeThoughts`` from
    the request so the server never sends thought summaries; Ollama
    drops ``message.thinking`` and inline ``<think>...</think>`` tags
    (the visible answer is still cleaned up). OpenAI keeps the trace
    server-side regardless, so the field has no effect there. With it on,
    an ``llm_call`` step keeps the trace in ``StepResult.reasoning_content``.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    budget_tokens: int | None = None
    level: Literal["low", "medium", "high"] | None = None
    capture_reasoning: bool = True


# Claude models before 4.6, which refuse adaptive thinking and take a budget instead
_THINKING_BUDGET_MODELS = (
    "claude-3",
    "claude-haiku-3",
    "claude-haiku-4-5",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-2025",
    "claude-opus-4-5",
    "claude-opus-4@",
    "claude-sonnet-4-0",
    "claude-sonnet-4-2025",
    "claude-sonnet-4-5",
    "claude-sonnet-4@",
)


def takes_thinking_budget(model: str) -> bool:
    """Whether a Claude model thinks against ``budget_tokens`` rather than adaptively."""
    return any(fragment in model for fragment in _THINKING_BUDGET_MODELS)


class Conversation(BaseModel):
    """A typed multi-turn conversation stored in workflow state.

    Workflows reference a conversation by dotted state path
    (``conversation: state.chat``) on an ``llm_call`` step. The step
    loads the messages, calls the provider with the full history, and
    appends the final text reply back into the same state key; the tool
    calls of the turn and their results are not stored.

    ``token_budget`` bounds the message list; ``trim_policy`` decides how
    to shrink it when the budget is exceeded. When ``None``, the
    conversation grows unbounded (checkpoint size is the effective cap).

    ``summary`` is populated when the ``summarize_oldest`` policy runs,
    so a resumed workflow can rebuild the "here's what happened earlier"
    context without re-summarizing.

    See :class:`agentloom.steps.llm_call.LLMCallStep` for how the
    conversation is consumed at step-execute time.
    """

    model_config = ConfigDict(extra="forbid")

    messages: list[Message] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_budget: int | None = Field(default=None, ge=1)
    trim_policy: Literal["drop_oldest", "drop_pairs", "summarize_oldest"] = "drop_oldest"
    summary: str | None = None

    @field_validator("messages", mode="before")
    @classmethod
    def _coerce_message_dicts(cls, value: Any) -> Any:
        """Accept plain-dict messages from YAML/checkpoint payloads.

        Keys set to ``None`` (``content`` aside) are dropped, so a payload with
        ``"tool_calls": null`` or ``"metadata": null`` takes the field defaults.
        """
        if not isinstance(value, list):
            return value
        coerced: list[Any] = []
        for entry in value:
            if isinstance(entry, Message):
                coerced.append(entry)
                continue
            if isinstance(entry, dict):
                coerced.append({k: v for k, v in entry.items() if v is not None or k == "content"})
                continue
            coerced.append(entry)
        return coerced

    def token_count(self, model: str = "") -> int:
        """Sum of per-message token estimates, plus the summary sent as a system turn.

        See :meth:`Message.token_count` for the heuristic's caveats.
        """
        total = sum(m.token_count(model) for m in self.messages)
        if self.summary:
            total += Message(role="system", content=self.summary).token_count(model)
        return total


class ToolChoiceByName(BaseModel):
    """Pin tool selection to a specific function: ``{"name": "..."}``."""

    model_config = ConfigDict(extra="forbid")

    name: str


# Only these keywords hold subschemas: ``const``, ``enum`` and ``default`` hold plain data.
_SUBSCHEMA_KEYWORDS = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SUBSCHEMA_LIST_KEYWORDS = ("allOf", "anyOf", "items", "oneOf", "prefixItems")
_SUBSCHEMA_MAP_KEYWORDS = (
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
)


def _open_object_path(schema: object, path: str = "") -> str | None:
    """Locate the first subschema with ``additionalProperties: true``; ``""`` is the root."""
    if not isinstance(schema, dict):
        return None
    if schema.get("additionalProperties") is True:
        return path
    children: list[tuple[str, object]] = []
    for keyword in _SUBSCHEMA_KEYWORDS:
        children.append((keyword, schema.get(keyword)))
    for keyword in _SUBSCHEMA_LIST_KEYWORDS:
        if isinstance(schema.get(keyword), list):
            children.extend((f"{keyword}[{i}]", s) for i, s in enumerate(schema[keyword]))
    for keyword in _SUBSCHEMA_MAP_KEYWORDS:
        if isinstance(schema.get(keyword), dict):
            children.extend((f"{keyword}.{name}", s) for name, s in schema[keyword].items())
    for child, subschema in children:
        found = _open_object_path(subschema, f"{path}.{child}" if path else child)
        if found is not None:
            return found
    return None


class ResponseSchema(BaseModel):
    """Structured-output contract for an ``llm_call`` step.

    Three modes: ``json_object`` (any JSON), ``json_schema`` (inline
    schema), ``pydantic`` (dotted-path model; parsed value is the
    instance). Providers with a native API (OpenAI, Google, Ollama
    0.5+) enforce server-side; Anthropic gets the schema in the system
    prompt, and the reply is validated client-side.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    type: Literal["pydantic", "json_schema", "json_object"] = "json_object"
    model: str | None = None
    # ``schema_`` avoids shadowing Pydantic's ``BaseModel.schema()``; YAML uses the alias
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    name: str | None = None
    description: str | None = None
    strict: bool = True

    @model_validator(mode="after")
    def _validate_mode_specific_fields(self) -> ResponseSchema:
        """Refuse companion fields that don't match the chosen mode."""
        if self.type == "pydantic":
            if not self.model:
                raise ValueError(
                    "response_schema.type='pydantic' requires a 'model' dotted path "
                    "(e.g. 'examples.schemas.Classification')."
                )
            if self.schema_ is not None:
                raise ValueError(
                    "response_schema.type='pydantic' must not also set 'schema'; "
                    "the schema is derived from the Pydantic model."
                )
        elif self.type == "json_schema":
            if self.model is not None:
                raise ValueError(
                    "response_schema.type='json_schema' must not set 'model'; "
                    "the model field is only meaningful in pydantic mode."
                )
            if not self.schema_:
                raise ValueError(
                    "response_schema.type='json_schema' requires an inline 'schema' object."
                )
            open_object = _open_object_path(self.schema_)
            if open_object is not None:
                raise ValueError(
                    f"response_schema: 'additionalProperties: true' at "
                    f"'{open_object or '<root>'}' is incompatible with "
                    "OpenAI's strict json_schema mode. Set it to false (or remove the "
                    "key — strict mode treats it as false by default)."
                )
        elif self.model is not None or self.schema_ is not None:
            raise ValueError(
                "response_schema.type='json_object' must not set 'model' or "
                "'schema'; neither is meaningful when no schema is enforced."
            )
        return self


class ResponseSchemaConfigError(ValueError):
    """Workflow-author error in a :class:`ResponseSchema` — never retried."""


# The tool through which a step with both ``tools`` and a schema delivers its reply.
OUTPUT_TOOL = "final_result"


class AgentMemory(BaseModel):
    """The conversation budget and trim policy an agent applies on each of its turns.

    Each one left out keeps the conversation's own.
    """

    model_config = ConfigDict(extra="forbid")

    token_budget: int | None = Field(default=None, ge=1)
    trim_policy: Literal["drop_oldest", "drop_pairs", "summarize_oldest"] | None = None


class LoopPolicy(BaseModel):
    """How many model calls an agent's turn may make, and what reaching the cap does."""

    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(default=5, ge=1)
    on_max_iterations: Literal["error", "warn_and_return"] = "error"


class AgentConstraints(BaseModel):
    """Limits that fail an agent's turn when it breaks them."""

    model_config = ConfigDict(extra="forbid")

    max_cost_usd: float | None = Field(default=None, gt=0)
    max_latency_ms: int | None = Field(default=None, ge=1)
    # Plain text, matched case-insensitively against the reply.
    forbidden_patterns: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)


# A function name every provider accepts (OpenAI, Anthropic and Gemini's rules together).
_FUNCTION_NAME = r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$"


class AgentTool(BaseModel):
    """Another agent offered as a tool that takes a single ``message``."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=_FUNCTION_NAME)
    agent: AgentDefinition
    description: str | None = None

    @field_validator("agent", mode="before")
    @classmethod
    def _load_agent(cls, value: Any) -> Any:
        from agentloom.core.agent import resolve_agent

        return resolve_agent(value)


def _tool_kind(value: Any) -> str:
    return "name" if isinstance(value, str) else "agent"


# A tool name, or another agent; tagged so a malformed entry reports one error, not one per kind.
AgentToolEntry = Annotated[
    Annotated[str, Tag("name")] | Annotated[AgentTool, Tag("agent")],
    Discriminator(_tool_kind),
]


class AgentDefinition(BaseModel):
    """A reusable agent: system prompt, tools, memory, loop policy and constraints.

    An ``agent`` step runs one turn of it as an ``llm_call`` with the agent's
    settings; :class:`agentloom.core.agent.Agent` runs one from Python.
    """

    model_config = ConfigDict(extra="forbid")

    # Also the message name of its turns, which OpenAI refuses outside these characters.
    name: str = Field(pattern=_FUNCTION_NAME)
    description: str = ""
    model: str | None = None
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # Names from the workflow's tool registry, and other agents.
    tools: list[AgentToolEntry] = Field(default_factory=list)
    memory: AgentMemory | None = None
    loop_policy: LoopPolicy = Field(default_factory=LoopPolicy)
    output_schema: ResponseSchema | None = None
    constraints: AgentConstraints = Field(default_factory=AgentConstraints)

    @model_validator(mode="after")
    def _validate_tool_names(self) -> AgentDefinition:
        names = self.tool_names()
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated:
            raise ValueError(f"Agent {self.name!r}: duplicate tool names {duplicated}")
        if self.output_schema is not None and OUTPUT_TOOL in names:
            raise ValueError(
                f"Agent {self.name!r}: the tool name {OUTPUT_TOOL!r} is reserved for "
                f"the reply of an agent with an output_schema"
            )
        return self

    def tool_names(self) -> list[str]:
        """The names the agent's tools go by, in declaration order."""
        return [t if isinstance(t, str) else t.name for t in self.tools]


class StepDefinition(BaseModel):
    """Definition of a single workflow step.

    Unknown keys are refused at parse time (``extra="forbid"``) so a typo
    like ``workflow:`` for ``workflow_inline:`` fails at ``agentloom
    validate`` with the offending key named, instead of being silently
    dropped and surfacing a cryptic run-time error.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    type: StepType
    depends_on: list[str] = Field(default_factory=list)

    # LLM call fields
    model: str | None = None
    system_prompt: str | None = None
    prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None

    # Tool fields
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)

    # Router fields
    conditions: list[Condition] = Field(default_factory=list)
    default: str | None = None

    # Subworkflow fields
    workflow_path: str | None = None
    workflow_inline: dict[str, Any] | None = None
    # false: the child inherits parent state and returns all of its own as ``output``;
    # true: it gets only its ``state:`` plus ``input``, and returns ``return_keys`` (default all).
    isolated_state: bool = False
    input: dict[str, Any] = Field(default_factory=dict)
    return_keys: list[str] | None = None

    # Approval gate fields: the decision ``on_timeout`` takes once ``timeout_seconds`` run out
    timeout_seconds: int | None = Field(default=None, gt=0)
    on_timeout: Literal["approve", "reject"] | None = None
    notify: WebhookConfig | None = None

    # Multimodal attachments (images, etc.)
    attachments: list[Attachment] = Field(default_factory=list)

    # Streaming (None = inherit from workflow config)
    stream: bool | None = None

    # Output mapping
    output: str | None = None

    # Per-step config; 0 means no limit
    timeout: float | None = Field(default=None, ge=0)
    retry: RetryConfig = Field(default_factory=RetryConfig)

    # Reasoning / extended thinking
    thinking: ThinkingConfig | None = None

    # Tool calling: a constrained ``tool_choice`` fails a YAML typo at parse time, not as auto
    tools: list[ToolDefinition] = Field(default_factory=list)
    tool_choice: Literal["auto", "required", "none"] | ToolChoiceByName = "auto"
    max_tool_iterations: int = Field(default=5, ge=1)

    # Constrains the reply to a JSON shape; parsed value lands on state.
    response_schema: ResponseSchema | None = None

    # Embed: ``inputs`` is a state path to a ``list[str]``; ``dimensions`` truncates where supported
    inputs: str | None = None
    dimensions: int | None = Field(default=None, ge=1)

    # State path to a :class:`Conversation` the reply is appended to; ``output`` gets the raw text
    conversation: str | None = None
    # With a conversation: tag replies with ``Message.name``, re-assert ``system_prompt`` each turn
    # OpenAI sends it as ``name`` and refuses anything outside this pattern
    speaker: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")

    # Inline, or a path resolved like ``workflow_path``; its settings replace the llm_call fields
    agent: AgentDefinition | None = None

    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown_contract_keys(cls, data: Any) -> Any:
        """Refuse a typo in ``tools`` or ``attachments``, whose stable models ignore extra keys."""
        if not isinstance(data, dict):
            return data
        for field, model in (("tools", ToolDefinition), ("attachments", Attachment)):
            entries = data.get(field)
            for index, entry in enumerate(entries if isinstance(entries, list) else []):
                unknown = (
                    sorted(set(entry) - set(model.model_fields)) if isinstance(entry, dict) else []
                )
                if unknown:
                    raise ValueError(f"{field}[{index}]: unknown keys {unknown}")
        return data

    @field_validator("agent", mode="before")
    @classmethod
    def _load_agent(cls, value: Any) -> Any:
        from agentloom.core.agent import resolve_agent

        return resolve_agent(value)

    @model_validator(mode="after")
    def _validate_required_fields(self) -> StepDefinition:
        """Refuse a step without what its type cannot run without."""
        required = {
            StepType.LLM_CALL: (self.prompt or self.conversation, "'prompt' or 'conversation'"),
            StepType.TOOL: (self.tool_name, "'tool_name'"),
            StepType.ROUTER: (self.conditions or self.default, "'conditions' or 'default'"),
            StepType.SUBWORKFLOW: (
                self.workflow_path or self.workflow_inline,
                "'workflow_path' or 'workflow_inline'",
            ),
            StepType.EMBED: (self.inputs, "'inputs'"),
        }.get(self.type)
        if required is not None and not required[0]:
            raise ValueError(f"{self.type.value} step {self.id!r} requires {required[1]}")
        return self

    @model_validator(mode="after")
    def _validate_agent_fields(self) -> StepDefinition:
        """An ``agent`` step names its agent; the agent's settings come from its definition."""
        if self.type != StepType.AGENT:
            if self.agent is not None:
                raise ValueError(f"Step {self.id!r}: 'agent' applies only to agent steps")
            return self
        if self.agent is None:
            raise ValueError(f"Agent step {self.id!r} requires an 'agent'")
        # A dumped step (a checkpoint) lists every field: only a value other than the default counts
        fields = type(self).model_fields
        overridden = sorted(
            name
            for name in self.model_fields_set & _AGENT_SETTINGS
            if getattr(self, name) != fields[name].get_default(call_default_factory=True)
        )
        if overridden:
            raise ValueError(
                f"Agent step {self.id!r}: {overridden} come from the agent's definition "
                f"and cannot be set on the step"
            )
        return self

    @model_validator(mode="after")
    def _validate_gate_timeout(self) -> StepDefinition:
        """Refuse ``on_timeout`` without the ``timeout_seconds`` that would trigger it."""
        if self.on_timeout is not None and self.timeout_seconds is None:
            raise ValueError(f"Step {self.id!r}: 'on_timeout' needs 'timeout_seconds'")
        return self

    @model_validator(mode="after")
    def _validate_tools_and_response_schema_are_exclusive(self) -> StepDefinition:
        """Refuse ``tools`` + ``response_schema`` — they compete for the next turn."""
        if self.type == StepType.LLM_CALL and self.tools and self.response_schema is not None:
            raise ValueError(
                f"Step {self.id!r}: 'tools' and 'response_schema' cannot be set "
                f"on the same llm_call step. Pick one — either let the model "
                f"call tools (free-form reply) or constrain its reply to a "
                f"JSON schema (no tool dispatch)."
            )
        return self


# StepDefinition fields an agent step takes from its agent instead.
_AGENT_SETTINGS = frozenset(
    {
        "model",
        "system_prompt",
        "temperature",
        "max_tokens",
        "thinking",
        "tools",
        "tool_choice",
        "max_tool_iterations",
        "response_schema",
        "speaker",
    }
)


class SandboxConfig(BaseModel):
    """Sandbox configuration for built-in tools.

    When enabled, shell commands are validated against an allowlist
    and file operations are restricted to allowed paths.

    Webhook delivery (``approval_gate.notify.url``) always passes through
    the sandbox: when ``enabled`` is true, the URL must satisfy
    ``allow_network`` / ``allowed_schemes`` / ``allowed_domains``; when
    ``enabled`` is false, a built-in deny-list still blocks loopback,
    link-local, and RFC 1918 destinations. Workflows that genuinely need to
    notify an in-cluster service can opt out via
    ``allow_internal_webhook_targets``.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    allowed_commands: list[str] = Field(default_factory=list)
    allowed_paths: list[str] = Field(default_factory=list)
    readable_paths: list[str] = Field(default_factory=list)
    writable_paths: list[str] = Field(default_factory=list)
    allow_network: bool = True
    allowed_domains: list[str] = Field(default_factory=list)
    allowed_schemes: list[str] = Field(default_factory=lambda: ["http", "https"])
    max_write_bytes: int | None = None
    danger_opt_in: list[str] = Field(default_factory=list)
    allow_internal_webhook_targets: bool = False
    # Outlasts allowed_domains: a subworkflow's list can't open the hosts its parent refuses
    deny_internal_hosts: bool = False


# Their model is whatever the server has loaded, so no name can stand in for it.
_PROVIDERS_WITHOUT_DEFAULT_MODEL = ("ollama", "generic_openai")


class WorkflowConfig(BaseModel):
    """Workflow-level configuration.

    Unknown keys are refused at parse time (``extra="forbid"``). Mock responses
    come from ``responses_file`` (a path to a recording), never an inline
    ``responses:`` list.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    # Endpoint of ``provider: generic_openai``; its key comes from env var ``api_key_env``.
    base_url: str | None = None
    api_key_env: str | None = None
    # For each step whose retry block does not set its own
    max_retries: int = Field(default=3, ge=0)
    budget_usd: float | None = None
    timeout: float | None = Field(default=None, ge=0)  # 0 means no limit, as a step's
    # ge=1: ``CapacityLimiter(0)`` blocks every start, a deadlock; le=1024 is a sanity ceiling
    max_concurrent_steps: int = Field(default=10, ge=1, le=1024)
    stream: bool = False
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)

    # ``skip_downstream`` keeps dependents of a failed step from acting on partial state
    on_step_failure: Literal["skip_downstream", "continue"] = "skip_downstream"

    # Opt-in: parallel steps sharing an ``output:`` key fail parsing; some rely on last-writer-wins
    strict_outputs: bool = False

    # MockProvider configuration (used only when provider == "mock")
    responses_file: str | None = None
    latency_model: Literal["constant", "normal", "replay"] = "constant"
    latency_ms: float = 0.0

    # Observability
    capture_prompts: bool = (
        False  # When true, llm_call spans emit a span event with the rendered prompt
    )

    @model_validator(mode="after")
    def _endpoint_only_for_generic_openai(self) -> WorkflowConfig:
        if self.provider == "generic_openai":
            if not self.base_url:
                raise ValueError("provider 'generic_openai' needs config.base_url")
        elif self.base_url is not None or self.api_key_env is not None:
            raise ValueError(
                "config.base_url and config.api_key_env apply only to provider 'generic_openai'"
            )
        return self

    @model_validator(mode="after")
    def _model_from_provider(self) -> WorkflowConfig:
        self._apply_default_model()
        return self

    def _apply_default_model(self) -> None:
        """Without a ``model`` of its own, take the provider's, when it has one."""
        if "model" in self.model_fields_set:
            return
        if (model := default_model(self.provider)) is not None:
            # Past __setattr__, to stay out of model_fields_set: a later provider can replace it
            object.__setattr__(self, "model", model)

    def use_provider(self, provider: str) -> None:
        """Switch to *provider* (``--provider``); a model the workflow didn't name follows it."""
        self.provider = provider
        if provider != "generic_openai":  # any other provider refuses a checkpoint that keeps them
            self.base_url = None
            self.api_key_env = None
        self._apply_default_model()


class StateKeyConfig(BaseModel):
    """Per-key state metadata; ``redact`` is its only setting.

    YAML usage::

        state:
          api_key: "..."
        state_schema:
          api_key: { redact: true }

    Glob keys are supported (``"*token*"``); ``redact: true`` causes the
    value to be replaced with a stable ``<REDACTED:sha256=...>`` sentinel
    in every persisted artefact (checkpoint, run history, OTel span event,
    webhook body). The in-memory state stays plaintext so steps that
    legitimately need the secret keep working.
    """

    model_config = ConfigDict(extra="forbid")

    redact: bool = False


class WorkflowDefinition(BaseModel):
    """Complete workflow definition — the top-level schema for YAML files.

    Unknown top-level keys are refused at parse time (``extra="forbid"``): a typo
    such as ``stat_schema:`` would otherwise leave the redaction policy empty and
    write every flagged secret to disk in plaintext.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str = "1.0"
    description: str = ""
    config: WorkflowConfig = Field(default_factory=WorkflowConfig)
    state: dict[str, Any] = Field(default_factory=dict)
    state_schema: dict[str, StateKeyConfig] = Field(default_factory=dict)
    steps: list[StepDefinition]

    @model_validator(mode="after")
    def _validate_step_ids_unique(self) -> WorkflowDefinition:
        """Refuse duplicate ``id:`` values across the top-level step list.

        Two steps with one ``id`` shadow each other: only one would surface in
        ``final_state.steps``, the other lost without warning.
        """
        seen: dict[str, int] = {}
        dups: list[tuple[str, list[int]]] = []
        for i, s in enumerate(self.steps):
            if s.id in seen:
                dups.append((s.id, [seen[s.id], i]))
            else:
                seen[s.id] = i
        if dups:
            msg = "; ".join(f"id={d[0]!r} at indices {d[1]}" for d in dups)
            raise ValueError(f"Duplicate step ids: {msg}")
        return self

    @model_validator(mode="after")
    def _apply_workflow_max_retries(self) -> WorkflowDefinition:
        """Give a step without its own ``retry.max_retries`` the ``config.max_retries``.

        Copies the step instead of changing it: a step object passed in may be
        shared with a workflow whose config differs.
        """
        self.steps = [
            step
            if "max_retries" in step.retry.model_fields_set
            else step.model_copy(
                update={
                    "retry": step.retry.model_copy(update={"max_retries": self.config.max_retries})
                }
            )
            for step in self.steps
        ]
        return self

    @model_validator(mode="after")
    def _validate_default_model(self) -> WorkflowDefinition:
        self.require_default_model()
        return self

    def require_default_model(self) -> None:
        """Refuse a provider with no default model when a step would run on ``config.model``."""
        config = self.config
        if (
            "model" in config.model_fields_set
            or config.provider not in _PROVIDERS_WITHOUT_DEFAULT_MODEL
        ):
            return
        for step in self.steps:
            own = step.agent.model if step.agent is not None else step.model
            if own is None and step.type in (StepType.LLM_CALL, StepType.EMBED, StepType.AGENT):
                raise ValueError(
                    f"provider {config.provider!r} has no default model: set config.model"
                )

    def use_provider(self, provider: str) -> None:
        """Switch to *provider* (``--provider``); refused if a step is left without a model."""
        self.config.use_provider(provider)
        self.require_default_model()

    @model_validator(mode="after")
    def _validate_anthropic_thinking_budget(self) -> WorkflowDefinition:
        """Refuse a budget-only Claude step without a thinking budget, or no room above it."""
        for step in self.steps:
            thinking = step.thinking
            model = step.model or self.config.model
            if thinking is None or not thinking.enabled or not takes_thinking_budget(model):
                continue
            if thinking.budget_tokens is None:
                raise ValueError(f"Step {step.id!r}: thinking on {model} needs budget_tokens")
            if step.max_tokens is not None and step.max_tokens <= thinking.budget_tokens:
                raise ValueError(
                    f"Step {step.id!r}: max_tokens ({step.max_tokens}) must be above "
                    f"thinking.budget_tokens ({thinking.budget_tokens})"
                )
        return self

    def get_step(self, step_id: str) -> StepDefinition | None:
        """Get a step by its ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def step_ids(self) -> list[str]:
        """Return all step IDs in definition order."""
        return [s.id for s in self.steps]

    def redaction_patterns(self) -> list[str]:
        """Glob patterns flagged ``redact: true`` in the state schema."""
        return [key for key, cfg in self.state_schema.items() if cfg.redact]
