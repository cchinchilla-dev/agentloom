"""Anthropic provider adapter using httpx."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from agentloom.core.models import takes_thinking_budget
from agentloom.core.results import TokenUsage
from agentloom.exceptions import ProviderError, UnsupportedRequestError
from agentloom.providers._http import (
    format_http_error,
    json_body,
    raise_for_status,
    validate_extra_kwargs,
    wrap_stream_errors,
)
from agentloom.providers._meta import response_meta
from agentloom.providers.base import (
    BaseProvider,
    EmbeddingResponse,
    ProviderResponse,
    StreamResponse,
)
from agentloom.providers.multimodal import (
    AudioBlock,
    DocumentBlock,
    ImageBlock,
    ImageURLBlock,
    TextBlock,
)
from agentloom.providers.pricing import calculate_cost

logger = logging.getLogger("agentloom.providers.anthropic")

_ANTHROPIC_EXTRA_PAYLOAD_KEYS = frozenset(
    {
        "top_p",
        "top_k",
        "stop_sequences",
        "metadata",
        "tools",
        "tool_choice",
        # Raw passthrough for advanced callers (full Anthropic shape).
        "thinking",
        # Provider-uniform config from ``llm_call``, translated to the ``thinking`` payload.
        "thinking_config",
    }
)


def _translate_thinking_config(extras: dict[str, Any], model: str) -> tuple[bool, int]:
    """Convert a ``ThinkingConfig`` extra into Anthropic's ``thinking`` payload.

    Mutates ``extras`` in place and returns whether the caller wants the
    chain-of-thought trace exposed via ``ProviderResponse.reasoning_content``,
    and the thinking budget to leave room for in a default ``max_tokens``.
    Capture defaults to ``True`` so callers that don't pass a ``ThinkingConfig``
    keep receiving thinking blocks when the provider returns them. A raw
    ``thinking`` dict the caller already provided wins over the config.
    """
    cfg = extras.pop("thinking_config", None)
    capture = True if cfg is None else bool(getattr(cfg, "capture_reasoning", True))
    raw = extras.get("thinking")
    if raw is not None:
        return capture, int((raw or {}).get("budget_tokens") or 0)
    if cfg is None or not getattr(cfg, "enabled", False):
        return capture, 0
    budget = getattr(cfg, "budget_tokens", None) or 0
    if takes_thinking_budget(model):
        if not budget:
            # The load check misses a step aliased onto such a model; refuse before the API does.
            raise UnsupportedRequestError("anthropic", f"thinking on {model} needs budget_tokens")
        payload: dict[str, Any] = {"type": "enabled", "budget_tokens": budget}
    else:
        # Adaptive thinking hides its text unless asked, from Claude 4.7 on.
        payload = {"type": "adaptive", "display": "summarized" if capture else "omitted"}
    extras["thinking"] = payload
    return capture, int(budget)


# Fable 5 and Mythos 5 accept a forced choice, so a date after "-5-" must not match
_REFUSES_FORCED_TOOL_CHOICE = re.compile(
    r"claude-(?:fable|mythos)-5-[12](?!\d)|claude-(?:opus|sonnet)-5-[56](?!\d)"
)


def refuses_forced_tool_choice(model: str) -> bool:
    """Whether a Claude model refuses ``tool_choice`` ``any`` or ``tool`` on every request."""
    return _REFUSES_FORCED_TOOL_CHOICE.search(model) is not None


def _tool_choice(
    choice: Any, tools: list[Any], model: str, thinking: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Anthropic's ``tool_choice``, unforced where the model or a thinking budget refuses it."""
    from agentloom.steps._structured import is_output_tool
    from agentloom.steps._tools import translate_tool_choice_for_anthropic

    mapped: dict[str, Any] | None = translate_tool_choice_for_anthropic(choice or "auto")
    if mapped is None or mapped["type"] == "auto":
        return mapped
    budget = (thinking or {}).get("type") == "enabled"
    if not budget and not refuses_forced_tool_choice(model):
        return mapped
    if any(is_output_tool(tool) for tool in tools):
        # The tool loop reminds a model that answers in text to reply through the output tool.
        return {"type": "auto"}
    reason = "with a thinking budget" if budget else f"on {model}"
    raise UnsupportedRequestError("anthropic", f"a forced tool_choice is refused {reason}")


# Claude 4.6 models take a temperature without thinking; later ones only their default of 1
_TEMPERATURE_4_6_MODELS = ("claude-opus-4-6", "claude-sonnet-4-6")


def takes_temperature(model: str) -> bool:
    """Whether a Claude model takes a ``temperature`` other than 1, with thinking off."""
    return takes_thinking_budget(model) or any(f in model for f in _TEMPERATURE_4_6_MODELS)


def _add_temperature(
    payload: dict[str, Any], model: str, temperature: float | None, thinking: Any
) -> None:
    """Add ``temperature``, unless the model or its thinking accepts only the default."""
    if temperature is None:
        return
    if takes_temperature(model) and (thinking or {}).get("type") in (None, "disabled"):
        payload["temperature"] = temperature
        return
    logger.debug("Dropping temperature=%s: %s accepts only its default here", temperature, model)


def _max_tokens(requested: int | None, budget: int) -> int:
    """``max_tokens``, or a default that leaves the same room above a thinking budget."""
    if requested:
        return requested
    return budget + 4096


def _split_output(usage_data: dict[str, Any]) -> tuple[int, int]:
    """The visible and the thinking part of ``output_tokens``, which counts both."""
    details = usage_data.get("output_tokens_details") or {}
    thinking = details.get("thinking_tokens", 0) or 0
    return max(0, (usage_data.get("output_tokens", 0) or 0) - thinking), thinking


def _drop_seed(kwargs: dict[str, Any]) -> None:
    """Take ``seed`` out of ``kwargs`` without sending it: the Messages API has none."""
    seed = kwargs.pop("seed", None)
    if seed is not None:
        logger.debug("Anthropic has no seed; seed=%r is not sent.", seed)


class AnthropicProvider(BaseProvider):
    """Anthropic Messages API adapter via httpx."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.anthropic.com/v1",
        **kwargs: Any,
    ) -> None:
        # ANTHROPIC_BASE_URL-style URLs omit /v1 (the SDK appends /v1/messages), so add it here.
        if base_url and not base_url.rstrip("/").endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            timeout=60.0,
        )

    @staticmethod
    def _format_messages(
        messages: list[dict[str, Any]],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Extract system prompt and convert content blocks to Anthropic format.

        Anthropic's Messages API has no native ``name`` field on turns;
        when a message carries one (multi-agent conversations), the
        speaker gets prepended to the content as ``"[<name>] …"`` so the
        model still sees who spoke instead of losing the attribution.
        System-turn names are ignored — there is no ambiguity there.
        """
        from agentloom.steps._tools import wire_seeded_tool_turns

        messages = wire_seeded_tool_turns("anthropic", messages)
        # Every system turn applies, in order: a speaker's prompt and a conversation summary both
        systems: list[str] = []
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            if msg["role"] == "system":
                content = msg.get("content", "")
                systems.append(content if isinstance(content, str) else str(content))
                continue
            name = msg.get("name")
            content = msg.get("content", "")
            if isinstance(content, str):
                if msg["role"] == "assistant" and not name and not content.strip():
                    continue  # an empty reply sent back for a retry: Anthropic refuses blank turns
                text = f"[{name}] {content}" if name else content
                formatted.append({"role": msg["role"], "content": text})
            else:
                parts: list[dict[str, Any]] = []
                for block in content:
                    # Tool-loop blocks are already wire-format dicts: pass them through.
                    if isinstance(block, dict):
                        parts.append(block)
                        continue
                    if isinstance(block, TextBlock):
                        parts.append({"type": "text", "text": block.text})
                    elif isinstance(block, ImageBlock):
                        parts.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": block.media_type,
                                    "data": block.data,
                                },
                            }
                        )
                    elif isinstance(block, ImageURLBlock):
                        parts.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "url",
                                    "url": block.url,
                                },
                            }
                        )
                    elif isinstance(block, DocumentBlock):
                        parts.append(
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": block.media_type,
                                    "data": block.data,
                                },
                            }
                        )
                    elif isinstance(block, AudioBlock):
                        raise UnsupportedRequestError(
                            "anthropic",
                            "Anthropic does not support audio attachments.",
                        )
                if name:
                    parts.insert(0, {"type": "text", "text": f"[{name}]"})
                formatted.append({"role": msg["role"], "content": parts})
        return "\n\n".join(systems) or None, formatted

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        agentloom_tools = kwargs.pop("agentloom_tools", None)
        agentloom_tool_choice = kwargs.pop("agentloom_tool_choice", None)
        agentloom_response_schema = kwargs.pop("agentloom_response_schema", None)
        agentloom_step_id = kwargs.pop("agentloom_step_id", "") or ""
        _drop_seed(kwargs)
        extras = validate_extra_kwargs(
            "anthropic", "complete", kwargs, _ANTHROPIC_EXTRA_PAYLOAD_KEYS
        )
        capture_reasoning, thinking_budget = _translate_thinking_config(extras, model)
        if agentloom_tools and agentloom_tool_choice != "none":
            # "none" leaves ``tools`` off the request, so the model cannot call them.
            from agentloom.steps._tools import translate_tools_for_anthropic

            extras["tools"] = translate_tools_for_anthropic(agentloom_tools)
            mapped_choice = _tool_choice(
                agentloom_tool_choice, agentloom_tools, model, extras.get("thinking")
            )
            if mapped_choice is not None:
                extras["tool_choice"] = mapped_choice
        system_prompt, filtered_messages = self._format_messages(messages)

        # The schema goes in the system prompt. No prefilled ``{``: Claude 4.6 and later refuse it.
        if agentloom_response_schema is not None:
            from agentloom.steps._structured import anthropic_system_prefix

            system_prompt = (system_prompt or "") + anthropic_system_prefix(
                agentloom_response_schema, agentloom_step_id
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": filtered_messages,
            "max_tokens": _max_tokens(max_tokens, thinking_budget),
            **extras,
        }
        if system_prompt:
            payload["system"] = system_prompt
        _add_temperature(payload, model, temperature, extras.get("thinking"))

        try:
            response = await self._client.post("/messages", json=payload)
        except httpx.HTTPError as e:
            raise ProviderError("anthropic", format_http_error(e)) from e

        raise_for_status("anthropic", response)

        data = json_body("anthropic", response)

        content_blocks = data.get("content", [])
        content = ""
        reasoning_parts: list[str] = []
        for block in content_blocks:
            block_type = block.get("type")
            if block_type == "text":
                content += block.get("text", "")
            elif block_type == "thinking":
                # Extended-thinking trace, returned only when ``capture_reasoning`` is on.
                reasoning_parts.append(block.get("thinking", "") or block.get("text", ""))

        usage_data = data.get("usage", {})
        input_tokens = usage_data.get("input_tokens", 0)
        completion_tokens, thinking_tokens = _split_output(usage_data)
        usage = TokenUsage(
            prompt_tokens=input_tokens,
            completion_tokens=completion_tokens,
            total_tokens=input_tokens + usage_data.get("output_tokens", 0),
            reasoning_tokens=thinking_tokens,
        )
        cost = calculate_cost(
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        )

        from agentloom.steps._tools import parse_tool_calls_from_anthropic

        tool_calls = parse_tool_calls_from_anthropic(content_blocks)

        return ProviderResponse(
            content=content,
            model=data.get("model", model),
            provider="anthropic",
            usage=usage,
            cost_usd=cost,
            reasoning_content=(
                "".join(reasoning_parts) if reasoning_parts and capture_reasoning else None
            ),
            tool_calls=tool_calls,
            raw_response=data,
            finish_reason=data.get("stop_reason"),
            meta=response_meta(
                payload, response.headers, request_id=response.headers.get("request-id")
            ),
        )

    async def stream(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> StreamResponse:
        # As in complete(): pop the agentloom_* kwargs, or validation rejects them.
        agentloom_tools = kwargs.pop("agentloom_tools", None)
        agentloom_tool_choice = kwargs.pop("agentloom_tool_choice", None)
        agentloom_response_schema = kwargs.pop("agentloom_response_schema", None)
        agentloom_step_id = kwargs.pop("agentloom_step_id", "") or ""
        _drop_seed(kwargs)
        extras = validate_extra_kwargs("anthropic", "stream", kwargs, _ANTHROPIC_EXTRA_PAYLOAD_KEYS)
        capture_reasoning, thinking_budget = _translate_thinking_config(extras, model)
        if agentloom_tools and agentloom_tool_choice != "none":
            from agentloom.steps._tools import translate_tools_for_anthropic

            extras["tools"] = translate_tools_for_anthropic(agentloom_tools)
            mapped_choice = _tool_choice(
                agentloom_tool_choice, agentloom_tools, model, extras.get("thinking")
            )
            if mapped_choice is not None:
                extras["tool_choice"] = mapped_choice
        system_prompt, filtered_messages = self._format_messages(messages)

        if agentloom_response_schema is not None:
            from agentloom.steps._structured import anthropic_system_prefix

            system_prompt = (system_prompt or "") + anthropic_system_prefix(
                agentloom_response_schema, agentloom_step_id
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": filtered_messages,
            "max_tokens": _max_tokens(max_tokens, thinking_budget),
            "stream": True,
            **extras,
        }
        if system_prompt:
            payload["system"] = system_prompt
        _add_temperature(payload, model, temperature, extras.get("thinking"))

        sr = StreamResponse(model=model, provider="anthropic")
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_parts: list[str] = []

        async def _generate() -> AsyncIterator[str]:
            nonlocal prompt_tokens, completion_tokens
            async with self._client.stream("POST", "/messages", json=payload) as resp:
                if resp.status_code != 200:
                    await resp.aread()
                    raise_for_status("anthropic", resp)
                sr.meta = response_meta(
                    payload, resp.headers, request_id=resp.headers.get("request-id")
                )
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    try:
                        data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        logger.warning("Malformed SSE chunk, skipping: %s", line[:200])
                        continue
                    event_type = data.get("type", "")
                    if event_type == "message_start":
                        usage = data.get("message", {}).get("usage", {})
                        prompt_tokens = usage.get("input_tokens", 0)
                        sr.model = data.get("message", {}).get("model", model)
                        # Billed from here on, even if the stream dies before ``message_delta``
                        sr.usage = TokenUsage(
                            prompt_tokens=prompt_tokens, total_tokens=prompt_tokens
                        )
                        sr.cost_usd = calculate_cost(model, prompt_tokens, 0)
                    elif event_type == "content_block_delta":
                        delta = data.get("delta", {})
                        if capture_reasoning and delta.get("type") == "thinking_delta":
                            reasoning_parts.append(delta.get("thinking", ""))
                        text = delta.get("text", "")
                        if text:
                            yield text
                    elif event_type == "error":
                        # The API can report a failure as an event, after answering 200
                        raise ProviderError(
                            "anthropic", data.get("error", {}).get("message", "stream error")
                        )
                    elif event_type == "message_delta":
                        delta = data.get("delta", {})
                        sr.finish_reason = delta.get("stop_reason")
                        usage = data.get("usage", {})
                        # Only this last event carries ``output_tokens_details``.
                        completion_tokens, thinking_tokens = _split_output(usage)
                        # Set now: the gateway wrapper reads usage as soon as the iterator ends.
                        sr.usage = TokenUsage(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=prompt_tokens + usage.get("output_tokens", 0),
                            reasoning_tokens=thinking_tokens,
                        )
                        sr.cost_usd = calculate_cost(
                            model,
                            prompt_tokens,
                            completion_tokens,
                            reasoning_tokens=thinking_tokens,
                        )
                if reasoning_parts:
                    sr.reasoning_content = "".join(reasoning_parts)

        sr._set_iterator(wrap_stream_errors("anthropic", _generate()))
        return sr

    async def embed(
        self,
        inputs: list[str],
        model: str,
        dimensions: int | None = None,
        **kwargs: Any,
    ) -> EmbeddingResponse:
        # No first-party embeddings API: the gateway skips to the next candidate on this error.
        raise NotImplementedError(
            "Anthropic does not offer a native embeddings API. Use OpenAI "
            "'text-embedding-3-*', Google 'gemini-embedding-001', a local "
            "Ollama embedding model, or Voyage AI (Anthropic's recommended "
            "third-party provider)."
        )

    def supports_model(self, model: str) -> bool:
        return "claude" in model

    async def close(self) -> None:
        await self._client.aclose()
