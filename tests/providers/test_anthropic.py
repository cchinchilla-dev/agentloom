"""Tests for Anthropic provider adapter."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
import respx

from agentloom.core.models import ResponseSchema, ThinkingConfig, ToolDefinition
from agentloom.exceptions import ProviderError, UnsupportedRequestError
from agentloom.providers.anthropic import AnthropicProvider
from agentloom.steps._structured import output_tool

MOCK_RESPONSE = {
    "content": [{"type": "text", "text": "Hi there!"}],
    "model": "claude-haiku-4-5-20251001",
    "usage": {"input_tokens": 12, "output_tokens": 8},
    "stop_reason": "end_turn",
}


class TestAnthropicProvider:
    @respx.mock
    async def test_successful_completion(self) -> None:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="test-key")
        result = await provider.complete(
            messages=[{"role": "user", "content": "hello"}],
            model="claude-haiku-4-5-20251001",
        )
        assert result.content == "Hi there!"
        assert result.provider == "anthropic"
        assert result.usage.prompt_tokens == 12
        assert result.usage.completion_tokens == 8
        assert result.usage.total_tokens == 20
        await provider.close()

    @respx.mock
    async def test_system_message_extracted(self) -> None:
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="test-key")
        await provider.complete(
            messages=[
                {"role": "system", "content": "Be helpful"},
                {"role": "user", "content": "hi"},
            ],
            model="claude-haiku-4-5-20251001",
        )
        import json

        body = json.loads(route.calls[0].request.content)
        assert body["system"] == "Be helpful"
        assert all(m["role"] != "system" for m in body["messages"])
        await provider.close()

    @respx.mock
    async def test_api_error_raises(self) -> None:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(500, text="internal error")
        )
        provider = AnthropicProvider(api_key="test-key")
        with pytest.raises(ProviderError, match="500"):
            await provider.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-haiku-4-5-20251001",
            )
        await provider.close()

    @respx.mock
    async def test_multimodal_image_block_formatting(self) -> None:
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        from agentloom.providers.multimodal import ImageBlock, TextBlock

        provider = AnthropicProvider(api_key="test-key")
        await provider.complete(
            messages=[
                {
                    "role": "user",
                    "content": [
                        TextBlock(text="Describe this image"),
                        ImageBlock(data="abc123", media_type="image/jpeg"),
                    ],
                }
            ],
            model="claude-haiku-4-5-20251001",
        )
        import json

        body = json.loads(route.calls[0].request.content)
        content = body["messages"][0]["content"]
        assert content[0] == {"type": "text", "text": "Describe this image"}
        assert content[1]["type"] == "image"
        assert content[1]["source"]["type"] == "base64"
        assert content[1]["source"]["media_type"] == "image/jpeg"
        assert content[1]["source"]["data"] == "abc123"
        await provider.close()

    @respx.mock
    async def test_multimodal_url_passthrough(self) -> None:
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        from agentloom.providers.multimodal import ImageURLBlock, TextBlock

        provider = AnthropicProvider(api_key="test-key")
        await provider.complete(
            messages=[
                {
                    "role": "user",
                    "content": [
                        TextBlock(text="Describe"),
                        ImageURLBlock(url="https://example.com/img.jpg", media_type="image/jpeg"),
                    ],
                }
            ],
            model="claude-haiku-4-5-20251001",
        )
        import json

        body = json.loads(route.calls[0].request.content)
        content = body["messages"][0]["content"]
        assert content[1]["type"] == "image"
        assert content[1]["source"]["type"] == "url"
        assert content[1]["source"]["url"] == "https://example.com/img.jpg"
        await provider.close()

    @respx.mock
    async def test_multimodal_document_block_formatting(self) -> None:
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        from agentloom.providers.multimodal import DocumentBlock, TextBlock

        provider = AnthropicProvider(api_key="test-key")
        await provider.complete(
            messages=[
                {
                    "role": "user",
                    "content": [
                        TextBlock(text="Summarize this PDF"),
                        DocumentBlock(data="pdf_b64", media_type="application/pdf"),
                    ],
                }
            ],
            model="claude-haiku-4-5-20251001",
        )
        import json

        body = json.loads(route.calls[0].request.content)
        content = body["messages"][0]["content"]
        assert content[1]["type"] == "document"
        assert content[1]["source"]["type"] == "base64"
        assert content[1]["source"]["media_type"] == "application/pdf"
        assert content[1]["source"]["data"] == "pdf_b64"
        await provider.close()

    def test_every_system_turn_reaches_the_system_prompt(self) -> None:
        """A speaker's prompt and a conversation summary are both system turns."""
        system, messages = AnthropicProvider._format_messages(
            [
                {"role": "system", "content": "You are Bob."},
                {"role": "system", "content": "Summary of earlier turns: x"},
                {"role": "user", "content": "hi"},
            ]
        )
        assert system == "You are Bob.\n\nSummary of earlier turns: x"
        assert messages == [{"role": "user", "content": "hi"}]

    @pytest.mark.parametrize("blank", ["", " \n"])
    def test_a_blank_assistant_turn_is_not_sent(self, blank: str) -> None:
        _, messages = AnthropicProvider._format_messages(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": blank},
                {"role": "user", "content": "try again"},
            ]
        )
        assert messages == [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "try again"},
        ]

    async def test_audio_attachment_raises(self) -> None:
        from agentloom.providers.multimodal import AudioBlock, TextBlock

        provider = AnthropicProvider(api_key="test-key")
        with pytest.raises(UnsupportedRequestError, match="does not support audio"):
            provider._format_messages(
                [
                    {
                        "role": "user",
                        "content": [
                            TextBlock(text="Transcribe"),
                            AudioBlock(data="abc", media_type="audio/wav"),
                        ],
                    }
                ]
            )
        await provider.close()

    @respx.mock
    async def test_streaming_yields_chunks(self) -> None:
        lines = [
            'data: {"type":"message_start","message":'
            '{"id":"msg_1","model":"claude-haiku-4-5-20251001",'
            '"usage":{"input_tokens":12,"output_tokens":0}}}\n\n',
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"Hi"}}\n\n',
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":" there"}}\n\n',
            'data: {"type":"message_delta",'
            '"delta":{"stop_reason":"end_turn"},'
            '"usage":{"output_tokens":8}}\n\n',
            'data: {"type":"message_stop"}\n\n',
        ]
        sse = "".join(lines)
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, content=sse.encode())
        )
        provider = AnthropicProvider(api_key="test-key")
        sr = await provider.stream(
            messages=[{"role": "user", "content": "hello"}],
            model="claude-haiku-4-5-20251001",
        )
        chunks = [chunk async for chunk in sr]
        assert chunks == ["Hi", " there"]
        assert sr.content == "Hi there"
        assert sr.usage.prompt_tokens == 12
        assert sr.usage.completion_tokens == 8
        assert sr.finish_reason == "end_turn"
        assert sr.cost_usd > 0
        await provider.close()

    @respx.mock
    async def test_streaming_api_error(self) -> None:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(500, text="internal error")
        )
        provider = AnthropicProvider(api_key="test-key")
        sr = await provider.stream(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-haiku-4-5-20251001",
        )
        with pytest.raises(ProviderError, match="500"):
            async for _ in sr:
                pass
        await provider.close()

    def test_base_url_normalization(self) -> None:
        p = AnthropicProvider(api_key="k", base_url="https://api.anthropic.com")
        assert p.base_url == "https://api.anthropic.com/v1"

    def test_supports_claude_models(self) -> None:
        p = AnthropicProvider(api_key="k")
        assert p.supports_model("claude-haiku-4-5-20251001")
        assert p.supports_model("claude-opus-4-6")
        assert not p.supports_model("gpt-4o-mini")


class TestAnthropicReasoning:
    @respx.mock
    async def test_thinking_response_without_a_breakdown_keeps_its_counts(self) -> None:
        body = {
            "content": [
                {"type": "thinking", "thinking": "Let me think step by step..."},
                {"type": "text", "text": "The answer is 42."},
            ],
            "model": "claude-opus-4",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 30, "output_tokens": 208},
        }
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=body)
        )
        provider = AnthropicProvider(api_key="k")
        r = await provider.complete(
            messages=[{"role": "user", "content": "solve"}], model="claude-opus-4"
        )
        assert r.usage.reasoning_tokens == 0
        assert r.usage.completion_tokens == 208
        assert r.usage.billable_completion_tokens == 208
        assert r.content == "The answer is 42."
        assert r.reasoning_content == "Let me think step by step..."
        await provider.close()

    @respx.mock
    async def test_capture_reasoning_writes_thinking_blocks(self) -> None:
        body = {
            "content": [
                {"type": "thinking", "thinking": "First, recall the formula. "},
                {"type": "thinking", "thinking": "Now substitute the numbers. "},
                {"type": "text", "text": "The answer is 42."},
            ],
            "model": "claude-opus-4",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 54},
        }
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=body)
        )
        provider = AnthropicProvider(api_key="k")
        r = await provider.complete(
            messages=[{"role": "user", "content": "solve"}], model="claude-opus-4"
        )
        assert r.reasoning_content == ("First, recall the formula. Now substitute the numbers. ")
        assert r.content == "The answer is 42."
        await provider.close()

    @respx.mock
    async def test_thinking_config_translated_to_payload(self) -> None:
        from agentloom.core.models import ThinkingConfig

        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="k")
        await provider.complete(
            messages=[{"role": "user", "content": "solve"}],
            model="claude-opus-4-5",
            thinking_config=ThinkingConfig(enabled=True, budget_tokens=2048),
        )
        assert route.called
        sent_payload = json.loads(route.calls[0].request.content)
        assert sent_payload["thinking"] == {
            "type": "enabled",
            "budget_tokens": 2048,
        }
        await provider.close()

    @respx.mock
    async def test_raw_thinking_kwarg_still_passes_through(self) -> None:
        # For callers that build the wire-format dict: ``thinking`` stays on the allowlist.
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="k")
        await provider.complete(
            messages=[{"role": "user", "content": "solve"}],
            model="claude-opus-4-5",
            thinking={"type": "enabled", "budget_tokens": 4096},
        )
        sent_payload = json.loads(route.calls[0].request.content)
        assert sent_payload["thinking"] == {
            "type": "enabled",
            "budget_tokens": 4096,
        }
        await provider.close()

    @respx.mock
    async def test_stream_translates_thinking_config_to_payload(self) -> None:
        from agentloom.core.models import ThinkingConfig

        sse = (
            'data: {"type":"message_start","message":{"model":"claude-opus-4-5",'
            '"usage":{"input_tokens":3}}}\n\n'
            'data: {"type":"content_block_delta","delta":{"text":"hi"}}\n\n'
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
            '"usage":{"output_tokens":1}}\n\n'
        )
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, content=sse.encode())
        )
        provider = AnthropicProvider(api_key="k")
        sr = await provider.stream(
            messages=[{"role": "user", "content": "solve"}],
            model="claude-opus-4-5",
            thinking_config=ThinkingConfig(enabled=True, budget_tokens=1024),
        )
        async for _ in sr:
            pass
        sent_payload = json.loads(route.calls[0].request.content)
        assert sent_payload["thinking"] == {
            "type": "enabled",
            "budget_tokens": 1024,
        }
        assert "thinking_config" not in sent_payload
        await provider.close()

    def test_translate_thinking_config_respects_existing_thinking(self) -> None:
        from agentloom.core.models import ThinkingConfig
        from agentloom.providers.anthropic import _translate_thinking_config

        extras: dict = {
            "thinking": {"type": "enabled", "budget_tokens": 9999},
            "thinking_config": ThinkingConfig(enabled=True, budget_tokens=128),
        }
        assert _translate_thinking_config(extras, "claude-haiku-5-5") == (True, 9999)
        assert extras["thinking"] == {"type": "enabled", "budget_tokens": 9999}
        assert "thinking_config" not in extras

    @respx.mock
    async def test_capture_reasoning_false_suppresses_trace(self) -> None:
        from agentloom.core.models import ThinkingConfig

        body = {
            "content": [
                {"type": "thinking", "thinking": "internal trace"},
                {"type": "text", "text": "The answer is 42."},
            ],
            "model": "claude-opus-4",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 50},
        }
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=body)
        )
        provider = AnthropicProvider(api_key="k")
        cfg = ThinkingConfig(enabled=True, budget_tokens=1024, capture_reasoning=False)
        r = await provider.complete(
            messages=[{"role": "user", "content": "solve"}],
            model="claude-opus-4",
            thinking_config=cfg,
        )
        assert r.reasoning_content is None
        assert r.content == "The answer is 42."
        await provider.close()


_CLAUDE = "claude-haiku-4-5-20251001"
_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
_HI = [{"role": "user", "content": "hi"}]


class TestMaxTokensWithThinking:
    """The request shape only: what the live API accepts is checked elsewhere."""

    @respx.mock
    async def test_unset_max_tokens_leaves_room_above_the_budget(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI, _CLAUDE, thinking_config=ThinkingConfig(enabled=True, budget_tokens=10_000)
        )
        assert json.loads(route.calls[0].request.content)["max_tokens"] == 14_096
        await provider.close()

    @respx.mock
    async def test_a_raw_thinking_budget_counts_too(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(_HI, _CLAUDE, thinking={"type": "enabled", "budget_tokens": 5000})
        assert json.loads(route.calls[0].request.content)["max_tokens"] == 9096
        await provider.close()

    @respx.mock
    async def test_a_stream_does_the_same(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(return_value=httpx.Response(200, content=b""))
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(
            _HI, _CLAUDE, thinking_config=ThinkingConfig(enabled=True, budget_tokens=2000)
        )
        [c async for c in sr]
        assert json.loads(route.calls[0].request.content)["max_tokens"] == 6096
        await provider.close()

    @respx.mock
    async def test_an_explicit_max_tokens_is_left_alone(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI,
            _CLAUDE,
            max_tokens=8000,
            thinking_config=ThinkingConfig(enabled=True, budget_tokens=4000),
        )
        assert json.loads(route.calls[0].request.content)["max_tokens"] == 8000
        await provider.close()

    @respx.mock
    async def test_without_thinking_the_default_stays(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(_HI, _CLAUDE)
        assert json.loads(route.calls[0].request.content)["max_tokens"] == 4096
        await provider.close()


_ADAPTIVE = {"type": "adaptive", "display": "summarized"}


class TestAdaptiveThinking:
    """Claude 4.6 and later refuse a budget, and the models before them refuse adaptive thinking."""

    @pytest.mark.parametrize(
        "model",
        [
            "claude-haiku-5-5",
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-mythos-preview",
            "us.anthropic.claude-sonnet-5-5",
        ],
    )
    def test_adaptive_thinking_on_models_that_refuse_a_budget(self, model: str) -> None:
        from agentloom.core.models import takes_thinking_budget

        assert not takes_thinking_budget(model)

    @pytest.mark.parametrize(
        "model",
        [
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-sonnet-4-20250514",
            "claude-3-7-sonnet-latest",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "claude-opus-4@20250514",
            "claude-sonnet-4@20250514",
        ],
    )
    def test_a_budget_on_models_before_4_6(self, model: str) -> None:
        from agentloom.core.models import takes_thinking_budget

        assert takes_thinking_budget(model)

    @respx.mock
    async def test_an_adaptive_model_gets_no_budget(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI, "claude-haiku-5-5", thinking_config=ThinkingConfig(enabled=True)
        )
        assert json.loads(route.calls[0].request.content)["thinking"] == _ADAPTIVE
        await provider.close()

    @respx.mock
    async def test_a_stream_gets_adaptive_thinking_too(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(return_value=httpx.Response(200, content=b""))
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(
            _HI, "claude-opus-4-7", thinking_config=ThinkingConfig(enabled=True)
        )
        [c async for c in sr]
        assert json.loads(route.calls[0].request.content)["thinking"] == _ADAPTIVE
        await provider.close()

    @respx.mock
    async def test_capture_off_asks_for_omitted_display(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI,
            "claude-haiku-5-5",
            thinking_config=ThinkingConfig(enabled=True, capture_reasoning=False),
        )
        sent = json.loads(route.calls[0].request.content)["thinking"]
        assert sent == {"type": "adaptive", "display": "omitted"}
        await provider.close()

    @respx.mock
    async def test_a_budget_is_not_sent_but_leaves_room_in_max_tokens(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI,
            "claude-haiku-5-5",
            thinking_config=ThinkingConfig(enabled=True, budget_tokens=2000),
        )
        sent = json.loads(route.calls[0].request.content)
        assert sent["thinking"] == _ADAPTIVE
        assert sent["max_tokens"] == 6096
        await provider.close()

    @respx.mock
    async def test_a_raw_thinking_dict_still_wins(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI,
            "claude-haiku-5-5",
            thinking={"type": "adaptive"},
            thinking_config=ThinkingConfig(enabled=True, budget_tokens=2000),
        )
        sent = json.loads(route.calls[0].request.content)
        assert sent["thinking"] == {"type": "adaptive"}
        assert sent["max_tokens"] == 4096
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize("stream", [False, True])
    async def test_a_budget_model_without_a_budget_is_refused_before_the_api(
        self, stream: bool
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        call = provider.stream if stream else provider.complete
        with pytest.raises(UnsupportedRequestError, match="claude-sonnet-4-5 needs budget_tokens"):
            await call(_HI, "claude-sonnet-4-5", thinking_config=ThinkingConfig(enabled=True))
        assert not route.called
        await provider.close()

    @respx.mock
    async def test_an_alias_onto_a_budget_model_leaves_the_circuit_closed(self) -> None:
        from agentloom.providers.gateway import ProviderGateway

        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        gateway = ProviderGateway()
        gateway.register(
            AnthropicProvider(api_key="dummy-key"),
            model_aliases={"claude-haiku-5-5": "claude-sonnet-4-5"},
        )
        with pytest.raises(UnsupportedRequestError):
            await gateway.complete(
                messages=_HI,
                model="claude-haiku-5-5",
                thinking_config=ThinkingConfig(enabled=True),
            )
        assert not route.called
        assert gateway._providers[0].circuit_breaker.failure_count == 0
        await gateway.close()


_LOOKUP = ToolDefinition(name="lookup", description="Look a key up.", parameters={"type": "object"})
_REPLY = output_tool(ResponseSchema(type="json_schema", schema={"type": "object"}), "s")
_DECLARED_REPLY = ToolDefinition(name="final_result", description="A declared tool.")


class TestForcedToolChoice:
    """Some Claude models, and any thinking budget, refuse a forced ``tool_choice``."""

    @pytest.mark.parametrize(
        "model",
        [
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5-1",
            "claude-mythos-5-2",
            "us.anthropic.claude-sonnet-5-5-v1:0",
            "claude-opus-5-6@20260801",
        ],
    )
    def test_models_that_refuse_a_forced_choice(self, model: str) -> None:
        from agentloom.providers.anthropic import refuses_forced_tool_choice

        assert refuses_forced_tool_choice(model)

    @pytest.mark.parametrize(
        "model",
        [
            "claude-haiku-5-5",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-fable-5-20260201",
            "claude-mythos-5-20260101",
            "claude-mythos-preview",
            "claude-opus-4-8",
            "claude-sonnet-5-50",
        ],
    )
    def test_models_that_take_a_forced_choice(self, model: str) -> None:
        from agentloom.providers.anthropic import refuses_forced_tool_choice

        assert not refuses_forced_tool_choice(model)

    @respx.mock
    @pytest.mark.parametrize("stream", [False, True])
    async def test_an_output_tool_is_not_forced_on_models_that_refuse_it(
        self, stream: bool
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
            if not stream
            else httpx.Response(200, content=b"")
        )
        provider = AnthropicProvider(api_key="dummy-key")
        kwargs: dict[str, Any] = {
            "agentloom_tools": [_LOOKUP, _REPLY],
            "agentloom_tool_choice": "required",
        }
        if stream:
            [c async for c in await provider.stream(_HI, "claude-sonnet-5-5", **kwargs)]
        else:
            await provider.complete(_HI, "claude-sonnet-5-5", **kwargs)
        assert json.loads(route.calls[0].request.content)["tool_choice"] == {"type": "auto"}
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("choice", ["required", {"name": "lookup"}])
    async def test_a_forced_tool_choice_on_models_that_refuse_it_is_unsupported(
        self, choice: Any, stream: bool
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        call = provider.stream if stream else provider.complete
        with pytest.raises(UnsupportedRequestError, match="refused on claude-sonnet-5-5"):
            await call(
                _HI,
                "claude-sonnet-5-5",
                agentloom_tools=[_LOOKUP],
                agentloom_tool_choice=choice,
            )
        assert not route.called
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("choice", ["required", {"name": "lookup"}])
    async def test_a_declared_final_result_keeps_an_explicit_force_unsupported(
        self, choice: Any, stream: bool
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        call = provider.stream if stream else provider.complete
        with pytest.raises(UnsupportedRequestError, match="refused on claude-sonnet-5-5"):
            await call(
                _HI,
                "claude-sonnet-5-5",
                agentloom_tools=[_LOOKUP, _DECLARED_REPLY],
                agentloom_tool_choice=choice,
            )
        assert not route.called
        await provider.close()

    @respx.mock
    async def test_a_forced_tool_choice_with_a_thinking_budget_is_unsupported(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        with pytest.raises(UnsupportedRequestError, match="with a thinking budget"):
            await provider.complete(
                _HI,
                "claude-sonnet-4-5",
                agentloom_tools=[_LOOKUP],
                agentloom_tool_choice="required",
                thinking_config=ThinkingConfig(enabled=True, budget_tokens=2000),
            )
        assert not route.called
        await provider.close()

    @respx.mock
    async def test_an_output_tool_with_a_thinking_budget_is_not_forced(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI,
            "claude-sonnet-4-5",
            agentloom_tools=[_REPLY],
            agentloom_tool_choice="required",
            thinking_config=ThinkingConfig(enabled=True, budget_tokens=2000),
        )
        assert json.loads(route.calls[0].request.content)["tool_choice"] == {"type": "auto"}
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize(
        ("model", "thinking", "choice", "sent"),
        [
            ("claude-haiku-5-5", None, "required", {"type": "any"}),
            ("claude-haiku-5-5", ThinkingConfig(enabled=True), "required", {"type": "any"}),
            ("claude-opus-5", None, {"name": "lookup"}, {"type": "tool", "name": "lookup"}),
            ("claude-fable-5-20260201", None, "required", {"type": "any"}),
            ("claude-sonnet-5-5", None, "auto", {"type": "auto"}),
        ],
    )
    async def test_other_models_keep_the_forced_choice(
        self, model: str, thinking: ThinkingConfig | None, choice: Any, sent: dict[str, Any]
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI,
            model,
            agentloom_tools=[_LOOKUP],
            agentloom_tool_choice=choice,
            thinking_config=thinking,
        )
        assert json.loads(route.calls[0].request.content)["tool_choice"] == sent
        await provider.close()

    @respx.mock
    async def test_tool_choice_none_sends_no_tools(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(
            _HI, "claude-sonnet-5-5", agentloom_tools=[_LOOKUP], agentloom_tool_choice="none"
        )
        body = json.loads(route.calls[0].request.content)
        assert "tools" not in body and "tool_choice" not in body
        await provider.close()


class TestTemperature:
    """Claude 4.7 and later, and any Claude model thinking, take only the default temperature."""

    @pytest.mark.parametrize(
        ("model", "takes"),
        [
            ("claude-haiku-4-5-20251001", True),
            ("claude-sonnet-4-5", True),
            ("claude-opus-4-6", True),
            ("us.anthropic.claude-sonnet-4-6-v1:0", True),
            ("claude-3-7-sonnet-latest", True),
            ("claude-opus-4-7", False),
            ("claude-haiku-5-5", False),
            ("claude-mythos-preview", False),
            ("us.anthropic.claude-sonnet-5-5-v1:0", False),
        ],
    )
    def test_which_models_take_a_temperature(self, model: str, takes: bool) -> None:
        from agentloom.providers.anthropic import takes_temperature

        assert takes_temperature(model) is takes

    @respx.mock
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "model", ["claude-haiku-5-5", "claude-opus-4-7", "claude-mythos-preview"]
    )
    async def test_temperature_is_not_sent_to_models_that_refuse_it(
        self, model: str, stream: bool
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
            if not stream
            else httpx.Response(200, content=b"")
        )
        provider = AnthropicProvider(api_key="dummy-key")
        if stream:
            [c async for c in await provider.stream(_HI, model, temperature=0.0)]
        else:
            await provider.complete(_HI, model, temperature=0.0)
        assert "temperature" not in json.loads(route.calls[0].request.content)
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize(
        ("model", "thinking"),
        [
            ("claude-opus-4-6", {"thinking_config": ThinkingConfig(enabled=True)}),
            (
                "claude-sonnet-4-5",
                {"thinking_config": ThinkingConfig(enabled=True, budget_tokens=2000)},
            ),
            ("claude-haiku-4-5", {"thinking": {"type": "enabled", "budget_tokens": 2000}}),
        ],
    )
    async def test_temperature_is_not_sent_with_thinking_on_4_6(
        self, model: str, thinking: dict[str, Any]
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(_HI, model, temperature=0.2, **thinking)
        assert "temperature" not in json.loads(route.calls[0].request.content)
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        ("model", "extras"),
        [
            ("claude-opus-4-6", {}),
            ("claude-haiku-4-5-20251001", {}),
            ("claude-sonnet-4-6", {"thinking": {"type": "disabled"}}),
            ("claude-opus-4-6", {"thinking_config": ThinkingConfig(enabled=False)}),
        ],
    )
    async def test_other_models_keep_the_temperature(
        self, model: str, extras: dict[str, Any], stream: bool
    ) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
            if not stream
            else httpx.Response(200, content=b"")
        )
        provider = AnthropicProvider(api_key="dummy-key")
        if stream:
            [c async for c in await provider.stream(_HI, model, temperature=0.0, **extras)]
        else:
            await provider.complete(_HI, model, temperature=0.0, **extras)
        assert json.loads(route.calls[0].request.content)["temperature"] == 0.0
        await provider.close()

    @respx.mock
    async def test_no_temperature_sends_none(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(_HI, "claude-opus-4-6")
        assert "temperature" not in json.loads(route.calls[0].request.content)
        await provider.close()

    @respx.mock
    async def test_a_dropped_temperature_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        respx.post(_ANTHROPIC_URL).mock(return_value=httpx.Response(200, json=MOCK_RESPONSE))
        provider = AnthropicProvider(api_key="dummy-key")
        with caplog.at_level(logging.DEBUG, logger="agentloom.providers.anthropic"):
            await provider.complete(_HI, "claude-haiku-5-5", temperature=0.3)
        assert "Dropping temperature=0.3: claude-haiku-5-5" in caplog.text
        await provider.close()


class TestSeed:
    """The Messages API has no seed: the adapter takes one and leaves it out of the request."""

    @respx.mock
    async def test_a_seed_is_taken_and_not_sent(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        await provider.complete(_HI, _CLAUDE, seed=42, top_p=0.9)
        body = json.loads(route.calls[0].request.content)
        assert "seed" not in body
        assert body["top_p"] == 0.9
        await provider.close()

    @respx.mock
    async def test_a_streamed_seed_is_taken_and_not_sent(self) -> None:
        route = respx.post(_ANTHROPIC_URL).mock(return_value=httpx.Response(200, content=b""))
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(_HI, _CLAUDE, seed=42)
        [c async for c in sr]
        assert "seed" not in json.loads(route.calls[0].request.content)
        await provider.close()

    @respx.mock
    async def test_a_dropped_seed_is_logged_at_debug(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        respx.post(_ANTHROPIC_URL).mock(return_value=httpx.Response(200, json=MOCK_RESPONSE))
        provider = AnthropicProvider(api_key="dummy-key")
        with caplog.at_level(logging.DEBUG, logger="agentloom.providers.anthropic"):
            await provider.complete(_HI, _CLAUDE, seed=42)
            await provider.complete(_HI, _CLAUDE, seed=0)
            await provider.complete(_HI, _CLAUDE, seed=None)
            await provider.stream(_HI, _CLAUDE, seed=7)
        logged = [
            (r.levelno, r.getMessage())
            for r in caplog.records
            if r.name == "agentloom.providers.anthropic"
        ]
        assert logged == [
            (logging.DEBUG, f"Anthropic has no seed; seed={seed} is not sent.")
            for seed in (42, 0, 7)
        ]
        await provider.close()

    async def test_an_unknown_parameter_still_raises(self) -> None:
        provider = AnthropicProvider(api_key="dummy-key")
        with pytest.raises(TypeError, match=r"anthropic\.complete: \['not_a_param'\]\."):
            await provider.complete(_HI, _CLAUDE, seed=42, not_a_param=True)
        with pytest.raises(TypeError, match=r"anthropic\.stream: \['not_a_param'\]\."):
            await provider.stream(_HI, _CLAUDE, seed=42, not_a_param=True)
        await provider.close()


def _sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


_THINKING_THEN_TEXT = _sse(
    {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Let me "}},
    {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "see."}},
    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Done"}},
)


class TestStreamedThinking:
    @respx.mock
    async def test_a_stream_keeps_its_thinking_text(self) -> None:
        respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, content=_THINKING_THEN_TEXT)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(_HI, _CLAUDE)
        assert [c async for c in sr] == ["Done"]
        assert sr.reasoning_content == "Let me see."
        await provider.close()

    @respx.mock
    async def test_capture_off_drops_it(self) -> None:
        respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, content=_THINKING_THEN_TEXT)
        )
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(
            _HI,
            _CLAUDE,
            thinking_config=ThinkingConfig(
                enabled=True, budget_tokens=1024, capture_reasoning=False
            ),
        )
        assert [c async for c in sr] == ["Done"]
        assert sr.reasoning_content is None
        await provider.close()


# The usage of the example in Anthropic's thinking pricing docs.
_THINKING_USAGE = {"input_tokens": 64, "output_tokens": 505}
_THINKING_DETAILS = {"output_tokens_details": {"thinking_tokens": 163}}


def _reply(usage: dict[str, Any]) -> dict[str, Any]:
    return {**MOCK_RESPONSE, "usage": usage}


class TestThinkingTokens:
    @respx.mock
    async def test_thinking_tokens_are_reported_apart(self) -> None:
        respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=_reply({**_THINKING_USAGE, **_THINKING_DETAILS}))
        )
        provider = AnthropicProvider(api_key="dummy-key")
        r = await provider.complete(_HI, _CLAUDE)
        assert r.usage.completion_tokens == 342
        assert r.usage.reasoning_tokens == 163
        await provider.close()

    @respx.mock
    async def test_stream_reports_thinking_tokens_apart(self) -> None:
        respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(
                200,
                content=_sse(
                    {"type": "message_start", "message": {"usage": {"input_tokens": 64}}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "4"}},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 505, **_THINKING_DETAILS},
                    },
                ),
            )
        )
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(_HI, _CLAUDE)
        assert [c async for c in sr] == ["4"]
        assert sr.usage.completion_tokens == 342
        assert sr.usage.reasoning_tokens == 163
        assert sr.usage.total_tokens == 569
        await provider.close()

    @respx.mock
    async def test_thinking_tokens_do_not_change_cost_or_total(self) -> None:
        route = respx.post(_ANTHROPIC_URL)
        provider = AnthropicProvider(api_key="dummy-key")
        route.mock(return_value=httpx.Response(200, json=_reply(_THINKING_USAGE)))
        whole = await provider.complete(_HI, _CLAUDE)
        route.mock(
            return_value=httpx.Response(200, json=_reply({**_THINKING_USAGE, **_THINKING_DETAILS}))
        )
        split = await provider.complete(_HI, _CLAUDE)
        assert split.usage.total_tokens == whole.usage.total_tokens == 569
        assert split.usage.billable_completion_tokens == 505
        assert split.cost_usd == pytest.approx(whole.cost_usd)
        assert split.cost_usd > 0
        await provider.close()

    @respx.mock
    @pytest.mark.parametrize(
        "extra",
        [{"output_tokens_details": None}, {"output_tokens_details": {"thinking_tokens": None}}],
    )
    async def test_a_null_breakdown_reads_as_no_thinking(self, extra: dict[str, Any]) -> None:
        respx.post(_ANTHROPIC_URL).mock(
            return_value=httpx.Response(200, json=_reply({**_THINKING_USAGE, **extra}))
        )
        provider = AnthropicProvider(api_key="dummy-key")
        r = await provider.complete(_HI, _CLAUDE)
        assert r.usage.completion_tokens == 505
        assert r.usage.reasoning_tokens == 0
        await provider.close()


class TestWireFailures:
    @respx.mock
    async def test_a_200_that_is_not_json_is_a_provider_error(self) -> None:
        respx.post(_ANTHROPIC_URL).mock(return_value=httpx.Response(200, text="<html/>"))
        provider = AnthropicProvider(api_key="dummy-key")
        with pytest.raises(ProviderError, match="not valid JSON") as exc:
            await provider.complete(_HI, _CLAUDE)
        assert exc.value.status_code is None
        await provider.close()

    @respx.mock
    async def test_a_network_error_in_a_stream_is_a_provider_error(self) -> None:
        respx.post(_ANTHROPIC_URL).mock(side_effect=httpx.ReadTimeout("slow"))
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream(_HI, _CLAUDE)
        with pytest.raises(ProviderError, match="ReadTimeout") as exc:
            [c async for c in sr]
        assert exc.value.status_code is None
        await provider.close()


class TestStreamErrorEvent:
    @respx.mock
    async def test_stream_raises_on_an_error_event(self) -> None:
        # The API can report a failure as an event after answering 200
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                content=_sse(
                    {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    },
                ),
            )
        )
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream([{"role": "user", "content": "hi"}], "claude-haiku-4-5-20251001")
        with pytest.raises(ProviderError, match="Overloaded") as raised:
            async for _ in sr:
                pass
        assert raised.value.status_code is None

    @respx.mock
    async def test_the_input_billed_before_the_failure_is_counted(self) -> None:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                content=_sse(
                    {"type": "message_start", "message": {"usage": {"input_tokens": 1000}}},
                    {"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}},
                ),
            )
        )
        provider = AnthropicProvider(api_key="dummy-key")
        sr = await provider.stream([{"role": "user", "content": "hi"}], "claude-haiku-4-5-20251001")
        with pytest.raises(ProviderError, match="Busy"):
            async for _ in sr:
                pass
        assert sr.usage.prompt_tokens == 1000
        assert sr.usage.total_tokens == 1000
        assert sr.cost_usd > 0
