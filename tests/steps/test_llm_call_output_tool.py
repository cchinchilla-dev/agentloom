"""A turn with both ``tools`` and a schema replies through the output tool."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx
import pytest
import respx
from pydantic import BaseModel, Field

from agentloom.core.models import (
    Conversation,
    Message,
    ResponseSchema,
    StepDefinition,
    StepType,
    ToolDefinition,
)
from agentloom.core.results import StepResult, StepStatus
from agentloom.core.state import StateManager
from agentloom.exceptions import StepError
from agentloom.providers.anthropic import AnthropicProvider
from agentloom.providers.base import ProviderResponse, ToolCall
from agentloom.providers.gateway import ProviderGateway
from agentloom.steps._structured import OUTPUT_TOOL_REMINDER
from agentloom.steps._tools import INVALID_ARGUMENTS
from agentloom.steps.base import StepContext
from agentloom.steps.llm_call import LLMCallStep
from agentloom.tools.base import BaseTool
from agentloom.tools.registry import ToolRegistry

_ADD = ToolDefinition(
    name="add",
    description="Add two integers.",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
)
_SUM = ResponseSchema(
    type="json_schema",
    schema={
        "type": "object",
        "properties": {"total": {"type": "integer"}},
        "required": ["total"],
    },
)


class Total(BaseModel):
    """The reply of the pydantic-mode tests, loaded by dotted path."""

    total: int


class Invoice(BaseModel):
    """A reply with an alias, defaults and a date, loaded by dotted path."""

    amount: int = Field(alias="total")
    currency: str = "EUR"
    issued: date = date(2026, 1, 1)


class _Add(BaseTool):
    name = "add"
    description = "Add two integers."
    parameters_schema = _ADD.parameters

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return kwargs["a"] + kwargs["b"]


class _Gateway:
    """A gateway that answers ``complete()`` from a script and keeps what each call sent."""

    def __init__(self, *turns: ProviderResponse) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._turns.pop(0)


def _turn(content: str = "", *calls: ToolCall, cost: float = 0.0) -> ProviderResponse:
    return ProviderResponse(
        content=content, model="m", provider="openai", tool_calls=list(calls), cost_usd=cost
    )


def _final(n: int, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"f{n}", name="final_result", arguments=arguments)


def _add(n: int, a: int, b: int) -> ToolCall:
    return ToolCall(id=f"a{n}", name="add", arguments={"a": a, "b": b})


class _Typed(LLMCallStep):
    """An llm_call executor with an output schema, so it replies through the output tool."""

    def __init__(self, schema: ResponseSchema = _SUM) -> None:
        self.schema = schema

    def _output_schema(self, step: StepDefinition) -> ResponseSchema | None:
        return self.schema


def _step(*, iterations: int = 4, **fields: Any) -> StepDefinition:
    return StepDefinition(
        id="s",
        type=StepType.LLM_CALL,
        prompt="Add 2 and 3.",
        tools=[_ADD],
        max_tool_iterations=iterations,
        output="reply",
        **fields,
    )


async def _run(
    step: StepDefinition,
    gateway: _Gateway | ProviderGateway,
    *,
    executor: LLMCallStep | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[StepResult, StateManager, _Add]:
    tool = _Add()
    registry = ToolRegistry()
    registry.register(tool)
    manager = StateManager(state)
    context = StepContext(
        step_definition=step,
        state_manager=manager,
        provider_gateway=gateway,
        tool_registry=registry,
    )
    result = await (executor or _Typed()).execute(context)
    return result, manager, tool


def _tool_results(call: dict[str, Any]) -> list[dict[str, Any]]:
    return [m for m in call["messages"] if m["role"] == "tool"]


class TestOutputTool:
    async def test_reply_comes_through_the_output_tool(self) -> None:
        gateway = _Gateway(_turn("", _final(1, total=5), cost=0.25))
        result, state, tool = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert result.output == '{"total": 5}'
        assert result.cost_usd == 0.25
        assert await state.get("reply") == {"total": 5}
        assert tool.calls == []
        (call,) = gateway.calls
        names = [t.name for t in call["agentloom_tools"]]
        assert names == ["add", "final_result"]
        assert call["agentloom_tools"][1].parameters["required"] == ["total"]
        assert call["agentloom_tool_choice"] == "required"
        assert "agentloom_response_schema" not in call

    async def test_tools_run_before_the_reply(self) -> None:
        gateway = _Gateway(
            _turn("", _add(1, 2, 3), cost=0.1),
            _turn("", _final(2, total=5), cost=0.2),
        )
        result, state, tool = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert tool.calls == [{"a": 2, "b": 3}]
        assert result.cost_usd == pytest.approx(0.3)
        assert await state.get("reply") == {"total": 5}
        assert _tool_results(gateway.calls[1]) == [
            {"role": "tool", "tool_call_id": "a1", "content": "5"}
        ]

    async def test_invalid_arguments_go_back_as_the_tool_error(self) -> None:
        gateway = _Gateway(
            _turn("", _final(1, total="five")),
            _turn("", _final(2, total=5)),
        )
        result, state, _ = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"total": 5}
        (sent,) = _tool_results(gateway.calls[1])
        assert sent["tool_call_id"] == "f1"
        assert sent["content"].startswith("The arguments of final_result failed validation.")
        assert "'five' is not of type 'integer'" in sent["content"]

    async def test_other_calls_run_next_to_an_invalid_reply(self) -> None:
        gateway = _Gateway(
            _turn("", _final(1), _add(1, 1, 1)),
            _turn("", _final(2, total=2)),
        )
        result, _, tool = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert tool.calls == [{"a": 1, "b": 1}]
        sent = _tool_results(gateway.calls[1])
        assert [m["tool_call_id"] for m in sent] == ["f1", "a1"]
        assert "'total' is a required property" in sent[0]["content"]
        assert sent[1]["content"] == "2"

    async def test_other_calls_run_next_to_a_valid_reply(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3), _final(1, total=5)))
        result, state, tool = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert tool.calls == [{"a": 2, "b": 3}]
        assert await state.get("reply") == {"total": 5}
        assert len(gateway.calls) == 1

    async def test_the_first_valid_reply_is_kept(self) -> None:
        gateway = _Gateway(
            _turn("", _final(1, total="five"), _final(2, total=5), _final(3, total=7))
        )
        result, state, _ = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"total": 5}
        assert len(gateway.calls) == 1

    async def test_a_reply_next_to_a_failed_call_is_sent_back(self) -> None:
        lookup = ToolCall(id="u1", name="lookup", arguments={})
        gateway = _Gateway(
            _turn("", _final(1, total="five"), _final(2, total=5), lookup, cost=0.1),
            _turn("", _final(3, total=6), cost=0.2),
        )
        result, state, _ = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"total": 6}
        assert result.cost_usd == pytest.approx(0.3)
        invalid, unused, failed = _tool_results(gateway.calls[1])
        assert invalid["tool_call_id"] == "f1"
        assert "'five' is not of type 'integer'" in invalid["content"]
        assert unused == {
            "role": "tool",
            "tool_call_id": "f2",
            "content": "Not used: another call of this response failed. "
            "Call final_result again once you have read its result.",
        }
        assert failed["tool_call_id"] == "u1"
        assert failed["content"].startswith("tool 'lookup' not registered")

    async def test_a_reply_next_to_a_failed_call_at_the_cap_fails_for_good(self) -> None:
        lookup = ToolCall(id="u1", name="lookup", arguments={})
        gateway = _Gateway(_turn("", lookup, _final(1, total=5)))
        result, state, _ = await _run(_step(iterations=1), gateway)

        assert result.status == StepStatus.FAILED
        assert result.error == "Step 's': No valid 'final_result' call within 1 model calls"
        assert await state.get("reply") is None

    def test_the_reminder_names_the_tool(self) -> None:
        assert OUTPUT_TOOL_REMINDER == (
            "Reply by calling the final_result tool, with your reply as its arguments."
        )

    async def test_a_text_reply_is_sent_back_for_the_tool(self) -> None:
        gateway = _Gateway(_turn("It is 5."), _turn("", _final(2, total=5)))
        result, state, _ = await _run(_step(), gateway)

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"total": 5}
        assert gateway.calls[1]["messages"][-2:] == [
            {"role": "assistant", "content": "It is 5."},
            {"role": "user", "content": OUTPUT_TOOL_REMINDER},
        ]

    async def test_no_valid_reply_within_the_cap_fails_for_good(self) -> None:
        gateway = _Gateway(_turn("It is 5."), _turn("", _final(2, total="x")))
        result, state, _ = await _run(_step(iterations=2), gateway)

        assert result.status == StepStatus.FAILED
        assert result.error == "Step 's': No valid 'final_result' call within 2 model calls"
        assert result.error_classification == "permanent"
        assert await state.get("reply") is None

    async def test_pydantic_reply_is_the_model_instance(self) -> None:
        schema = ResponseSchema(type="pydantic", model=f"{__name__}.Total")
        gateway = _Gateway(_turn("", _final(1, total=5)))
        result, state, _ = await _run(_step(), gateway, executor=_Typed(schema))

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == Total(total=5)
        parameters = gateway.calls[0]["agentloom_tools"][1].parameters
        assert parameters["properties"]["total"]["type"] == "integer"
        assert parameters["additionalProperties"] is False

    async def test_json_object_takes_any_object(self) -> None:
        gateway = _Gateway(_turn("", _final(1, anything=[1, 2])))
        result, state, _ = await _run(
            _step(), gateway, executor=_Typed(ResponseSchema(type="json_object"))
        )

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"anything": [1, 2]}
        assert gateway.calls[0]["agentloom_tools"][1].parameters == {"type": "object"}

    async def test_a_schema_with_properties_and_no_type_is_an_object(self) -> None:
        schema = ResponseSchema(
            type="json_schema",
            schema={"properties": {"x": {"type": "string"}}, "required": ["x"]},
        )
        gateway = _Gateway(_turn("", _final(1, x="1")))
        result, state, _ = await _run(_step(), gateway, executor=_Typed(schema))

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"x": "1"}
        parameters = gateway.calls[0]["agentloom_tools"][1].parameters
        assert (parameters["type"], parameters["additionalProperties"]) == ("object", False)

    async def test_arguments_that_are_no_json_go_back_instead_of_an_empty_reply(self) -> None:
        """A reply cut short at the token limit is not ``{}``, which json_object takes."""
        gateway = _Gateway(
            _turn("", _final(1, **{INVALID_ARGUMENTS: '{"anything": [1,'})),
            _turn("", _final(2, anything=[1, 2])),
        )
        result, state, _ = await _run(
            _step(), gateway, executor=_Typed(ResponseSchema(type="json_object"))
        )

        assert await state.get("reply") == {"anything": [1, 2]}
        (sent,) = _tool_results(gateway.calls[1])
        assert sent["content"].startswith(
            "The arguments of final_result failed validation. Errors:\n"
            """not valid JSON: '{"anything": [1,'"""
        )

    @pytest.mark.parametrize(("name", "pointer"), [("Node", "Node"), ("A/B", "A~1B")])
    async def test_a_schema_whose_root_is_a_ref_is_its_definition(
        self, name: str, pointer: str
    ) -> None:
        """Pydantic's schema of a model that contains itself: its ``$defs`` stay."""
        ref = f"#/$defs/{pointer}"
        node = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "children": {"type": "array", "items": {"$ref": ref}},
            },
            "required": ["name", "children"],
        }
        schema = ResponseSchema(type="json_schema", schema={"$defs": {name: node}, "$ref": ref})
        gateway = _Gateway(
            _turn("", _final(1, name="root", children=[{"name": "leaf", "children": []}]))
        )
        result, state, _ = await _run(_step(), gateway, executor=_Typed(schema))

        assert result.status == StepStatus.SUCCESS
        assert (await state.get("reply"))["children"][0]["name"] == "leaf"
        parameters = gateway.calls[0]["agentloom_tools"][1].parameters
        assert parameters["type"] == "object" and "$ref" not in parameters
        assert parameters["properties"]["children"]["items"] == {"$ref": ref}
        assert name in parameters["$defs"]

    async def test_a_schema_that_is_no_object_names_the_step_once(self) -> None:
        schema = ResponseSchema(type="json_schema", schema={"type": "array"})
        result, _, _ = await _run(_step(), _Gateway(), executor=_Typed(schema))

        assert result.error == (
            "Step 's': a schema delivered through the 'final_result' tool must describe an object."
        )

    @pytest.mark.parametrize(
        "schema",
        [
            ResponseSchema(type="json_schema", schema={"type": "array"}),
            ResponseSchema(type="pydantic", model="tests.steps.nowhere.Model"),
        ],
    )
    async def test_a_schema_the_tool_cannot_carry_fails_for_good(
        self, schema: ResponseSchema
    ) -> None:
        gateway = _Gateway()
        result, _, _ = await _run(_step(), gateway, executor=_Typed(schema))

        assert result.status == StepStatus.FAILED
        assert result.error_classification == "permanent"
        assert gateway.calls == []

    async def test_a_pydantic_model_that_fails_to_load_at_validation_fails_for_good(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agentloom.core.models import ResponseSchemaConfigError

        def _broken(*_a: Any) -> Any:
            raise ResponseSchemaConfigError("model vanished")

        monkeypatch.setattr("agentloom.steps._structured.validate_parsed", _broken)
        result, _, _ = await _run(_step(), _Gateway(_turn("", _final(1, total=5))))

        assert result.status == StepStatus.FAILED
        assert result.error == "Step 's': model vanished"
        assert result.error_classification == "permanent"

    @pytest.mark.parametrize("choice", ["required", "none"])
    async def test_a_tool_choice_other_than_auto_is_kept(self, choice: str) -> None:
        gateway = _Gateway(_turn("", _final(1, total=5)))
        await _run(_step(tool_choice=choice), gateway)

        assert gateway.calls[0]["agentloom_tool_choice"] == choice

    @respx.mock
    async def test_an_output_tool_is_not_forced_on_claude_models_that_refuse_it(self) -> None:
        usage = {"input_tokens": 5, "output_tokens": 3}
        text = {"content": [{"type": "text", "text": "It is 5."}], "usage": usage}
        reply = {
            "content": [
                {"type": "tool_use", "id": "t1", "name": "final_result", "input": {"total": 5}}
            ],
            "stop_reason": "tool_use",
            "usage": usage,
        }
        route = respx.post("https://api.anthropic.com/v1/messages").mock(
            side_effect=[httpx.Response(200, json=text), httpx.Response(200, json=reply)]
        )
        gateway = ProviderGateway()
        gateway.register(AnthropicProvider(api_key="k"))
        result, state, _ = await _run(_step(model="claude-sonnet-5-5"), gateway)

        assert result.status == StepStatus.SUCCESS
        assert await state.get("reply") == {"total": 5}
        sent = [json.loads(call.request.content)["tool_choice"] for call in route.calls]
        assert sent == [{"type": "auto"}, {"type": "auto"}]
        await gateway.close()

    async def test_conversation_keeps_the_reply_as_json(self) -> None:
        gateway = _Gateway(_turn("", _final(1, total=5)))
        result, state, _ = await _run(_step(conversation="chat", speaker="calc"), gateway)

        assert result.status == StepStatus.SUCCESS
        chat = Conversation.model_validate(await state.get("chat"))
        assert chat.messages[-1] == Message(role="assistant", content='{"total": 5}', name="calc")

    async def test_conversation_keeps_the_validated_reply(self) -> None:
        """The kept reply has its defaults, under the field names its schema gave the model."""
        schema = ResponseSchema(type="pydantic", model=f"{__name__}.Invoice")
        gateway = _Gateway(_turn("", _final(1, total=5)))
        result, state, _ = await _run(_step(conversation="chat"), gateway, executor=_Typed(schema))

        assert await state.get("reply") == Invoice(total=5)
        assert result.output == '{"total": 5, "currency": "EUR", "issued": "2026-01-01"}'
        chat = Conversation.model_validate(await state.get("chat"))
        assert (
            chat.messages[-1].content == '{"total": 5, "currency": "EUR", "issued": "2026-01-01"}'
        )

    async def test_the_reply_json_keeps_its_text_as_written(self) -> None:
        gateway = _Gateway(_turn("", _final(1, answer='Désolé, "non"')))
        _, state, _ = await _run(
            _step(conversation="chat"), gateway, executor=_Typed(ResponseSchema(type="json_object"))
        )

        chat = Conversation.model_validate(await state.get("chat"))
        assert chat.messages[-1].content == '{"answer": "Désolé, \\"non\\""}'

    async def test_a_registry_is_needed_only_for_calls_it_runs(self) -> None:
        gateway = _Gateway(_turn("", _final(1)), _turn("", _final(2, total=5)))
        context = StepContext(
            step_definition=_step(), state_manager=StateManager(), provider_gateway=gateway
        )
        result = await _Typed().execute(context)

        assert result.status == StepStatus.SUCCESS

    async def test_without_an_output_schema_final_result_is_a_tool_like_any(self) -> None:
        class _FinalResult(BaseTool):
            name = "final_result"

            async def execute(self, **kwargs: Any) -> Any:
                return "ran"

        registry = ToolRegistry()
        registry.register(_FinalResult())
        gateway = _Gateway(_turn("", _final(1, total=5)), _turn("done"))
        step = StepDefinition(
            id="s",
            type=StepType.LLM_CALL,
            prompt="hi",
            tools=[ToolDefinition(name="final_result")],
            output="reply",
        )
        context = StepContext(
            step_definition=step,
            state_manager=StateManager(),
            provider_gateway=gateway,
            tool_registry=registry,
        )
        result = await LLMCallStep().execute(context)

        assert result.output == "done"
        assert _tool_results(gateway.calls[1])[0]["content"] == "ran"
        assert [t.name for t in gateway.calls[0]["agentloom_tools"]] == ["final_result"]


class _Hooked(LLMCallStep):
    """An executor with a one-message turn budget that refuses replies mentioning ``nope``."""

    def _apply_memory(self, conversation: Conversation) -> None:
        conversation.token_budget, conversation.trim_policy = 20, "drop_oldest"

    def _accept(self, step: StepDefinition, response: ProviderResponse) -> None:
        if "nope" in response.content:
            raise StepError(step.id, "refused", is_retryable=False)


class TestHooks:
    _CHAT = {
        "messages": [
            {"role": "user", "content": "old question " * 40},
            {"role": "assistant", "content": "old answer " * 40},
        ],
        "token_budget": 5000,
        "trim_policy": "drop_pairs",
    }

    async def test_a_turn_budget_trims_without_being_stored(self) -> None:
        step = StepDefinition(id="s", type=StepType.LLM_CALL, prompt="hi", conversation="chat")
        gateway = _Gateway(_turn("hello"))
        result, state, _ = await _run(step, gateway, executor=_Hooked(), state={"chat": self._CHAT})

        assert result.status == StepStatus.SUCCESS
        sent = gateway.calls[0]["messages"]
        assert [m["content"] for m in sent] == ["hi"]
        chat = Conversation.model_validate(await state.get("chat"))
        assert (chat.token_budget, chat.trim_policy) == (5000, "drop_pairs")

    async def test_a_refused_reply_writes_nothing(self) -> None:
        step = StepDefinition(
            id="s", type=StepType.LLM_CALL, prompt="hi", conversation="chat", output="reply"
        )
        result, state, _ = await _run(
            step, _Gateway(_turn("nope")), executor=_Hooked(), state={"chat": self._CHAT}
        )

        assert result.status == StepStatus.FAILED
        assert result.error == "Step 's': refused"
        assert result.error_classification == "permanent"
        assert await state.get("reply") is None
        assert await state.get("chat") == self._CHAT

    async def test_plain_llm_call_keeps_its_behaviour(self) -> None:
        step = StepDefinition(
            id="s", type=StepType.LLM_CALL, prompt="hi", conversation="chat", output="reply"
        )
        result, state, _ = await _run(
            step, _Gateway(_turn("nope")), executor=LLMCallStep(), state={"chat": self._CHAT}
        )

        assert result.status == StepStatus.SUCCESS
        chat = Conversation.model_validate(await state.get("chat"))
        assert [m.content for m in chat.messages][-2:] == ["hi", "nope"]
        assert json.dumps(await state.get("reply")) == '"nope"'


class TestToolLoopLimits:
    """A forced ``tool_choice`` applies once; the reply at the cap runs no tools."""

    @staticmethod
    async def _plain(
        step: StepDefinition, gateway: _Gateway
    ) -> tuple[StepResult, StateManager, _Add]:
        return await _run(step, gateway, executor=LLMCallStep())

    @pytest.mark.parametrize("choice", ["required", {"name": "add"}])
    async def test_a_forced_choice_applies_to_the_first_call_only(self, choice: Any) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)), _turn("", _add(2, 3, 4)), _turn("done"))
        result, _, tool = await self._plain(_step(tool_choice=choice), gateway)

        sent = [c["agentloom_tool_choice"] for c in gateway.calls]
        assert sent == [choice, "auto", "auto"]
        assert result.output == "done"
        assert len(tool.calls) == 2

    @pytest.mark.parametrize("choice", ["auto", "none"])
    async def test_other_choices_stay_as_they_are(self, choice: str) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)), _turn("done"))
        await self._plain(_step(tool_choice=choice), gateway)

        assert [c["agentloom_tool_choice"] for c in gateway.calls] == [choice, choice]

    async def test_the_output_tool_stays_forced(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)), _turn("", _final(2, total=5)))
        await _run(_step(), gateway)

        assert [c["agentloom_tool_choice"] for c in gateway.calls] == ["required", "required"]

    async def test_the_tools_of_the_reply_at_the_cap_do_not_run(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)), _turn("partial", _add(2, 4, 5)))
        result, state, tool = await self._plain(_step(iterations=2), gateway)

        assert tool.calls == [{"a": 2, "b": 3}]
        assert result.status == StepStatus.SUCCESS
        assert result.output == "partial"
        assert result.prompt_metadata is not None
        assert result.prompt_metadata.finish_reason == "max_tool_iterations"
        assert await state.get("reply") == "partial"

    async def test_with_one_iteration_no_tool_runs(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)))
        _, _, tool = await self._plain(_step(iterations=1, tool_choice="required"), gateway)

        assert tool.calls == []

    async def test_with_no_reply_at_the_cap_the_tools_do_not_run(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)))
        result, _, tool = await _run(_step(iterations=1), gateway)

        assert result.status == StepStatus.FAILED
        assert tool.calls == []

    async def test_a_reply_at_the_cap_still_waits_on_its_tools(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3), _final(1, total=5)))
        result, _, tool = await _run(_step(iterations=1), gateway)

        assert result.status == StepStatus.SUCCESS
        assert tool.calls == [{"a": 2, "b": 3}]

    @pytest.mark.parametrize("choice", ["required", {"name": "add"}])
    async def test_a_forced_choice_with_no_answer_says_so(self, choice: Any) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)), _turn("", _add(2, 3, 4)))
        result, _, _ = await self._plain(_step(iterations=2, tool_choice=choice), gateway)

        assert result.prompt_metadata is not None
        assert result.prompt_metadata.finish_reason == "max_tool_iterations_no_answer"

    async def test_auto_with_no_answer_is_a_plain_cap(self) -> None:
        gateway = _Gateway(_turn("", _add(1, 2, 3)), _turn("", _add(2, 3, 4)))
        result, _, _ = await self._plain(_step(iterations=2), gateway)

        assert result.prompt_metadata is not None
        assert result.prompt_metadata.finish_reason == "max_tool_iterations"
