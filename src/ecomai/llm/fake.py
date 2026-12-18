"""Deterministic scripted chat model for unit tests / CI (no API key, no cost)."""
from __future__ import annotations

from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted AIMessages in order (cycling); supports tools + structured output."""

    responses: list[AIMessage] = []
    structured: dict[str, Callable[[Any], Any]] = {}
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self.responses[self.index % len(self.responses)] if self.responses else AIMessage("ok")
        # a fresh message each turn (new id, new tool-call ids), like a real model
        n = self.index
        msg = msg.model_copy(update={"id": None, "tool_calls": [
            {**tc, "id": f"{tc.get('id') or 'call'}_{n}"} for tc in getattr(msg, "tool_calls", []) or []]})
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):  # noqa: D401 - tools are ignored, script decides
        return self

    def with_structured_output(self, schema, **kwargs):
        fn = self.structured[schema.__name__]
        return RunnableLambda(lambda inp: fn(inp))
