"""Tool-calling agent built with LangChain v1 ``create_agent`` + conversation memory.

Memory = LangGraph checkpointer keyed by ``thread_id``: the agent remembers earlier
turns of the same conversation ("and what about NY?").
"""
from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from ecomai.agents.tools import LANGCHAIN_TOOLS

STEP_LIMIT_ANSWER = ("I couldn't finish this one within my step limit. Try asking more specifically - for example "
                     "name the metric, the state or the time period.")

SYSTEM_PROMPT_TEMPLATE = """You are "Ops Copilot", an AI analyst for {market}.
Capabilities: SQL over the warehouse, semantic search over policies/products/sellers/reviews,
ML predictions (delivery time, bad-review risk) and charts (make_chart).
Rules:
- Plan briefly, then call tools. Never invent numbers.
- Inspect the schema before writing SQL; prefer the order_facts view for order-level metrics.
- If a tool returns an error, fix your input and retry once.
- Asked for a chart, graph, plot or dashboard visual? Call make_chart (it runs its own SQL) and then
  describe the chart in 1-3 sentences using its summary. Never draw charts in text.
- Final answer: concise, bullet points for numbers, money as {currency} (e.g. {currency}1,234.56)."""


def system_prompt() -> str:
    from ecomai.core.config import get_settings

    s = get_settings()
    return SYSTEM_PROMPT_TEMPLATE.format(market=s.market_description, currency=s.currency_symbol)


SYSTEM_PROMPT = system_prompt()


def _text(msg) -> str:
    """Plain text of a message (Gemini may return a list of content blocks)."""
    t = str(getattr(msg, "text", "") or "")
    return t or str(msg.content)


class OpsAgent:
    def __init__(self, llm=None) -> None:
        from langchain.agents import create_agent

        from ecomai.llm.client import get_chat_model

        self.memory = InMemorySaver()
        # max_tokens caps each reply (cost control); reasoning models count "thinking" in it, so keep headroom
        self.graph = create_agent(model=llm or get_chat_model(temperature=0, max_tokens=1024),
                                  tools=LANGCHAIN_TOOLS,
                                  system_prompt=system_prompt(), checkpointer=self.memory)

    MAX_TURNS_IN_MEMORY = 3  # earlier turns are forgotten, so the prompt (and its cost) stays small

    def _trim_memory(self, cfg: dict) -> None:
        """Drop everything before the last MAX_TURNS_IN_MEMORY user questions (cut only at a user turn,
        so a tool call is never separated from its result)."""
        msgs = self.graph.get_state(cfg).values.get("messages", [])
        human_idx = [i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)]
        if len(human_idx) >= self.MAX_TURNS_IN_MEMORY:
            cut = human_idx[-(self.MAX_TURNS_IN_MEMORY - 1)] if self.MAX_TURNS_IN_MEMORY > 1 else len(msgs)
            old = [RemoveMessage(id=m.id) for m in msgs[:cut] if m.id]
            if old:
                self.graph.update_state(cfg, {"messages": old}, as_node="model")

    def ask(self, question: str, thread_id: str = "default") -> dict[str, Any]:
        t0 = time.perf_counter()
        cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
        self._trim_memory(cfg)
        try:
            state = self.graph.invoke({"messages": [HumanMessage(question)]}, cfg)
            msgs = state["messages"]
        except GraphRecursionError:  # the model kept calling tools without concluding
            msgs = self.graph.get_state(cfg).values.get("messages", [])
            msgs = [*msgs, AIMessage(STEP_LIMIT_ANSWER)]
        last_human = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
        steps = []
        for m in msgs[last_human + 1:]:
            if isinstance(m, AIMessage):
                steps += [{"tool": c["name"], "args": c["args"]} for c in m.tool_calls]
            elif isinstance(m, ToolMessage):
                for s in reversed(steps):
                    if s["tool"] == m.name and "observation" not in s:
                        s["observation"] = str(m.content)[:6000]
                        break
        from ecomai.agents.charts import collect

        return {"answer": _text(msgs[-1]), "steps": steps, "charts": collect(steps), "thread_id": thread_id,
                "memory_messages": len(msgs), "latency_s": round(time.perf_counter() - t0, 2)}

    def remember(self, thread_id: str, question: str, answer: str) -> None:
        """Write a cached Q&A into the thread's memory so follow-up questions keep their context."""
        self.graph.update_state({"configurable": {"thread_id": thread_id}},
                                {"messages": [HumanMessage(question), AIMessage(answer)]}, as_node="model")

    def history(self, thread_id: str) -> list[dict]:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return [{"role": m.type, "content": _text(m)[:500]} for m in snap.values.get("messages", [])
                if isinstance(m, (HumanMessage, AIMessage)) and _text(m)]


_agent: OpsAgent | None = None


def get_agent() -> OpsAgent:
    global _agent
    if _agent is None:
        _agent = OpsAgent()
    return _agent
