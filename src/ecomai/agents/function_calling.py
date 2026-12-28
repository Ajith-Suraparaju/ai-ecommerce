"""A ReAct-style agent written *from scratch* on the raw Gemini function-calling API.

No framework: this shows exactly what LangChain/LangGraph automate -
    reason -> choose tool(s) -> execute -> feed observations back -> repeat -> answer.
"""
from __future__ import annotations

import json
import time
from typing import Any

from ecomai.agents.charts import collect as collect_charts
from ecomai.agents.tools import LANGCHAIN_TOOLS, TOOLS_BY_NAME
from ecomai.llm.client import get_gemini

SYSTEM = (
    "You are an e-commerce operations analyst agent. Think step by step. Use tools to get facts; "
    "never guess numbers. For SQL, inspect the schema first. When done, give a short answer with "
    "the key numbers."
)


def _declarations():
    from google.genai import types

    return [types.FunctionDeclaration(name=t.name, description=t.description,
                                      parameters_json_schema=t.args_schema.model_json_schema())
            for t in LANGCHAIN_TOOLS]


def run_function_calling_agent(question: str, max_steps: int = 8) -> dict[str, Any]:
    """Dispatch to the provider's native tool-calling format."""
    from ecomai.core.config import get_settings

    if get_settings().llm_provider == "openrouter":
        return run_openai_style_agent(question, max_steps)
    return run_gemini_agent(question, max_steps)


def _openai_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                              "parameters": t.args_schema.model_json_schema()}}
            for t in LANGCHAIN_TOOLS]


def run_openai_style_agent(question: str, max_steps: int = 8, client=None) -> dict[str, Any]:
    """The same ReAct loop in the OpenAI / OpenRouter tool-calling format:
    assistant message with tool_calls -> run each tool -> {"role": "tool", "tool_call_id": ...} -> repeat."""
    llm = client or get_gemini()  # OpenRouterClient when LLM_PROVIDER=openrouter
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    trace: list[dict] = []
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        req = llm._request(messages, temperature=0, tools=_openai_tools())
        msg = llm.raw.chat.completions.create(**req).choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            return {"answer": msg.content or "", "steps": trace, "charts": collect_charts(trace), "n_steps": step,
                    "latency_s": round(time.perf_counter() - t0, 2)}
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in calls]})
        for c in calls:  # several tools may be requested at once
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            fn = TOOLS_BY_NAME.get(c.function.name)
            observation = fn(**args) if fn else json.dumps({"error": f"unknown tool {c.function.name}"})
            trace.append({"step": step, "tool": c.function.name, "args": args, "observation": observation[:6000]})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": observation})
    return {"answer": "Stopped: step limit reached.", "steps": trace, "n_steps": max_steps,
            "latency_s": round(time.perf_counter() - t0, 2)}


def run_gemini_agent(question: str, max_steps: int = 8) -> dict[str, Any]:
    from google.genai import types

    gem = get_gemini()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0,
        tools=[types.Tool(function_declarations=_declarations())],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents: list = [types.Content(role="user", parts=[types.Part(text=question)])]
    trace: list[dict] = []
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        resp = gem.raw.models.generate_content(model=gem.model, contents=contents, config=config)
        contents.append(resp.candidates[0].content)  # keep model turn (incl. thought signatures)
        calls = resp.function_calls or []
        if not calls:
            return {"answer": resp.text, "steps": trace, "charts": collect_charts(trace), "n_steps": step,
                    "latency_s": round(time.perf_counter() - t0, 2)}
        parts = []
        for fc in calls:  # Gemini can request several tools in parallel
            args = dict(fc.args or {})
            fn = TOOLS_BY_NAME.get(fc.name)
            observation = fn(**args) if fn else json.dumps({"error": f"unknown tool {fc.name}"})
            trace.append({"step": step, "tool": fc.name, "args": args, "observation": observation[:6000]})
            parts.append(types.Part.from_function_response(name=fc.name, response={"result": observation}))
        contents.append(types.Content(role="user", parts=parts))
    return {"answer": "Stopped: step limit reached.", "steps": trace, "n_steps": max_steps,
            "latency_s": round(time.perf_counter() - t0, 2)}
