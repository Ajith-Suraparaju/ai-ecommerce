"""MCP client: connect to the server (stdio subprocess or HTTP URL), discover its
capabilities, call tools, and hand the MCP tools to a LangChain agent.

    python -m ecomai.mcp_server.client                      # inspect + demo call
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import Client, StdioServerParameters

from ecomai.core.config import PROJECT_ROOT


def default_server() -> StdioServerParameters:
    """Launch our MCP server as a subprocess speaking JSON-RPC over stdio."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT / "src"), env.get("PYTHONPATH")]))
    return StdioServerParameters(command=sys.executable, args=["-m", "ecomai.mcp_server.server"], env=env)


async def inspect_server(target: Any = None) -> dict:
    async with Client(target or default_server()) as c:
        tools = (await c.list_tools()).tools
        resources = (await c.list_resources()).resources
        templates = (await c.list_resource_templates()).resource_templates
        prompts = (await c.list_prompts()).prompts
        return {
            "server": c.server_info.name if c.server_info else None,
            "tools": [{"name": t.name, "description": (t.description or "").split("\n")[0],
                       "input_schema": t.input_schema} for t in tools],
            "resources": [str(r.uri) for r in resources] + [tp.uri_template for tp in templates],
            "prompts": [{"name": p.name, "description": p.description,
                         "arguments": [a.name for a in (p.arguments or [])]} for p in prompts],
        }


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


async def call_tool(name: str, args: dict, target: Any = None) -> dict:
    async with Client(target or default_server()) as c:
        r = await c.call_tool(name, args)
        return {"tool": name, "is_error": r.is_error, "result": _text(r)}


async def read_resource(uri: str, target: Any = None) -> str:
    async with Client(target or default_server()) as c:
        r = await c.read_resource(uri)
        return "\n".join(getattr(x, "text", "") for x in r.contents)


def mcp_to_langchain(client: Client, tools) -> list[StructuredTool]:
    """Adapter: every MCP tool becomes an async LangChain tool backed by the live session."""
    out = []
    for t in tools:
        async def _call(_name=t.name, **kwargs):
            return _text(await client.call_tool(_name, kwargs))
        out.append(StructuredTool.from_function(coroutine=_call, name=t.name,
                                                description=t.description or t.name, args_schema=t.input_schema))
    return out


async def run_mcp_agent(question: str, llm=None, target: Any = None) -> dict:
    """A LangChain agent whose *only* tools come from the MCP server."""
    from langchain.agents import create_agent

    from ecomai.agents.agent import SYSTEM_PROMPT, _text as msg_text
    from ecomai.llm.client import get_chat_model

    async with Client(target or default_server()) as c:
        tools = mcp_to_langchain(c, (await c.list_tools()).tools)
        agent = create_agent(llm or get_chat_model(temperature=0), tools, system_prompt=SYSTEM_PROMPT)
        state = await agent.ainvoke({"messages": [{"role": "user", "content": question}]},
                                    {"recursion_limit": 25})
        calls = [{"tool": tc["name"], "args": tc["args"]} for m in state["messages"]
                 for tc in getattr(m, "tool_calls", []) or []]
        results = {getattr(m, "tool_call_id", None): str(m.content)[:6000] for m in state["messages"]
                   if getattr(m, "type", "") == "tool"}
        steps = [{"tool": tc["name"], "args": tc["args"], "observation": results.get(tc.get("id"), "")}
                 for m in state["messages"] for tc in getattr(m, "tool_calls", []) or []]
        return {"answer": msg_text(state["messages"][-1]), "mcp_tool_calls": calls, "steps": steps}


if __name__ == "__main__":
    info = asyncio.run(inspect_server())
    print(json.dumps({k: v for k, v in info.items() if k != "tools"}, indent=2))
    print("tools:", [t["name"] for t in info["tools"]])
    print(asyncio.run(call_tool("get_business_kpis", {})))
