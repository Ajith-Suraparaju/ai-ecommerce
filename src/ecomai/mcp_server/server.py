"""MCP server exposing the e-commerce platform to *any* MCP client
(Claude Desktop, Cursor, VS Code, or our own LangChain agent).

Primitives:
* Tools     - SQL, KPIs, order lookup, semantic search, ML predictions
* Resources - database schema, KPI snapshot, policy documents (URI template)
* Prompts   - reusable analyst prompts

Run:  python -m ecomai.mcp_server.server                 (stdio)
      python -m ecomai.mcp_server.server --http          (streamable HTTP on :8765/mcp)
"""
from __future__ import annotations

import sys

from mcp.server.mcpserver import MCPServer

from ecomai.agents import tools as t
from ecomai.data.schema import schema_prompt
from ecomai.rag.documents import KNOWLEDGE_DIR

mcp = MCPServer(
    name="ecommerce-ai",
    instructions="Tools and data for a Brazilian e-commerce marketplace: orders, customers, sellers, "
                 "products, reviews, store policies and ML predictions. Use get_database_schema before SQL.",
)

# ----------------------------------------------------------------- tools
for fn in t.TOOL_FUNCTIONS:  # one implementation, re-used by LangChain, Gemini and MCP
    mcp.add_tool(fn)


# ------------------------------------------------------------- resources
@mcp.resource("schema://tables", mime_type="text/plain", description="All tables and columns")
def schema_resource() -> str:
    return schema_prompt()


@mcp.resource("kpi://summary", mime_type="application/json", description="Live headline KPIs")
def kpi_resource() -> str:
    return t.get_business_kpis()


@mcp.resource("policy://{name}", mime_type="text/markdown", description="Store policy document by name")
def policy_resource(name: str) -> str:
    path = KNOWLEDGE_DIR / f"{name}.md"
    if not path.exists():
        options = ", ".join(p.stem for p in KNOWLEDGE_DIR.glob("*.md"))
        return f"Unknown policy '{name}'. Available: {options}"
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------- prompts
@mcp.prompt(description="Audit one seller against the marketplace guidelines")
def seller_audit(seller_name: str) -> str:
    return (f"Audit the seller '{seller_name}'. 1) search_knowledge_base for the seller profile and for "
            "seller_guidelines. 2) Use SQL to compute their late rate and average review score. "
            "3) Conclude: compliant, warning, or performance improvement plan - with evidence.")


@mcp.prompt(description="Draft an empathetic reply to a customer review")
def reply_to_review(review_text: str, score: int) -> str:
    return (f"A customer left a {score}/5 review: \"{review_text}\". Check the relevant policy with "
            "search_knowledge_base(doc_type='policy') and draft a short, empathetic reply offering the "
            "remedy the policy allows.")


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http", port=8765)
    else:
        mcp.run()  # stdio
