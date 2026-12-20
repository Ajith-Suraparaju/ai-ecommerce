"""LangGraph multi-agent "Customer-Experience Ops" workflow.

                       ┌──────────────┐
             START ──▶ │  supervisor  │  (LLM router, structured output + keyword fallback)
                       └──────┬───────┘
        ┌──────────────┬──────┴───────┬───────────────┬──────────────┐
        ▼              ▼              ▼               ▼              ▼
   sql_analyst    knowledge      predictor       refund_agent     general
   (text-to-SQL   (RAG)          (ML models)          │
    self-repair                                  amount > $500?
    loop ≤ 2)                                    ├─ yes ─▶ human_approval (interrupt)
        │              │              │          └─ no  ─▶ auto-approve
        └──────────────┴──────┬───────┴───────────────┘
                              ▼
                          responder ──▶ END

Concepts shown: StateGraph, typed state with reducers, nodes & edges, conditional edges,
cycles (SQL retry), checkpointing (SQLite / memory), human-in-the-loop (interrupt + resume
with Command), and a supervisor multi-agent architecture.
"""
from __future__ import annotations

import json
import operator
import re
import sqlite3
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, field_validator

from ecomai.core.config import get_settings
from ecomai.core.logging import get_logger
from ecomai.data.schema import schema_prompt

log = get_logger(__name__)
Route = Literal["analytics", "knowledge", "prediction", "refund", "general"]
APPROVAL_THRESHOLD = 500.0
MAX_SQL_ATTEMPTS = 3


# ------------------------------------------------------------------- state
class CXState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    route: Route
    route_reason: str
    sql: str
    sql_error: str | None
    sql_attempts: int
    data: Any
    context: str
    refund: dict
    approval: dict
    answer: str
    trace: Annotated[list[str], operator.add]  # audit log, appended by every node


# ------------------------------------------------------- structured outputs
class RouteDecision(BaseModel):
    route: Route = Field(description="analytics=numbers/SQL over orders, sales, sellers; knowledge=policies, "
                                     "product/seller descriptions, what customers say; prediction=forecast "
                                     "delivery time or bad-review risk; refund=customer asks for refund/return "
                                     "for an order id; general=anything else")
    reason: str


class SQLQuery(BaseModel):
    sql: str = Field(description="One DuckDB SELECT statement")


class PredictionRequest(BaseModel):
    model: Literal["delivery", "review"]
    distance_km: float | None = None
    weight_kg: float | None = None
    delivery_days: float | None = None
    estimated_days: float | None = None

    @field_validator("distance_km", "weight_kg", "delivery_days", "estimated_days", mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        """Some models write the text "None"/"null"/"" for a missing number; treat it as missing."""
        if isinstance(v, str) and v.strip().lower() in ("", "none", "null", "n/a", "na", "unknown"):
            return None
        return v


def _money(amount: float, decimals: int = 2) -> str:
    return f"{get_settings().currency_symbol}{amount:,.{decimals}f}"


def keyword_route(q: str) -> Route:
    """Deterministic fallback router (used if the LLM is unavailable)."""
    q = q.lower()
    if re.search(r"\b(refund|return|money back|reembolso)\b", q):
        return "refund"
    if re.search(r"\b(predict|forecast|estimate|how long will|risk)\b", q):
        return "prediction"
    if re.search(r"\b(how many|total|average|top|revenue|gmv|count|trend|by state|per month|sum)\b", q):
        return "analytics"
    if re.search(r"\b(policy|rule|what do customers|reviews? say|guideline|seller .* perform)\b", q):
        return "knowledge"
    return "general"


# ------------------------------------------------------------------- graph
class CXWorkflow:
    def __init__(self, llm=None, checkpointer=None) -> None:
        from ecomai.llm.client import get_chat_model

        self.llm = llm or get_chat_model(temperature=0)
        self.checkpointer = checkpointer or self._default_checkpointer()
        self.graph = self._build().compile(checkpointer=self.checkpointer)

    @staticmethod
    def _default_checkpointer():
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver

            path = get_settings().artifacts_dir / "checkpoints.sqlite"
            return SqliteSaver(sqlite3.connect(path, check_same_thread=False))
        except ImportError:
            from langgraph.checkpoint.memory import InMemorySaver

            return InMemorySaver()

    # ---------------------------------------------------------------- nodes
    def supervisor(self, state: CXState) -> dict:
        q = state["messages"][-1].content
        try:
            d = self.llm.with_structured_output(RouteDecision).invoke(
                [SystemMessage("Route the user request to the best specialist agent."), HumanMessage(q)])
            route, reason = d.route, d.reason
        except Exception as exc:  # noqa: BLE001 - graceful degradation
            route, reason = keyword_route(q), f"keyword fallback ({type(exc).__name__})"
        return {"question": q, "route": route, "route_reason": reason, "sql_attempts": 0, "sql_error": None,
                "trace": [f"supervisor → {route} ({reason})"]}

    def sql_analyst(self, state: CXState) -> dict:
        from ecomai.data.warehouse import get_warehouse

        prompt = (f"Write ONE DuckDB SELECT query answering the question.\nSchema:\n{schema_prompt()}\n"
                  "View order_facts(order_id, customer_id, customer_state, customer_segment, order_status, "
                  "order_purchase_timestamp, order_month, net_item_value, freight, n_items, delivery_days, "
                  f"is_late).\nQuestion: {state['question']}")
        if state.get("sql_error"):
            prompt += f"\nYour previous query:\n{state['sql']}\nfailed with: {state['sql_error']}\nFix it."
        sql = self.llm.with_structured_output(SQLQuery).invoke(prompt).sql
        attempts = state.get("sql_attempts", 0) + 1
        try:
            df = get_warehouse().query(sql, limit=50)
            return {"sql": sql, "sql_error": None, "sql_attempts": attempts,
                    "data": df.to_dict(orient="records"), "trace": [f"sql_analyst ok (attempt {attempts})"]}
        except Exception as exc:  # noqa: BLE001
            return {"sql": sql, "sql_error": str(exc)[:300], "sql_attempts": attempts,
                    "trace": [f"sql_analyst error (attempt {attempts}): {str(exc)[:80]}"]}

    def knowledge(self, state: CXState) -> dict:
        from ecomai.rag.pipeline import format_context, get_pipeline

        hits = get_pipeline().retrieve(state["question"], k=5)
        return {"context": format_context([d for d, _ in hits]),
                "data": [d.metadata.get("doc_id") for d, _ in hits], "trace": [f"knowledge: {len(hits)} docs"]}

    def predictor(self, state: CXState) -> dict:
        from ecomai.ml.service import predict

        req = self.llm.with_structured_output(PredictionRequest).invoke(
            f"Extract model inputs from: {state['question']}")
        if req.model == "delivery":
            rec = {k: v for k, v in {"distance_km": req.distance_km, "weight_kg": req.weight_kg}.items()
                   if v is not None}
            out = {"model": "delivery", "inputs": rec, "predicted_days": predict("delivery", [rec])[0]}
        else:
            rec = {"delivery_days": req.delivery_days or 10, "estimated_days": req.estimated_days or 15}
            rec["is_late"] = int(rec["delivery_days"] > rec["estimated_days"])
            out = {"model": "review", "inputs": rec, **predict("review", [rec])[0]}
        return {"data": out, "trace": [f"predictor: {out['model']}"]}

    def refund_agent(self, state: CXState) -> dict:
        from ecomai.data.warehouse import get_warehouse

        q = state["question"]
        m = re.search(r"\b[0-9a-f]{32}\b", q.lower())
        if not m:
            return {"refund": {"status": "need_order_id"}, "trace": ["refund_agent: missing order id"]}
        oid = m.group(0)
        wh = get_warehouse()
        o = wh.query(f"""SELECT o.order_id, o.order_status, o.order_delivered_customer_date AS delivered,
                                o.order_estimated_delivery_date AS estimated,
                                (SELECT SUM(payment_value) FROM order_payment p WHERE p.order_id = o.order_id) AS paid,
                                (SELECT SUM(freight_value) FROM order_items i WHERE i.order_id = o.order_id) AS freight
                         FROM orders o WHERE o.order_id = '{oid}'""")
        if o.empty:
            return {"refund": {"status": "order_not_found", "order_id": oid}, "trace": ["refund_agent: not found"]}
        r = o.iloc[0]
        ql = q.lower()
        late = bool(r.delivered is not None and r.estimated is not None and r.delivered > r.estimated)
        if any(w in ql for w in ("damaged", "broken", "wrong", "never arrived", "not received", "defective")):
            reason, amount = "damaged/wrong/not received → full refund incl. freight", float(r.paid or 0)
        elif late or "late" in ql:
            reason, amount = "late delivery → freight refund", float(r.freight or 0)
        else:
            reason, amount = "standard 30-day return → refund after item is received", float(r.paid or 0)
        refund = {"order_id": oid, "amount": round(amount, 2), "reason": reason, "order_status": r.order_status,
                  "needs_approval": amount > APPROVAL_THRESHOLD, "status": "proposed"}
        return {"refund": refund, "trace": [f"refund_agent: {_money(amount)} ({reason})"]}

    def human_approval(self, state: CXState) -> dict:
        # Pauses the graph; state is checkpointed until a human resumes with Command(resume=...)
        decision = interrupt({"type": "refund_approval", "refund": state["refund"],
                              "question": f"Approve refund of {_money(state['refund']['amount'])}?"})
        approved = bool(decision.get("approved"))
        return {"approval": {"approved": approved, "by": "human", "note": decision.get("note", "")},
                "trace": [f"human_approval: {'approved' if approved else 'rejected'}"]}

    def auto_approve(self, state: CXState) -> dict:
        ok = state["refund"].get("status") == "proposed"
        return {"approval": {"approved": ok, "by": f"policy (≤ {_money(APPROVAL_THRESHOLD, 0)})", "note": ""},
                "trace": ["auto_approve"]}

    def responder(self, state: CXState) -> dict:
        route = state.get("route", "general")
        payload = {"analytics": {"sql": state.get("sql"), "rows": state.get("data"), "error": state.get("sql_error")},
                   "knowledge": {"context": state.get("context")},
                   "prediction": {"prediction": state.get("data")},
                   "refund": {"refund": state.get("refund"), "approval": state.get("approval")},
                   "general": {}}[route]
        msg = self.llm.invoke([
            SystemMessage("You are a helpful e-commerce CX assistant. Answer the user using ONLY the tool "
                          f"results provided. Be concise. Money in {get_settings().currency_symbol}. "
                          "For knowledge answers cite [n]."),
            HumanMessage(f"User question: {state['question']}\nTool results ({route}):\n"
                         f"{json.dumps(payload, default=str)[:6000]}"),
        ])
        text = str(getattr(msg, "text", "") or msg.content)
        return {"answer": text, "messages": [msg], "trace": ["responder"]}

    # ---------------------------------------------------------------- edges
    @staticmethod
    def after_sql(state: CXState) -> str:
        if state.get("sql_error") and state.get("sql_attempts", 0) < MAX_SQL_ATTEMPTS:
            return "retry"
        return "done"

    @staticmethod
    def after_refund(state: CXState) -> str:
        r = state.get("refund", {})
        if r.get("status") != "proposed":
            return "respond"
        return "human" if r.get("needs_approval") else "auto"

    def _build(self) -> StateGraph:
        g = StateGraph(CXState)
        for name in ("supervisor", "sql_analyst", "knowledge", "predictor", "refund_agent",
                     "human_approval", "auto_approve", "responder"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "supervisor")
        g.add_conditional_edges("supervisor", lambda s: s["route"], {
            "analytics": "sql_analyst", "knowledge": "knowledge", "prediction": "predictor",
            "refund": "refund_agent", "general": "responder"})
        g.add_conditional_edges("sql_analyst", self.after_sql, {"retry": "sql_analyst", "done": "responder"})
        g.add_conditional_edges("refund_agent", self.after_refund,
                                {"human": "human_approval", "auto": "auto_approve", "respond": "responder"})
        for n in ("knowledge", "predictor", "human_approval", "auto_approve"):
            g.add_edge(n, "responder")
        g.add_edge("responder", END)
        return g

    # ------------------------------------------------------------- public API
    def _result(self, out: dict, thread_id: str) -> dict:
        if out.get("__interrupt__"):
            itr = out["__interrupt__"][0]
            return {"status": "awaiting_approval", "thread_id": thread_id, "interrupt": itr.value,
                    "trace": out.get("trace", [])}
        evidence = json.dumps({"sql": out.get("sql"), "data": out.get("data"), "context": out.get("context"),
                               "refund": out.get("refund")}, default=str)[:6000]
        return {"status": "completed", "thread_id": thread_id, "answer": out.get("answer"),
                "route": out.get("route"), "sql": out.get("sql"), "refund": out.get("refund"),
                "approval": out.get("approval"), "trace": out.get("trace", []), "evidence": evidence}

    def run(self, question: str, thread_id: str) -> dict:
        cfg = {"configurable": {"thread_id": thread_id}}
        out = self.graph.invoke({"messages": [HumanMessage(question)], "trace": []}, cfg)
        return self._result(out, thread_id)

    def resume(self, thread_id: str, approved: bool, note: str = "") -> dict:
        cfg = {"configurable": {"thread_id": thread_id}}
        out = self.graph.invoke(Command(resume={"approved": approved, "note": note}), cfg)
        return self._result(out, thread_id)

    def history(self, thread_id: str) -> list[dict]:
        """Time-travel view: every checkpoint saved for this thread."""
        cfg = {"configurable": {"thread_id": thread_id}}
        return [{"checkpoint_id": s.config["configurable"]["checkpoint_id"], "next": list(s.next),
                 "step": s.metadata.get("step")} for s in self.graph.get_state_history(cfg)]

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


_wf: CXWorkflow | None = None


def get_workflow() -> CXWorkflow:
    global _wf
    if _wf is None:
        _wf = CXWorkflow()
    return _wf
