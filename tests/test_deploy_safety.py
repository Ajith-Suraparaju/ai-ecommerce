"""Protections needed before a public deployment."""
import json

import pytest
from fastapi.testclient import TestClient

from ecomai.agents.tools import run_sql_query


@pytest.mark.parametrize("sql", ["SELECT * FROM read_text('.env')", "SELECT * FROM read_csv('pyproject.toml')",
                                 "SELECT * FROM 'requirements.txt'", "SELECT * FROM glob('*')"])
def test_sql_cannot_read_server_files(sql):
    out = json.loads(run_sql_query(sql))
    assert "error" in out and "rows" not in out


def test_runaway_query_is_stopped(monkeypatch):
    monkeypatch.setenv("SQL_TIMEOUT_SECONDS", "1")
    out = json.loads(run_sql_query("SELECT count(*) FROM range(300000) a, range(300000) b WHERE a.range % 7 = b.range % 11"))
    assert "took longer" in out["error"]
    assert json.loads(run_sql_query("SELECT 1 AS ok"))["rows"] == [{"ok": 1}]  # connection still usable


@pytest.fixture
def public(monkeypatch):
    import ecomai.api.security as sec

    monkeypatch.setenv("PUBLIC_MODE", "true")
    monkeypatch.setenv("ADMIN_USERNAME", "owner")
    monkeypatch.setenv("ADMIN_PASSWORD", "a-long-private-password")
    sec._users.cache_clear()
    from ecomai.api.main import app

    with TestClient(app) as c:
        yield c
    sec._users.cache_clear()


def _login(c, user, pw):
    return {"Authorization": "Bearer " + c.post("/auth/token", data={"username": user, "password": pw}).json()["access_token"]}


def test_public_demo_login_cannot_run_owner_actions(public):
    viewer = _login(public, "recruiter", "hire-me")
    for method, path, body in [("POST", "/ml/train", {}), ("DELETE", "/cache", None),
                               ("POST", "/rag/index", {"rebuild": True}),
                               ("POST", "/prompts", {"name": "x1", "template": "t"})]:
        r = public.request(method, path, json=body, headers=viewer)
        assert r.status_code == 403 and "public demo" in r.json()["detail"], path
    assert public.post("/data/sql", json={"sql": "SELECT 1 AS x"}, headers=viewer).status_code == 200


def test_owner_login_still_works_in_public_mode(public):
    owner = _login(public, "owner", "a-long-private-password")
    assert public.delete("/cache", headers=owner).status_code == 200


def test_names_are_hidden_from_sql_when_public(monkeypatch):
    from ecomai.data.loader import get_repository
    from ecomai.data.warehouse import Warehouse

    monkeypatch.setenv("PUBLIC_MODE", "true")
    wh = Warehouse(get_repository())
    cols = {t: [c[0] for c in wh.con.execute(f"DESCRIBE {t}").fetchall()] for t in ("customers", "sellers")}
    assert "customer_name" not in cols["customers"] and "seller_contact_name" not in cols["sellers"]
    assert "customer_state" in cols["customers"]


def test_public_mode_does_not_save_visitor_answers_or_exempt_localhost(tmp_path, monkeypatch):
    from ecomai.core.cache import ResponseCache
    from ecomai.core.usage import Visitor

    monkeypatch.setenv("PUBLIC_MODE", "true")
    c = ResponseCache(tmp_path / "c.json")
    c.set("agent", "q", {"answer": "a", "steps": [1]})
    assert c.get("agent", "q") is None                     # served answers only come from the owner's warm-up
    monkeypatch.setenv("CACHE_SAVE_ANSWERS", "true")      # what scripts/warm_cache.py sets
    c.set("agent", "q", {"answer": "a", "steps": [1]})
    assert c.get("agent", "q")["answer"] == "a"
    assert Visitor("x", "127.0.0.1").is_local is False      # proxied visitors can't skip the limits


def test_tests_never_read_the_personal_env_file():
    from ecomai.core.config import IGNORE_DOTENV, get_settings

    assert IGNORE_DOTENV and get_settings().llm_provider == "gemini" and not get_settings().has_llm


def test_agent_step_limit_gives_polite_answer_not_crash(scripted):
    from langchain_core.messages import AIMessage

    from ecomai.agents.agent import STEP_LIMIT_ANSWER, OpsAgent
    from ecomai.core.cache import is_grounded

    looping = scripted([AIMessage("", tool_calls=[{"name": "get_business_kpis", "args": {}, "id": "k"}])])
    out = OpsAgent(llm=looping).ask("Something hard", "loop")
    assert out["answer"] == STEP_LIMIT_ANSWER and len(out["steps"]) >= 5
    assert not is_grounded("agent", out)   # never saved to the cache


def test_visitors_see_saved_rag_evaluation_but_cannot_run_it(public, tmp_path, monkeypatch):
    from ecomai.rag import evaluation

    monkeypatch.setattr(evaluation, "results_path", lambda: tmp_path / "rag_eval.json")
    viewer = _login(public, "recruiter", "hire-me")
    assert public.get("/rag/evaluate/latest").status_code == 404            # nothing saved yet
    assert public.post("/rag/evaluate", json={}, headers=viewer).status_code == 403
    owner = _login(public, "owner", "a-long-private-password")
    ran = public.post("/rag/evaluate", json={"stores": ["faiss"]}, headers=owner)
    assert ran.status_code == 200 and ran.json()["retrieval"][0]["store"] == "faiss"
    saved = public.get("/rag/evaluate/latest").json()                       # no login needed
    assert saved["retrieval"] == ran.json()["retrieval"] and "run_at" in saved
