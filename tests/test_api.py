import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from ecomai.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth(client):
    tok = client.post("/auth/token", data={"username": "recruiter", "password": "hire-me"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_health_and_middleware_headers(client):
    r = client.get("/health")
    assert r.status_code == 200 and len(r.json()["tables_found"]) == 8
    assert "x-request-id" in r.headers and "x-process-time-ms" in r.headers


def test_auth_required_and_bad_password(client):
    assert client.post("/data/sql", json={"sql": "SELECT 1"}).status_code == 401
    assert client.post("/auth/token", data={"username": "recruiter", "password": "nope"}).status_code == 401


def test_sql_endpoint(client, auth):
    r = client.post("/data/sql", json={"sql": "SELECT COUNT(*) AS n FROM orders"}, headers=auth)
    assert r.json()["rows"] == [{"n": 1500}]
    bad = client.post("/data/sql", json={"sql": "DROP TABLE orders"}, headers=auth)
    assert bad.status_code == 400 and bad.json()["error"] == "UnsafeQueryError"


def test_prompt_crud_lifecycle(client, auth):
    created = client.post("/prompts", json={"name": "test", "template": "Hi {x}"}, headers=auth).json()
    pid = created["id"]
    assert client.get(f"/prompts/{pid}").json()["template"] == "Hi {x}"
    assert client.put(f"/prompts/{pid}", json={"name": "test", "template": "Bye"}, headers=auth).json()["template"] == "Bye"
    assert client.delete(f"/prompts/{pid}", headers=auth).status_code == 204
    assert client.get(f"/prompts/{pid}").status_code == 404


def test_validation_error_shape(client, auth):
    r = client.post("/llm/generate", json={"prompt": "", "temperature": 9}, headers=auth)
    assert r.status_code == 422 and r.json()["error"] == "ValidationError"


def test_llm_endpoint_without_key_returns_503(client, auth):
    r = client.post("/llm/generate", json={"prompt": "hi"}, headers=auth)
    assert r.status_code == 503 and r.json()["error"] == "LLMUnavailableError"


def test_offline_llm_concept_endpoints(client):
    assert client.post("/llm/tokenize", json={"text": "late delivery"}).json()["bpe_count"] >= 2
    assert len(client.post("/llm/attention?heads=2", json={"text": "a b c"}).json()["attention"]) == 2
    sim = client.post("/llm/embeddings/similarity", json={"texts": ["late order", "late order"], "provider": "hash"}).json()
    assert sim["cosine_similarity"][0][1] == pytest.approx(1.0)


def test_charts_and_graph_topology(client):
    assert len(client.get("/data/charts/monthly_revenue").json()) > 6
    g = client.get("/graph/mermaid").json()
    assert "human_approval" in g["nodes"] and any(e["conditional"] for e in g["edges"])


def test_rag_vector_space_matches_retrieval(client):
    r = client.post("/rag/space", json={"question": "return a damaged item", "k": 3, "sample": 200}).json()
    assert sorted(p["rank"] for p in r["points"] if p["rank"]) == [1, 2, 3]
    assert r["dimensions"] == len(r["query"]["vector"]) and len(r["explained_variance_3d"]) == 3
    scores = {h["doc_id"]: h["score"] for h in r["hits"]}
    # cosine computed from the stored vectors equals the retriever's own score
    assert all(abs(p["cosine"] - scores[p["doc_id"]]) < 1e-3 for p in r["points"] if p["rank"])
