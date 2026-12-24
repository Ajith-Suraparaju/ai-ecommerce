"""OpenRouter integration, tested against a mocked OpenAI-compatible HTTP API (no network, no key)."""
import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from ecomai.core.config import get_settings
from ecomai.core.exceptions import LLMUnavailableError


def completion(content=None, tool_calls=None, model="meta/muse-ember-1.1:free"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(tool_calls)]
    return {"id": "gen-1", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


class FakeOpenRouter:
    """Replays scripted responses and records every request body."""

    def __init__(self, *responses, status=200):
        self.responses, self.status, self.requests = list(responses), status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append({"url": str(request.url), "headers": dict(request.headers),
                              "body": json.loads(request.content)})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "Rate limit exceeded", "code": 429}})
        return httpx.Response(200, json=self.responses.pop(0))


@pytest.fixture
def openrouter(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "llm_provider", "openrouter")
    monkeypatch.setattr(s, "openrouter_api_key", SecretStr("sk-or-test"))
    monkeypatch.setattr(s, "openrouter_model", "meta/muse-ember-1.1:free")
    monkeypatch.setattr(s, "openrouter_fallback_models",
                        "google/gemma-4-26b-a4b-it:free, nvidia/nemotron-3.5-lightning:free, recursive/flint-v1.1:free")
    return s


def client_for(fake):
    from ecomai.llm.client import OpenRouterClient

    return OpenRouterClient(http_client=httpx.Client(transport=httpx.MockTransport(fake)))


def test_settings_switch_provider(openrouter):
    assert openrouter.has_llm and openrouter.active_model == "meta/muse-ember-1.1:free"
    assert openrouter.fallback_models[0] == "google/gemma-4-26b-a4b-it:free"


def test_generate_sends_model_fallbacks_and_headers(openrouter):
    fake = FakeOpenRouter(completion("Hello from OpenRouter"))
    out = client_for(fake).generate("hi", system="be brief", temperature=0.3, max_tokens=50)
    req = fake.requests[0]
    assert out["text"] == "Hello from OpenRouter" and out["usage"]["total_tokens"] == 15
    assert req["url"].endswith("/chat/completions")
    assert req["headers"]["authorization"] == "Bearer sk-or-test"
    assert req["body"]["model"] == "meta/muse-ember-1.1:free" and req["body"]["max_tokens"] == 50
    assert req["body"]["models"] == ["meta/muse-ember-1.1:free", "google/gemma-4-26b-a4b-it:free",
                                     "nvidia/nemotron-3.5-lightning:free"]           # main + 2 fallbacks
    assert req["body"]["messages"][0] == {"role": "system", "content": "be brief"}


class Insight(BaseModel):
    sentiment: str
    urgency: int


def test_structured_output_via_tool_call(openrouter):
    fake = FakeOpenRouter(completion(tool_calls=[("respond", {"sentiment": "negative", "urgency": 4})]))
    out = client_for(fake).structured("Box arrived crushed", Insight)
    assert out == Insight(sentiment="negative", urgency=4)
    assert fake.requests[0]["body"]["tool_choice"]["function"]["name"] == "respond"


def test_structured_output_falls_back_to_json_text(openrouter):
    fake = FakeOpenRouter(completion('Sure! {"sentiment": "positive", "urgency": 1}'))
    assert client_for(fake).structured("Great!", Insight).sentiment == "positive"


def test_no_tracing_by_default(openrouter):
    assert "create" not in vars(client_for(FakeOpenRouter()).raw.chat.completions)   # plain OpenAI client


def test_rate_limit_becomes_friendly_error(openrouter):
    from ecomai.llm.client import OpenRouterClient

    fake = FakeOpenRouter(status=429)
    c = OpenRouterClient(http_client=httpx.Client(transport=httpx.MockTransport(fake)))
    c._client = c._client.with_options(max_retries=0)
    with pytest.raises(LLMUnavailableError, match="free-model limit"):
        c.generate("hi")


def test_from_scratch_agent_openai_tool_loop(openrouter):
    from ecomai.agents.function_calling import run_openai_style_agent

    fake = FakeOpenRouter(
        completion(tool_calls=[("run_sql_query", {"sql": "SELECT COUNT(*) AS n FROM orders"})]),
        completion("There are 1,500 orders."))
    out = run_openai_style_agent("How many orders?", client=client_for(fake))
    assert out["answer"] == "There are 1,500 orders." and out["steps"][0]["tool"] == "run_sql_query"
    assert '"n": 1500' in out["steps"][0]["observation"]
    second = fake.requests[1]["body"]["messages"]                     # tool result was sent back
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "call_0"
    assert {t["function"]["name"] for t in fake.requests[0]["body"]["tools"]} >= {"run_sql_query", "lookup_order"}


def test_langchain_model_uses_tool_calling_for_structured_output(openrouter):
    from ecomai.graph.workflow import RouteDecision
    from ecomai.llm.client import get_chat_model

    fake = FakeOpenRouter(completion(tool_calls=[("RouteDecision", {"route": "analytics", "reason": "numbers"})]))
    llm = get_chat_model(temperature=0, http_client=httpx.Client(transport=httpx.MockTransport(fake)))
    decision = llm.with_structured_output(RouteDecision).invoke("How many orders per state?")
    assert decision.route == "analytics"
    body = fake.requests[0]["body"]
    assert body["tools"][0]["function"]["name"] == "RouteDecision" and "response_format" not in body
    assert body["models"][0] == "meta/muse-ember-1.1:free"


def test_missing_key_is_clear(openrouter, monkeypatch):
    from ecomai.llm.client import get_chat_model

    monkeypatch.setattr(openrouter, "openrouter_api_key", None)
    with pytest.raises(LLMUnavailableError, match="OPENROUTER_API_KEY"):
        get_chat_model()


def test_direct_calls_are_traced_when_langsmith_is_on(openrouter, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_test")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")   # nowhere: traces are dropped quietly
    fake = FakeOpenRouter(completion("traced answer"))
    c = client_for(fake)
    assert "create" in vars(c._client.chat.completions)   # langsmith.wrap_openai patched the method
    assert c.generate("hi")["text"] == "traced answer"                   # app still works normally


@pytest.mark.parametrize("status,expected_code,words", [
    (429, 429, "quota"), (401, 503, "API key"), (404, 503, "could not find the model"), (402, 503, "credits")])
def test_agent_provider_errors_become_clear_messages(openrouter, status, expected_code, words):
    import ecomai.agents.agent as agent_mod
    from fastapi.testclient import TestClient

    from ecomai.api.main import app
    from ecomai.core.cache import get_cache
    from ecomai.llm.client import get_chat_model

    get_cache().clear()
    fake = FakeOpenRouter(status=status)
    agent_mod._agent = agent_mod.OpsAgent(llm=get_chat_model(
        max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(fake))))
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            c.headers["Authorization"] = "Bearer " + c.post(
                "/auth/token", data={"username": "recruiter", "password": "hire-me"}).json()["access_token"]
            c.headers["X-Visitor-Id"] = f"err-test-{status}"  # own visitor: the per-minute limit never interferes
            r = c.post("/agents/ask", json={"question": "Which states are late?", "thread_id": f"e{status}"})
    finally:
        agent_mod._agent = None
    assert r.status_code == expected_code and words in r.json()["detail"]


def finished(content, reason):
    out = completion(content)
    out["choices"][0]["finish_reason"] = reason
    return out


def sse(*parts, finish="stop"):
    """A streamed completion: one chunk per text part, then the finish reason."""
    chunks = [{"id": "g", "object": "chat.completion.chunk", "created": 0, "model": "m",
               "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in parts]
    chunks.append({"id": "g", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return lambda request: httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def test_blank_reply_from_a_thinking_model_is_explained(openrouter):
    fake = FakeOpenRouter(finished("", "length"))
    out = client_for(fake).generate("3 ideas", max_tokens=512)
    assert out["text"] == "" and "used all 512 output tokens" in out["warning"]
    assert fake.requests[0]["body"]["reasoning"] == {"effort": "low", "exclude": True}   # keep thinking short


def test_cut_off_reply_is_flagged(openrouter):
    out = client_for(FakeOpenRouter(finished("1. Faster carriers\n2. Better", "length"))).generate("3 ideas", max_tokens=64)
    assert out["text"].startswith("1.") and "64-token limit" in out["warning"]
    ok = client_for(FakeOpenRouter(finished("All three ideas.", "stop"))).generate("x")
    assert "warning" not in ok


def test_stream_never_ends_silently(openrouter):
    assert "".join(client_for(sse("Hello", " world")).stream("hi")) == "Hello world"
    cut = "".join(client_for(sse("1. Faster", finish="length")).stream("hi", max_tokens=64))
    assert cut.startswith("1. Faster") and "64-token limit" in cut
    empty = "".join(client_for(sse(finish="length")).stream("hi", max_tokens=512))
    assert empty.startswith("⚠️") and "used all 512 output tokens" in empty
