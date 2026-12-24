"""Thin, production-style wrapper around the Google Gemini API (google-genai SDK).

Features: sync + async + streaming generation, temperature / top-p / top-k control,
structured JSON output with a Pydantic schema, token counting, embeddings, and
retry with exponential backoff for the free tier's rate limits (HTTP 429).
"""
from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Iterator
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel

from ecomai.core.config import get_settings
from ecomai.core.exceptions import LLMUnavailableError
from ecomai.core.logging import get_logger

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)
RETRYABLE = {429, 500, 502, 503, 504}


class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        settings = get_settings()
        key = api_key or (settings.google_api_key.get_secret_value() if settings.google_api_key else None)
        if not key:
            raise LLMUnavailableError("GOOGLE_API_KEY is not set. Add it to your .env file.")
        from google import genai  # imported lazily so the rest of the app works without it

        self._client = genai.Client(api_key=key)
        self.model = model or settings.llm_model
        self.settings = settings

    # ------------------------------------------------------------------ config
    def _config(self, *, system: str | None = None, temperature: float | None = None,
                top_p: float | None = None, top_k: int | None = None, max_tokens: int | None = None,
                schema: type[BaseModel] | None = None, tools: list | None = None):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            top_p=top_p, top_k=top_k,
            max_output_tokens=max_tokens or self.settings.llm_max_output_tokens,
            response_mime_type="application/json" if schema else None,
            response_schema=schema,
            tools=tools,
        )

    # ------------------------------------------------------------------- retry
    @staticmethod
    def _status(exc: Exception) -> int | None:
        return getattr(exc, "code", None) or getattr(exc, "status_code", None)

    def _with_retry(self, fn, *args, retries: int = 4, **kwargs):
        for attempt in range(retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - SDK raises several types
                if self._status(exc) not in RETRYABLE or attempt == retries:
                    raise LLMUnavailableError(f"Gemini call failed: {exc}") from exc
                delay = 2**attempt + random.random()
                log.warning("Gemini %s, retrying in %.1fs", self._status(exc), delay)
                time.sleep(delay)

    async def _awith_retry(self, coro_fn, *args, retries: int = 4, **kwargs):
        for attempt in range(retries + 1):
            try:
                return await coro_fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if self._status(exc) not in RETRYABLE or attempt == retries:
                    raise LLMUnavailableError(f"Gemini call failed: {exc}") from exc
                await asyncio.sleep(2**attempt + random.random())

    # -------------------------------------------------------------- generation
    def generate(self, prompt: str | list, **cfg: Any) -> dict:
        t0 = time.perf_counter()
        resp = self._with_retry(self._client.models.generate_content,
                                model=self.model, contents=prompt, config=self._config(**cfg))
        usage = resp.usage_metadata
        return {
            "text": resp.text,
            "model": self.model,
            "latency_s": round(time.perf_counter() - t0, 3),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_token_count", None),
                "output_tokens": getattr(usage, "candidates_token_count", None),
                "thinking_tokens": getattr(usage, "thoughts_token_count", None),
                "total_tokens": getattr(usage, "total_token_count", None),
            },
        }

    async def agenerate(self, prompt: str | list, **cfg: Any) -> dict:
        t0 = time.perf_counter()
        resp = await self._awith_retry(self._client.aio.models.generate_content,
                                       model=self.model, contents=prompt, config=self._config(**cfg))
        return {"text": resp.text, "model": self.model, "latency_s": round(time.perf_counter() - t0, 3)}

    def stream(self, prompt: str, **cfg: Any) -> Iterator[str]:
        for chunk in self._client.models.generate_content_stream(
                model=self.model, contents=prompt, config=self._config(**cfg)):
            if chunk.text:
                yield chunk.text

    async def astream(self, prompt: str, **cfg: Any) -> AsyncIterator[str]:
        async for chunk in await self._client.aio.models.generate_content_stream(
                model=self.model, contents=prompt, config=self._config(**cfg)):
            if chunk.text:
                yield chunk.text

    def structured(self, prompt: str, schema: type[T], **cfg: Any) -> T:
        """Constrained decoding into a Pydantic model (JSON mode)."""
        resp = self._with_retry(self._client.models.generate_content, model=self.model,
                                contents=prompt, config=self._config(schema=schema, **cfg))
        return resp.parsed if isinstance(resp.parsed, schema) else schema.model_validate_json(resp.text)

    # ------------------------------------------------------------ tokens / emb
    def count_tokens(self, text: str) -> int:
        return self._with_retry(self._client.models.count_tokens, model=self.model, contents=text).total_tokens

    def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT",
              dim: int | None = 768) -> list[list[float]]:
        from google.genai import types

        out: list[list[float]] = []
        for i in range(0, len(texts), 100):  # API batch limit
            resp = self._with_retry(
                self._client.models.embed_content, model=self.settings.gemini_embedding_model,
                contents=texts[i:i + 100],
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=dim))
            out += [e.values for e in resp.embeddings]
        return out

    @property
    def raw(self):
        """Underlying SDK client (used by the hand-written function-calling agent)."""
        return self._client


def langsmith_enabled() -> bool:
    """LangSmith tracing is on when LANGSMITH_TRACING=true and a LANGSMITH_API_KEY is set (.env)."""
    import os

    return (os.getenv("LANGSMITH_TRACING", "").strip().lower() in ("true", "1", "yes")
            and bool(os.getenv("LANGSMITH_API_KEY")))


class OpenRouterClient:
    """Same interface as GeminiClient, for any OpenRouter model (OpenAI-compatible API).

    Free ":free" models are rate-limited (OpenRouter: 20 requests/min; 50/day, or 1,000/day after buying
    10 credits). When the main model is busy, OpenRouter tries the fallback models in order ("models" routing).
    """

    provider = "openrouter"
    MAX_ROUTE = 3  # main model + 2 fallbacks per request

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 http_client=None, async_http_client=None) -> None:
        s = get_settings()
        key = api_key or (s.openrouter_api_key.get_secret_value() if s.openrouter_api_key else None)
        if not key:
            raise LLMUnavailableError("OPENROUTER_API_KEY is not set. Add it to your .env file.")
        from openai import AsyncOpenAI, OpenAI

        headers = {"HTTP-Referer": s.openrouter_site_url, "X-OpenRouter-Title": s.openrouter_app_name,
                   "X-Title": s.openrouter_app_name}
        common = dict(base_url=s.openrouter_base_url, api_key=key, default_headers=headers, max_retries=3)
        self._client = OpenAI(**common, http_client=http_client)
        self._aclient = AsyncOpenAI(**common, http_client=async_http_client)
        if langsmith_enabled():  # trace direct OpenRouter calls too (LangChain/LangGraph are traced automatically)
            from langsmith.wrappers import wrap_openai

            self._client, self._aclient = wrap_openai(self._client), wrap_openai(self._aclient)
        self.model = model or s.openrouter_model
        self.settings = s

    # ------------------------------------------------------------------ request
    def route(self) -> list[str]:
        return [self.model, *[m for m in self.settings.fallback_models if m != self.model]][: self.MAX_ROUTE]

    def _request(self, prompt: str | list, *, system: str | None = None, temperature: float | None = None,
                 top_p: float | None = None, top_k: int | None = None, max_tokens: int | None = None,
                 tools: list | None = None, tool_choice: Any = None) -> dict:
        messages = [{"role": "system", "content": system}] if system else []
        messages += [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        kw: dict[str, Any] = {
            "model": self.model, "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.settings.llm_max_output_tokens,
        }
        if top_p is not None:
            kw["top_p"] = top_p
        extra: dict[str, Any] = {}
        if len(self.route()) > 1:
            extra["models"] = self.route()
        if top_k:
            extra["top_k"] = top_k
        # "Thinking" models spend output tokens on hidden reasoning first; with a small max_tokens
        # that can leave nothing for the answer. Keep the reasoning short (ignored by other models).
        extra["reasoning"] = {"effort": "low", "exclude": True}
        if extra:
            kw["extra_body"] = extra
        if tools:
            kw["tools"] = tools
            if tool_choice is not None:
                kw["tool_choice"] = tool_choice
        return kw

    @staticmethod
    def _wrap(exc: Exception) -> LLMUnavailableError:
        code = getattr(exc, "status_code", None)
        if code == 429:
            return LLMUnavailableError("OpenRouter free-model limit reached (429). Wait a minute, or the daily "
                                       "free quota is used up.")
        return LLMUnavailableError(f"OpenRouter call failed: {exc}")

    EMPTY_REPLY = ("The model returned no text: it used all {n} output tokens before answering "
                   "(reasoning models think first). Raise 'max tokens' and try again.")
    CUT_OFF = "\n\n_(stopped at the {n}-token limit - raise 'max tokens' for a longer answer)_"

    def _checked(self, text: str, finish: str | None, max_tokens: int | None) -> dict:
        """Never hand back a silent blank: explain empty or cut-off replies."""
        n = max_tokens or self.settings.llm_max_output_tokens
        if not text.strip():
            return {"text": "", "finish_reason": finish, "warning": self.EMPTY_REPLY.format(n=n)
                    if finish == "length" else f"The model returned an empty reply (finish reason: {finish})."}
        out = {"text": text, "finish_reason": finish}
        if finish == "length":
            out["warning"] = self.CUT_OFF.format(n=n).strip().strip("_()")
        return out

    # --------------------------------------------------------------- generation
    def generate(self, prompt: str | list, **cfg: Any) -> dict:
        t0 = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(**self._request(prompt, **cfg))
        except Exception as exc:  # noqa: BLE001
            raise self._wrap(exc) from exc
        u = resp.usage
        ch = resp.choices[0]
        return {**self._checked(ch.message.content or "", ch.finish_reason, cfg.get("max_tokens")),
                "model": resp.model or self.model, "latency_s": round(time.perf_counter() - t0, 3),
                "usage": {"prompt_tokens": getattr(u, "prompt_tokens", None),
                          "output_tokens": getattr(u, "completion_tokens", None),
                          "total_tokens": getattr(u, "total_tokens", None)}}

    async def agenerate(self, prompt: str | list, **cfg: Any) -> dict:
        t0 = time.perf_counter()
        try:
            resp = await self._aclient.chat.completions.create(**self._request(prompt, **cfg))
        except Exception as exc:  # noqa: BLE001
            raise self._wrap(exc) from exc
        ch = resp.choices[0]
        return {**self._checked(ch.message.content or "", ch.finish_reason, cfg.get("max_tokens")),
                "model": resp.model or self.model, "latency_s": round(time.perf_counter() - t0, 3)}

    def _stream_end(self, got_text: bool, finish: str | None, cfg: dict) -> str | None:
        n = cfg.get("max_tokens") or self.settings.llm_max_output_tokens
        if not got_text:
            return "⚠️ " + (self.EMPTY_REPLY.format(n=n) if finish == "length"
                            else f"The model returned an empty reply (finish reason: {finish}).")
        return self.CUT_OFF.format(n=n) if finish == "length" else None

    def stream(self, prompt: str, **cfg: Any) -> Iterator[str]:
        got, finish = False, None
        for chunk in self._client.chat.completions.create(**self._request(prompt, **cfg), stream=True):
            if chunk.choices:
                finish = chunk.choices[0].finish_reason or finish
                if chunk.choices[0].delta.content:
                    got = True
                    yield chunk.choices[0].delta.content
        if end := self._stream_end(got, finish, cfg):
            yield end

    async def astream(self, prompt: str, **cfg: Any) -> AsyncIterator[str]:
        got, finish = False, None
        async for chunk in await self._aclient.chat.completions.create(**self._request(prompt, **cfg), stream=True):
            if chunk.choices:
                finish = chunk.choices[0].finish_reason or finish
                if chunk.choices[0].delta.content:
                    got = True
                    yield chunk.choices[0].delta.content
        if end := self._stream_end(got, finish, cfg):
            yield end

    def structured(self, prompt: str, schema: type[T], **cfg: Any) -> T:
        """Structured output via a forced tool call - works on every model that supports tools,
        including ones without response_format / structured_outputs. Falls back to JSON in the text."""
        tool = {"type": "function", "function": {"name": "respond", "description": "Return the result",
                                                 "parameters": schema.model_json_schema()}}
        cfg.pop("schema", None)
        req = self._request(prompt + "\nReturn the result by calling the `respond` tool.", tools=[tool],
                            tool_choice={"type": "function", "function": {"name": "respond"}}, **cfg)
        try:
            msg = self._client.chat.completions.create(**req).choices[0].message
        except Exception as exc:  # noqa: BLE001
            raise self._wrap(exc) from exc
        if msg.tool_calls:
            return schema.model_validate_json(msg.tool_calls[0].function.arguments)
        import re

        m = re.search(r"\{.*\}", msg.content or "", re.S)
        if not m:
            raise LLMUnavailableError("The model did not return structured output.")
        return schema.model_validate_json(m.group(0))

    def count_tokens(self, text: str) -> int | None:
        return None  # OpenRouter has no token-count endpoint

    def embed(self, texts: list[str], **_: Any) -> list[list[float]]:
        raise LLMUnavailableError("Embeddings use EMBEDDING_PROVIDER (local by default), not OpenRouter.")

    @property
    def raw(self):
        return self._client


@lru_cache(maxsize=1)
def get_gemini() -> GeminiClient | OpenRouterClient:
    """The configured LLM client (name kept for compatibility): Gemini or OpenRouter, per LLM_PROVIDER."""
    return OpenRouterClient() if get_settings().llm_provider == "openrouter" else GeminiClient()


get_llm = get_gemini


@lru_cache(maxsize=1)
def _openrouter_chat_class():
    from langchain_openai import ChatOpenAI

    class OpenRouterChat(ChatOpenAI):
        """ChatOpenAI pointed at OpenRouter. Structured output uses tool calling by default, because many
        free models support tools but not OpenAI's json_schema response format."""

        def with_structured_output(self, schema=None, *, method="function_calling", **kwargs):
            return super().with_structured_output(schema, method=method, **kwargs)

    return OpenRouterChat


def get_chat_model(temperature: float | None = None, max_tokens: int | None = None, **kwargs: Any):
    """LangChain chat model (used by RAG, agents and LangGraph) for the configured provider."""
    s = get_settings()
    if not s.has_llm:
        key = "OPENROUTER_API_KEY" if s.llm_provider == "openrouter" else "GOOGLE_API_KEY"
        raise LLMUnavailableError(f"{key} is not set. Add it to your .env file.")
    max_tokens = max_tokens or kwargs.pop("max_output_tokens", None) or s.llm_max_output_tokens
    temperature = s.llm_temperature if temperature is None else temperature
    if s.llm_provider == "openrouter":
        kwargs.setdefault("max_retries", 3)
        route = [s.openrouter_model, *[m for m in s.fallback_models if m != s.openrouter_model]]
        route = route[: OpenRouterClient.MAX_ROUTE]
        return _openrouter_chat_class()(
            model=s.openrouter_model, api_key=s.openrouter_api_key.get_secret_value(),
            base_url=s.openrouter_base_url, temperature=temperature, max_tokens=max_tokens,
            default_headers={"HTTP-Referer": s.openrouter_site_url, "X-OpenRouter-Title": s.openrouter_app_name,
                             "X-Title": s.openrouter_app_name},
            extra_body={"models": route} if len(route) > 1 else None, **kwargs)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=s.llm_model,
        google_api_key=s.google_api_key.get_secret_value(),
        temperature=temperature,
        max_output_tokens=max_tokens,
        **{"max_retries": 4, **kwargs},
    )
