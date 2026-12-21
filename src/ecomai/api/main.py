"""FastAPI application factory: middleware, exception handlers, routers, auth.

    uvicorn ecomai.api.main:app --reload        → http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from starlette.middleware.base import BaseHTTPMiddleware

from ecomai import __version__
from ecomai.api.routers import ai, data, llm, ml
from ecomai.api.schemas import Token
from ecomai.api.security import User, authenticate, create_access_token, get_current_user
from ecomai.core.config import get_settings
from ecomai.core.exceptions import EcomAIError
from ecomai.core.logging import get_logger

log = get_logger("api")
EXPENSIVE_PREFIXES = ("/llm/generate", "/llm/stream", "/llm/prompt-lab", "/rag/ask", "/agents", "/graph/run", "/mcp/agent")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Adds X-Request-ID + X-Process-Time headers and logs every request."""

    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Request-ID"] = rid
        response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
        log.info("%s %s %s %.1fms rid=%s", request.method, request.url.path, response.status_code, ms, rid)
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window limiter on LLM-backed routes to protect the free Gemini quota."""

    def __init__(self, app, limit: int = 12, window_s: int = 60) -> None:
        super().__init__(app)
        self.limit, self.window = limit, window_s
        self.hits: dict[str, deque] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        if request.method == "POST" and request.url.path.startswith(EXPENSIVE_PREFIXES):
            # the UI forwards each visitor's IP; otherwise everyone would share the UI server's 127.0.0.1
            key = (request.headers.get("x-visitor-id") or request.headers.get("x-visitor-ip")
                   or (request.client.host if request.client else "anon"))
            now, q = time.time(), self.hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return JSONResponse({"error": "rate_limited", "detail": f"Max {self.limit} LLM calls/{self.window}s"},
                                    status_code=429, headers={"Retry-After": str(self.window)})
            q.append(now)
        return await call_next(request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    log.info("Starting | data=%s | llm=%s | provider=%s | model=%s", s.data_raw_dir, s.has_llm,
             s.llm_provider, s.active_model)

    async def warm() -> None:  # build the warehouse in the background so startup stays instant
        try:
            from ecomai.data.warehouse import get_warehouse

            await asyncio.to_thread(get_warehouse)
        except Exception as exc:  # noqa: BLE001
            log.warning("Warehouse warm-up failed: %s", exc)

    task = asyncio.create_task(warm())
    yield
    task.cancel()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="E-commerce AI Playground",
        version=__version__,
        description="End-to-end AI engineering on a real e-commerce dataset: ML, PyTorch, LLMs, RAG, agents, "
                    "LangGraph, MCP and fine-tuning. Authorize with **recruiter / hire-me**.",
        lifespan=lifespan,
    )
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(EcomAIError)
    async def domain_error(_: Request, exc: EcomAIError):
        return JSONResponse({"error": type(exc).__name__, "detail": exc.message, **exc.details},
                            status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        """Provider/library errors (rate limits, bad keys, missing models...) -> clear message, full log."""
        from ecomai.api.errors import classify

        status, message = classify(exc)
        log.error("%s on %s -> %d: %s", type(exc).__name__, request.url.path, status, exc, exc_info=exc)
        return JSONResponse({"error": type(exc).__name__, "detail": message}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse({"error": "ValidationError", "detail": exc.errors()}, status_code=422)

    @app.post("/auth/token", response_model=Token, tags=["Auth"])
    async def login(form: OAuth2PasswordRequestForm = Depends()):
        user = authenticate(form.username, form.password)
        if not user:
            raise HTTPException(401, "Incorrect username or password")
        return Token(access_token=create_access_token(user))

    @app.get("/auth/me", response_model=User, tags=["Auth"])
    async def me(user: User = Depends(get_current_user)):
        return user

    @app.get("/health", tags=["Health"])
    async def health():
        from ecomai.data.loader import data_source, get_repository

        try:
            tables = sorted(get_repository().discover())
        except EcomAIError as exc:
            tables, _ = [], exc
        return {"status": "ok", "version": __version__, "llm_configured": s.has_llm, "llm_provider": s.llm_provider, "currency": s.currency_symbol,
                "llm_model": s.active_model,
                "embedding_provider": s.embedding_provider, "vector_store": s.vector_store,
                "data_source": data_source(), "data_dir": str(s.data_raw_dir),
                "warehouse_file": str(s.warehouse_path), "tables_found": tables}

    for r in (data.router, llm.prompts_router, ml.router, llm.router, ai.rag, ai.agents, ai.graph, ai.mcp,
              ai.finetune, ai.cache_router):
        app.include_router(r)
    return app


app = create_app()
