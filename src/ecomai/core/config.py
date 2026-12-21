"""Centralised, type-safe settings (Pydantic Settings).

Every value can be overridden with an environment variable or a `.env` file,
e.g. ``DATA_RAW_DIR="C:/AI Project/Data/Raw"``.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Also export .env to os.environ so settings read with os.getenv (cache, usage limits) see it.
# Real environment variables win (override=False).
# ECOMAI_IGNORE_DOTENV=1 (set by the test suite) keeps your personal .env - real keys, provider, limits - out.
IGNORE_DOTENV = os.getenv("ECOMAI_IGNORE_DOTENV", "").strip().lower() in ("1", "true", "yes")
if not IGNORE_DOTENV:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:  # python-dotenv ships with pydantic-settings; this is just a safety net
        pass


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=None if IGNORE_DOTENV else PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---- Data -------------------------------------------------------------
    data_raw_dir: Path = Field(
        default=Path(r"C:\AI Project\Data\Raw"),
        description="Folder holding the raw e-commerce tables (csv / xlsx / parquet).",
    )
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    # ---- Market ------------------------------------------------------------
    currency_symbol: str = "$"
    market_description: str = "a US e-commerce marketplace"

    # ---- LLM provider ------------------------------------------------------
    # "gemini" = Google GenAI API key, "openrouter" = any OpenRouter model (e.g. the free ":free" models)
    llm_provider: Literal["gemini", "openrouter"] = "gemini"

    # ---- Google Gemini (free GenAI API key) -------------------------------
    google_api_key: SecretStr | None = Field(default=None, alias="GOOGLE_API_KEY")
    llm_model: str = "gemini-2.5-flash"

    # ---- OpenRouter (OpenAI-compatible) ------------------------------------
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "meta/muse-ember-1.1:free"
    # tried in order if the main model is rate-limited or down (OpenRouter's "models" fallback routing)
    openrouter_fallback_models: str = ("google/gemma-4-26b-a4b-it:free,nvidia/nemotron-3.5-lightning:free,"
                                       "recursive/flint-v1.1:free")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = "https://github.com/Ajith-Suraparaju/ai-ecommerce-playground"
    openrouter_app_name: str = "E-commerce AI Playground"
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 1024

    # ---- Embeddings / RAG -------------------------------------------------
    # "huggingface" = free + local (no rate limits), "gemini" = Gemini embedding API,
    # "hash" = tiny offline embedding used by tests / CI.
    embedding_provider: Literal["huggingface", "gemini", "hash"] = "huggingface"
    hf_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # PT + EN
    gemini_embedding_model: str = "gemini-embedding-001"
    vector_store: Literal["chroma", "faiss"] = "chroma"
    rag_chunk_size: int = 600
    rag_chunk_overlap: int = 80
    rag_top_k: int = 5
    rag_max_reviews: int = 3000  # keep free-tier friendly
    ml_max_rows: int = 200_000  # sample big tables for training speed
    ml_n_jobs: int = 4  # parallel workers for training; more = more memory (ML_N_JOBS)

    # ---- API / auth -------------------------------------------------------
    jwt_secret: SecretStr = SecretStr("dev-only-secret-change-me-in-production-0123456789")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 120
    demo_username: str = "recruiter"
    demo_password: SecretStr = SecretStr("hire-me")
    api_base_url: str = "http://localhost:8000"
    cors_origins: list[str] = ["*"]

    @field_validator("data_raw_dir", "artifacts_dir", mode="before")
    @classmethod
    def _expand(cls, v: str | Path) -> Path:
        return Path(str(v)).expanduser()

    # ---- Derived paths ----------------------------------------------------
    @property
    def warehouse_path(self) -> Path:
        """The DuckDB file built by scripts/build_warehouse.py (override with WAREHOUSE_PATH)."""
        return Path(os.getenv("WAREHOUSE_PATH") or self.artifacts_dir / "warehouse.duckdb")

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def vector_dir(self) -> Path:
        return self.artifacts_dir / "vectorstore"

    @property
    def has_llm(self) -> bool:
        key = self.openrouter_api_key if self.llm_provider == "openrouter" else self.google_api_key
        return bool(key and key.get_secret_value())

    @property
    def active_model(self) -> str:
        return self.openrouter_model if self.llm_provider == "openrouter" else self.llm_model

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.openrouter_fallback_models.split(",") if m.strip()]

    def ensure_dirs(self) -> None:
        for p in (self.artifacts_dir, self.models_dir, self.vector_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


def _flag(name: str, default: bool) -> bool:
    val = os.getenv(name)
    return default if val is None else val.strip().lower() not in ("0", "false", "no", "off")


def is_public() -> bool:
    """PUBLIC_MODE=true when deployed for the public: owner-only actions are locked, personal data is hidden,
    visitors' answers are not saved to the cache, and limits apply to everyone."""
    return _flag("PUBLIC_MODE", False)


def hide_pii() -> bool:
    """Drop people's names (customer_name, seller_contact_name) from SQL and search. Default: on in public mode."""
    return _flag("HIDE_PII", is_public())
