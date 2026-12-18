"""Test configuration: synthetic data, offline embeddings, no API key, isolated artifacts."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="ecomai_tests_"))

# Must be set before any ecomai import (settings are cached)
os.environ.update({
    "ECOMAI_IGNORE_DOTENV": "1",   # never read the developer's .env (real keys!) during tests
    "LLM_PROVIDER": "gemini",
    "OPENROUTER_API_KEY": "",
    "PUBLIC_MODE": "false",
    "DATA_RAW_DIR": str(TMP / "raw"),
    "ARTIFACTS_DIR": str(TMP / "artifacts"),
    "EMBEDDING_PROVIDER": "hash",
    "GOOGLE_API_KEY": "",
    "JWT_SECRET": "test-secret-test-secret-test-secret-123",
    "LIMITS_ENABLED": "false",  # usage limits are switched on only inside tests/test_usage.py
})
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts" / "generate_sample_data.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
gen.main(TMP / "raw", n_orders=1500, seed=1)

import pytest  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from ecomai.llm.fake import ScriptedChatModel  # noqa: E402


@pytest.fixture
def scripted():
    def make(responses=None, structured=None):
        return ScriptedChatModel(responses=responses or [AIMessage("done")], structured=structured or {})
    return make


@pytest.fixture(scope="session")
def trained_models():
    from ecomai.ml import service

    return service.train(["delivery", "review", "segments"])
