"""Pydantic request / response models (validation + OpenAPI docs)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class SQLRequest(BaseModel):
    sql: str = Field(examples=["SELECT customer_state, COUNT(*) AS orders FROM order_facts GROUP BY 1 ORDER BY 2 DESC"])
    limit: int = Field(200, ge=1, le=5000)


class TrainRequest(BaseModel):
    models: list[Literal["delivery", "review", "neural_review", "segments"]] | None = None


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(examples=[[{"distance_km": 1200, "weight_kg": 2.5, "n_items": 1}]])


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    system: str | None = None
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float | None = Field(None, ge=0, le=1)
    top_k: int | None = Field(None, ge=1, le=100)
    max_tokens: int = Field(512, ge=16, le=8192)


class PromptLabRequest(BaseModel):
    review: str = Field(examples=["The box arrived crushed and two weeks late. I want my money back!"])
    techniques: list[Literal["zero_shot", "few_shot", "chain_of_thought", "structured"]] = [
        "zero_shot", "few_shot", "chain_of_thought", "structured"]


class TextRequest(BaseModel):
    text: str


class SamplingRequest(BaseModel):
    logits: dict[str, float] = {"fast": 3.0, "great": 2.6, "late": 1.5, "damaged": 1.0, "banana": -2.0}
    temperature: float = Field(1.0, gt=0, le=5)
    top_k: int | None = None
    top_p: float | None = Field(None, gt=0, le=1)
    n_samples: int = 30


class SimilarityRequest(BaseModel):
    texts: list[str] = Field(min_length=2, max_length=12)
    provider: Literal["huggingface", "gemini", "hash"] | None = None


class PromptTemplateIn(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    template: str = Field(description="Use {placeholders}")
    tags: list[str] = []


class PromptTemplateOut(PromptTemplateIn):
    id: str
    created_at: datetime
    updated_at: datetime


class RAGIndexRequest(BaseModel):
    store: Literal["chroma", "faiss"] | None = None
    rebuild: bool = False
    max_reviews: int | None = Field(None, ge=0, le=100_000)


class RAGQuery(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    store: Literal["chroma", "faiss"] | None = None
    k: int = Field(5, ge=1, le=20)
    doc_type: Literal["any", "policy", "product", "seller", "review"] = "any"
    search: Literal["similarity", "mmr"] = "similarity"


class RAGSpaceRequest(BaseModel):
    question: str
    store: Literal["chroma", "faiss"] | None = None
    k: int = Field(5, ge=1, le=20)
    doc_type: Literal["any", "policy", "product", "seller", "review"] = "any"
    sample: int = Field(1500, ge=100, le=5000, description="How many document vectors to plot")


class RAGEvalRequest(BaseModel):
    stores: list[Literal["chroma", "faiss"]] = ["chroma", "faiss"]
    k: int = 5
    with_llm_judge: bool = False


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    thread_id: str = Field("default", max_length=64)


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    note: str = ""


class MCPCallRequest(BaseModel):
    tool: str
    arguments: dict[str, Any] = {}


class FinetunePredictRequest(BaseModel):
    texts: list[str]
