import numpy as np
import pytest

from ecomai.llm import concepts


def test_bpe_learns_merges_and_roundtrips():
    tok = concepts.BPETokenizer(vocab_size=120).train(["late delivery", "delivery was late", "great delivery"] * 5)
    toks = tok.tokenize("late delivery")
    assert "delivery</w>" in toks and "".join(toks).replace("</w>", "") == "latedelivery"


def test_attention_is_row_stochastic_and_causal():
    out = concepts.multi_head_self_attention(["a", "b", "c", "d"], n_heads=2, causal=True)
    w = np.array(out["attention"])
    assert np.allclose(w.sum(-1), 1, atol=1e-3)
    assert np.allclose(np.triu(w[0], 1), 0, atol=1e-4)


def test_sampling_temperature_and_nucleus():
    logits = {"a": 2.0, "b": 1.0, "c": 0.0}
    cold, hot = concepts.sampling_distribution(logits, 0.1), concepts.sampling_distribution(logits, 5)
    assert cold["a"] > 0.99 and hot["a"] < 0.5
    assert concepts.sampling_distribution(logits, 1, top_k=1) == {"a": 1.0, "b": 0.0, "c": 0.0}


def test_context_budget():
    r = concepts.context_budget([100] * 50, window=2000, reserved_for_prompt=500, reserved_for_answer=500)
    assert r["docs_that_fit"] == 10


@pytest.fixture(scope="module")
def corpus():
    from ecomai.rag.documents import build_corpus

    return build_corpus(max_reviews=400)


def test_corpus_has_all_document_types(corpus):
    assert {d.metadata["type"] for d in corpus} == {"policy", "product", "seller", "review"}


@pytest.mark.parametrize("store", ["chroma", "faiss"])
def test_vector_stores_retrieve_and_filter(store, corpus):
    from ecomai.rag.evaluation import evaluate_retrieval, make_eval_set
    from ecomai.rag.pipeline import RAGPipeline

    pipe = RAGPipeline(store, collection=f"test_{store}")
    pipe.build(corpus, rebuild=True)
    hits = pipe.retrieve("refund for damaged item", k=3, filter={"type": "policy"})
    assert len(hits) == 3 and all(d.metadata["type"] == "policy" for d, _ in hits)
    report = evaluate_retrieval(pipe, make_eval_set(corpus, n_per_type=10), k=5)
    assert report["hit_rate@5"] > 0.5


def test_rag_answer_uses_context(corpus, scripted):
    from langchain_core.messages import AIMessage

    from ecomai.rag.pipeline import RAGPipeline

    pipe = RAGPipeline("faiss", collection="test_answer")
    pipe.build(corpus, rebuild=True)
    out = pipe.answer("How many days to return a product?", llm=scripted([AIMessage("30 days [1]")]))
    assert out["answer"] == "30 days [1]" and len(out["sources"]) == 5


def test_llm_client_requires_key():
    from ecomai.core.exceptions import LLMUnavailableError
    from ecomai.llm.client import GeminiClient

    with pytest.raises(LLMUnavailableError):
        GeminiClient()
