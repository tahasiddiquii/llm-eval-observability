"""The RAG system under test: it retrieves the gold doc and grounds its answer."""

from __future__ import annotations

from llm_eval.config import Settings
from llm_eval.metrics.ragas_like import faithfulness
from llm_eval.rag import RagConfig, RagSystem


def _rag(k: int = 3) -> RagSystem:
    return RagSystem(Settings(default_provider="mock"), config=RagConfig(name="test", k=k))


def test_retrieves_gold_document():
    res = _rag().answer("How does BM25 rank documents?")
    assert "bm25" in res.context_ids
    assert len(res.context_ids) == 3
    assert res.scores == sorted(res.scores, reverse=True)


def test_answer_is_grounded_in_context():
    res = _rag().answer("What is Langfuse used for?")
    assert res.answer
    # the mock answers strictly from CONTEXT, so faithfulness is high
    assert faithfulness(res.answer, res.contexts) >= 0.8


def test_k_controls_retrieval_depth():
    assert len(_rag(k=1).answer("What is BM25?").context_ids) == 1
    assert len(_rag(k=5).answer("What is BM25?").context_ids) == 5
