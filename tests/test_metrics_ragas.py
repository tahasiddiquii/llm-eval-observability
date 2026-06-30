"""RAGAS-style lexical metrics: faithfulness, answer_relevancy, context_recall."""

from __future__ import annotations

from llm_eval.metrics.ragas_like import answer_relevancy, context_recall, faithfulness


def test_faithfulness_fully_grounded():
    assert faithfulness("BM25 ranks documents", ["BM25 ranks documents by term frequency"]) == 1.0


def test_faithfulness_unsupported_is_zero():
    assert faithfulness("quantum banana spaceship", ["BM25 ranks documents"]) == 0.0


def test_faithfulness_empty_answer_is_zero():
    assert faithfulness("", ["anything"]) == 0.0


def test_answer_relevancy_addresses_question():
    high = answer_relevancy("BM25 ranks documents by frequency", "How does BM25 rank documents?")
    low = answer_relevancy("the weather is sunny today", "How does BM25 rank documents?")
    assert high > low
    assert high > 0.5


def test_context_recall_present_reference():
    assert context_recall(["BM25 ranks documents by term frequency"], "BM25 ranks documents") == 1.0
    assert context_recall(["unrelated text"], "BM25 ranks documents") < 0.5
