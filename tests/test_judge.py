"""LLM-as-a-judge correctness, exercised against the deterministic mock judge."""

from __future__ import annotations

from llm_eval.config import Settings
from llm_eval.metrics.judge import judge_correctness
from llm_eval.providers import get_provider


def _judge():
    settings = Settings(default_provider="mock")
    return get_provider("mock", settings), settings.judge_model_name()


def test_judge_high_for_matching_answer():
    provider, model = _judge()
    ref = "BM25 ranks documents by term frequency"
    score = judge_correctness(provider, model, "How does BM25 rank?", ref, ref)
    assert score >= 0.8


def test_judge_low_for_unrelated_answer():
    provider, model = _judge()
    score = judge_correctness(
        provider,
        model,
        "How does BM25 rank?",
        "bananas are yellow",
        "BM25 ranks documents by term frequency",
    )
    assert score <= 0.2


def test_judge_empty_reference_is_zero():
    provider, model = _judge()
    assert judge_correctness(provider, model, "q", "a", "") == 0.0
