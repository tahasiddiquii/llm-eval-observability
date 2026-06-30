"""Retrieval metrics: rank, hit-rate, MRR, precision@k."""

from __future__ import annotations

from llm_eval.metrics.retrieval import RetrievalSample, hit_rate, mrr, precision_at_k


def test_rank_found_and_missing():
    assert RetrievalSample(["a", "b", "c"], "b").rank == 2
    assert RetrievalSample(["a", "b"], "z").rank is None


def test_hit_rate():
    samples = [RetrievalSample(["a"], "a"), RetrievalSample(["b"], "z")]
    assert hit_rate(samples) == 0.5
    assert hit_rate([]) == 0.0


def test_mrr_uses_reciprocal_rank():
    assert mrr([RetrievalSample(["x", "a"], "a")]) == 0.5
    assert mrr([RetrievalSample(["a"], "a")]) == 1.0
    assert mrr([RetrievalSample(["x"], "a")]) == 0.0


def test_precision_at_k_one_gold():
    # single gold doc among k=3 retrieved → 1/3
    assert round(precision_at_k([RetrievalSample(["a", "b", "c"], "a")], 3), 3) == 0.333
    # miss → 0
    assert precision_at_k([RetrievalSample(["a", "b", "c"], "z")], 3) == 0.0
    assert precision_at_k([RetrievalSample(["a"], "a")], 0) == 0.0
