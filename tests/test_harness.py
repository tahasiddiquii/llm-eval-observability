"""End-to-end harness + experiment behaviour on the deterministic mock."""

from __future__ import annotations

from llm_eval.config import Settings
from llm_eval.experiments import compare
from llm_eval.harness import THRESHOLDS, EvalHarness
from llm_eval.rag import RagConfig, RagSystem


def test_quality_gate_passes_on_mock():
    settings = Settings(default_provider="mock", retrieval_k=3)
    rag = RagSystem(settings, config=RagConfig(name="default", k=3))
    report = EvalHarness(settings).evaluate(rag)

    assert report.n == 12
    assert report.passed(), f"gate failed on: {report.failures()}"
    for metric, threshold in THRESHOLDS.items():
        assert report.aggregate[metric] >= threshold


def test_report_exposes_all_metrics():
    settings = Settings(default_provider="mock")
    report = EvalHarness(settings).evaluate(RagSystem(settings, config=RagConfig(k=3)))
    for metric in ("faithfulness", "answer_relevancy", "context_recall", "mrr", "precision_at_k"):
        assert metric in report.aggregate
    assert len(report.examples) == 12


def test_deeper_retrieval_improves_recall():
    settings = Settings(default_provider="mock")
    reports = compare(
        [RagConfig(name="k1", k=1), RagConfig(name="k3", k=3), RagConfig(name="k5", k=5)],
        settings,
    )
    recall = [r.aggregate["context_recall"] for r in reports]
    hit = [r.aggregate["hit_rate"] for r in reports]
    precision = [r.aggregate["precision_at_k"] for r in reports]

    assert recall[0] <= recall[1] <= recall[2]  # recall rises with depth
    assert hit[0] <= hit[1]  # gold docs recovered
    assert precision[0] >= precision[2]  # precision falls with depth
