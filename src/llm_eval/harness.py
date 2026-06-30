"""The evaluation harness.

Runs a golden dataset through the RAG system under test, computes retrieval +
answer-quality + judge metrics, streams each example as a Langfuse trace with the
metrics attached as scores, writes a markdown report, and exposes a CI quality
gate. Deterministic and offline on the mock provider.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llm_eval.config import Settings, get_settings
from llm_eval.metrics import (
    RetrievalSample,
    answer_relevancy,
    context_recall,
    faithfulness,
    hit_rate,
    judge_correctness,
    mrr,
    precision_at_k,
)
from llm_eval.providers import get_provider
from llm_eval.rag import RagConfig, RagSystem
from llm_eval.tracing import Tracer

_ROOT = Path(__file__).resolve().parents[2]
DATASET = _ROOT / "data" / "qa.jsonl"
REPORT = _ROOT / "reports" / "eval_report.md"

# CI quality gate, tuned to the deterministic mock so green == reproducible.
THRESHOLDS = {
    "faithfulness": 0.60,
    "judge_correctness": 0.55,
    "hit_rate": 0.70,
}


@dataclass
class ExampleResult:
    id: str
    question: str
    answer: str
    gold_id: str
    retrieved_ids: list[str]
    rank: int | None
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    judge_correctness: float


@dataclass
class EvalReport:
    config_name: str
    provider: str
    n: int
    aggregate: dict[str, float]
    examples: list[ExampleResult] = field(default_factory=list)

    def passed(self) -> bool:
        return all(self.aggregate[k] >= thr for k, thr in THRESHOLDS.items())

    def failures(self) -> list[str]:
        return [k for k, thr in THRESHOLDS.items() if self.aggregate[k] < thr]


def load_dataset(path: Path | None = None) -> list[dict]:
    path = path or DATASET
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class EvalHarness:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.tracer = Tracer(self.settings)
        self.judge_provider = get_provider(self.settings.default_provider, self.settings)
        self.judge_model = self.settings.judge_model_name()

    def evaluate(self, rag: RagSystem, dataset: list[dict] | None = None) -> EvalReport:
        dataset = dataset or load_dataset()
        examples: list[ExampleResult] = []
        samples: list[RetrievalSample] = []

        for row in dataset:
            question, reference, gold = row["question"], row["reference"], row["gold_doc_id"]
            with self.tracer.trace(
                "eval-example",
                input=question,
                metadata={"id": row["id"], "config": rag.config.name},
            ) as span:
                result = rag.answer(question)
                f = faithfulness(result.answer, result.contexts)
                ar = answer_relevancy(result.answer, question)
                cr = context_recall(result.contexts, reference)
                jc = judge_correctness(
                    self.judge_provider, self.judge_model, question, result.answer, reference
                )
                sample = RetrievalSample(result.context_ids, gold)

                span.update(output=result.answer)
                span.score("faithfulness", f)
                span.score("answer_relevancy", ar)
                span.score("context_recall", cr)
                span.score("judge_correctness", jc)

                examples.append(
                    ExampleResult(
                        id=row["id"],
                        question=question,
                        answer=result.answer,
                        gold_id=gold,
                        retrieved_ids=result.context_ids,
                        rank=sample.rank,
                        faithfulness=round(f, 3),
                        answer_relevancy=round(ar, 3),
                        context_recall=round(cr, 3),
                        judge_correctness=round(jc, 3),
                    )
                )
                samples.append(sample)

        n = len(examples) or 1
        aggregate = {
            "faithfulness": round(sum(e.faithfulness for e in examples) / n, 3),
            "answer_relevancy": round(sum(e.answer_relevancy for e in examples) / n, 3),
            "context_recall": round(sum(e.context_recall for e in examples) / n, 3),
            "judge_correctness": round(sum(e.judge_correctness for e in examples) / n, 3),
            "hit_rate": round(hit_rate(samples), 3),
            "mrr": round(mrr(samples), 3),
            "precision_at_k": round(precision_at_k(samples, rag.config.k), 3),
        }
        return EvalReport(
            config_name=rag.config.name,
            provider=self.settings.default_provider,
            n=len(examples),
            aggregate=aggregate,
            examples=examples,
        )


def write_report(report: EvalReport, path: Path | None = None) -> Path:
    path = path or REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation report",
        "",
        f"Config: `{report.config_name}` · provider: `{report.provider}` · examples: {report.n}",
        "",
        "## Gated metrics",
        "",
        "| Metric | Value | Threshold | Pass |",
        "| --- | --- | --- | --- |",
    ]
    for key, thr in THRESHOLDS.items():
        val = report.aggregate[key]
        lines.append(f"| {key} | {val:.3f} | {thr:.2f} | {'✅' if val >= thr else '❌'} |")
    lines += ["", "## All metrics", "", "| Metric | Value |", "| --- | --- |"]
    for key, val in report.aggregate.items():
        lines.append(f"| {key} | {val:.3f} |")
    lines += [
        "",
        "## Per-example",
        "",
        "| id | gold | rank | faithful | relevancy | ctx_recall | judge |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in report.examples:
        rank = e.rank if e.rank is not None else "—"
        lines.append(
            f"| {e.id} | {e.gold_id} | {rank} | {e.faithfulness:.2f} | "
            f"{e.answer_relevancy:.2f} | {e.context_recall:.2f} | {e.judge_correctness:.2f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines))
    return path


def _print_table(report: EvalReport) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title=f"eval · {report.config_name} · {report.provider}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        table.add_column("gate", justify="center")
        for key, val in report.aggregate.items():
            gate = ""
            if key in THRESHOLDS:
                gate = "PASS" if val >= THRESHOLDS[key] else "FAIL"
            table.add_row(key, f"{val:.3f}", gate)
        Console().print(table)
    except ImportError:
        print(asdict(report)["aggregate"])


def main() -> int:
    settings = get_settings()
    rag = RagSystem(settings, config=RagConfig(name="default", k=settings.retrieval_k))
    harness = EvalHarness(settings)
    report = harness.evaluate(rag)
    path = write_report(report)
    _print_table(report)
    print(f"\nReport written to {path}")
    if harness.tracer.active:
        print(f"Traces + scores streamed to Langfuse at {settings.langfuse_host}")
    if not report.passed():
        print(f"QUALITY GATE FAILED: {report.failures()}")
        return 1
    print("QUALITY GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
