"""Experiment runner — A/B compare RAG configurations on the same golden dataset.

The canonical experiment here is retrieval depth: a shallow retriever (k=1) often
misses the gold document, which shows up as lower context_recall, hit_rate and MRR
than a deeper one (k=3). The flip side — precision@k and judge_correctness can dip
as distractor passages enter the context — is exactly the trade-off you want
numbers for instead of vibes.
"""

from __future__ import annotations

from pathlib import Path

from llm_eval.config import Settings, get_settings
from llm_eval.harness import EvalHarness, EvalReport, load_dataset
from llm_eval.rag import RagConfig, RagSystem

_ROOT = Path(__file__).resolve().parents[2]
COMPARISON = _ROOT / "reports" / "experiment_comparison.md"

_METRIC_ORDER = [
    "faithfulness",
    "answer_relevancy",
    "context_recall",
    "judge_correctness",
    "hit_rate",
    "mrr",
    "precision_at_k",
]


def compare(configs: list[RagConfig], settings: Settings | None = None) -> list[EvalReport]:
    settings = settings or get_settings()
    harness = EvalHarness(settings)
    dataset = load_dataset()
    reports = []
    for cfg in configs:
        rag = RagSystem(settings, config=cfg)
        reports.append(harness.evaluate(rag, dataset))
    return reports


def write_comparison(reports: list[EvalReport], path: Path | None = None) -> Path:
    path = path or COMPARISON
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "| Metric | " + " | ".join(r.config_name for r in reports) + " | Δ (last−first) |"
    sep = "| --- | " + " | ".join("---" for _ in reports) + " | --- |"
    lines = [
        "# Experiment comparison",
        "",
        f"Provider: `{reports[0].provider}` · examples: {reports[0].n}",
        "",
        header,
        sep,
    ]
    for metric in _METRIC_ORDER:
        values = [r.aggregate[metric] for r in reports]
        delta = values[-1] - values[0]
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "=")
        cells = " | ".join(f"{v:.3f}" for v in values)
        lines.append(f"| {metric} | {cells} | {arrow} {delta:+.3f} |")
    lines.append("")
    lines.append(
        "> Deeper retrieval recovers gold documents a shallow retriever misses, lifting "
        "**context_recall**, **hit_rate** and **MRR**. But the extra passages are distractors "
        "for already-easy questions, so **precision@k** falls and **judge_correctness** can dip "
        "slightly — a real precision/recall trade-off you only see because it is measured."
    )
    lines.append("")
    path.write_text("\n".join(lines))
    return path


def _print_comparison(reports: list[EvalReport]) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title="experiment comparison")
        table.add_column("metric")
        for r in reports:
            table.add_column(r.config_name, justify="right")
        for metric in _METRIC_ORDER:
            table.add_row(metric, *[f"{r.aggregate[metric]:.3f}" for r in reports])
        Console().print(table)
    except ImportError:
        for r in reports:
            print(r.config_name, r.aggregate)


def main() -> int:
    settings = get_settings()
    configs = [
        RagConfig(name="k=1", k=1),
        RagConfig(name="k=3", k=3),
        RagConfig(name="k=5", k=5),
    ]
    reports = compare(configs, settings)
    path = write_comparison(reports)
    _print_comparison(reports)
    print(f"\nComparison written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
