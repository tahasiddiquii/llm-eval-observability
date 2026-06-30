# AGENTS.md

Operating guide for AI coding agents (and humans) working in this repo.

## What this project is

An **LLM/RAG evaluation + observability harness**. A small, transparent RAG system
(`src/llm_eval/rag.py`) is the *thing under test*; the harness
(`src/llm_eval/harness.py`) runs a golden dataset through it, computes retrieval +
answer-quality + LLM-as-a-judge metrics, streams each example to Langfuse as a trace
with scores attached, writes a markdown report, and enforces a CI quality gate.

## Golden rules

1. **Stay offline by default.** Everything must run and pass with **zero API keys**
   on the deterministic `mock` provider. Never make the test suite or the eval gate
   require network or secrets.
2. **Never fabricate metrics.** Every number in `reports/*_example.md` and the README
   must be real, reproducible output of `llm-eval eval` / `llm-eval compare` on the
   mock provider. If you change scoring, regenerate the reports.
3. **Determinism.** The mock provider is keyword/overlap based and must stay
   deterministic. Don't introduce randomness without seeding.
4. **Keep metric names stable.** Reports and the Langfuse score keys depend on them
   (`faithfulness`, `answer_relevancy`, `context_recall`, `judge_correctness`,
   `hit_rate`, `mrr`, `precision_at_k`).

## Architecture (one breath)

```
data/{corpus,qa}.jsonl → RagSystem (BM25 retrieve → grounded generate)
        → EvalHarness.evaluate → metrics/* → EvalReport (+ Langfuse traces/scores)
        → write_report / quality gate
experiments.compare → same dataset, multiple RagConfig (k) → comparison table
```

## Layout

| Path | Purpose |
| --- | --- |
| `src/llm_eval/rag.py` | The RAG system under test (BM25 + grounded prompt). |
| `src/llm_eval/harness.py` | Eval loop, aggregation, report, quality gate (`THRESHOLDS`). |
| `src/llm_eval/experiments.py` | A/B compare retrieval depth. |
| `src/llm_eval/metrics/` | `retrieval` (hit_rate/mrr/precision@k), `ragas_like`, `judge`. |
| `src/llm_eval/providers/` | `mock` (offline), `openai`, `anthropic`, `registry`. |
| `src/llm_eval/tracing.py` | Guarded Langfuse wrapper (`Tracer`/`Span`, no-op if disabled). |
| `data/` | `corpus.jsonl` (docs), `qa.jsonl` (golden questions + references). |
| `reports/` | `*_example.md` committed; live `eval_report.md` is gitignored. |

## Workflow

```bash
make dev      # venv + install -e .[dev]
make lint     # ruff check + format --check
make test     # pytest (offline)
make eval     # llm-eval eval  (writes reports/eval_report.md, runs the gate)
make compare  # llm-eval compare
```

Before committing: `make fmt && make lint && make test && make eval`.

## Conventions

- Python 3.12, ruff for lint+format (config in `pyproject.toml`).
- Providers are constructed via `get_provider(name, settings)` and cached.
- Add new providers by subclassing `LLMProvider` and registering in `registry.py`.
- Langfuse calls go through `_safe(...)` so a missing/broken client never crashes a run.
