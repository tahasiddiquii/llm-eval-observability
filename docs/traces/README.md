# Traces

Each evaluation example is recorded as a Langfuse trace with the metric values
attached as **scores**, so quality is observable per-example, not just in aggregate.

## Capture your own

```bash
docker compose --profile observability up -d   # local Langfuse at :3000
# create a project, copy the keys, then:
export LANGFUSE_PUBLIC_KEY=pk-...
export LANGFUSE_SECRET_KEY=sk-...
export LANGFUSE_HOST=http://localhost:3000
llm-eval eval
```

With no keys set, tracing is a no-op (`Tracer.active == False`) and the harness
runs fully offline — so CI and the test suite never depend on Langfuse.

## What a trace contains

- **span** `eval-example` — one per golden question.
- **input** — the question; **output** — the RAG system's answer.
- **metadata** — example `id` and the active `RagConfig` name.
- **scores** — `faithfulness`, `answer_relevancy`, `context_recall`,
  `judge_correctness` (retrieval metrics are aggregated in the report).

## Screenshots

Drop PNGs of the Langfuse trace + scores view here and reference them from the
top-level `README.md` so reviewers see the observability story without running
anything:

- `traces-overview.png` — the run, one row per example with scores.
- `trace-detail.png` — a single example's span, input/output, and score panel.
