# llm-eval-observability

> **You can't improve what you can't measure — or see.** An evaluation *and*
> observability harness for LLM/RAG systems: RAGAS-style metrics, LLM-as-a-judge,
> experiment A/B comparison, and full Langfuse traces — gated in CI.

[![CI](https://github.com/tahasiddiquii/llm-eval-observability/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/llm-eval-observability/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Traced with Langfuse](https://img.shields.io/badge/observability-Langfuse-blue.svg)](https://langfuse.com)

This repo evaluates a small RAG system **as a black box** and scores it on the
metrics that actually matter in production — faithfulness, answer relevancy,
context recall, retrieval hit-rate/MRR, and LLM-as-a-judge correctness — while
streaming every evaluated example to **Langfuse** as a trace with the metrics
attached as scores. A CI quality gate fails the build when any metric regresses.

It runs **end-to-end with zero API keys** on a deterministic offline provider, so
every number in [`reports/eval_report_example.md`](reports/eval_report_example.md)
is reproducible. Point it at OpenAI/Anthropic and Langfuse with a few env vars for
a real model-graded run.

---

## The evaluation loop

```mermaid
flowchart LR
    DS[("Golden dataset<br/>question · reference · gold doc")] --> SUT
    subgraph SUT["RAG system under test"]
        RET[BM25 retriever<br/>depth = k] --> GEN[Grounded generation]
    end
    SUT --> M

    subgraph M["Metrics"]
        direction TB
        RM[Retrieval<br/>hit-rate · MRR · P@k]
        QM[RAGAS-style<br/>faithfulness · relevancy · context-recall]
        JM[LLM-as-a-judge<br/>correctness vs reference]
    end

    M --> GATE{CI quality gate}
    GATE -->|pass| OK([merge])
    GATE -->|regress| FAIL([fail build])
    M -.scores per example.-> LF[(Langfuse traces + scores)]
```

---

## What this demonstrates

| Capability | Where it lives |
| --- | --- |
| RAGAS-style faithfulness / answer-relevancy / context-recall | [`metrics/ragas_like.py`](src/llm_eval/metrics/ragas_like.py) |
| Retrieval metrics — hit-rate, MRR, precision@k | [`metrics/retrieval.py`](src/llm_eval/metrics/retrieval.py) |
| LLM-as-a-judge correctness | [`metrics/judge.py`](src/llm_eval/metrics/judge.py) |
| Langfuse tracing with per-metric **scores** | [`tracing.py`](src/llm_eval/tracing.py) |
| Experiment A/B comparison (retrieval depth) | [`experiments.py`](src/llm_eval/experiments.py) |
| Reproducible CI quality gate | [`harness.py`](src/llm_eval/harness.py) + [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| RAG system under test (swappable) | [`rag.py`](src/llm_eval/rag.py) |
| Provider abstraction (mock / OpenAI / Anthropic) | [`providers/`](src/llm_eval/providers/) |

---

## Quickstart (no Docker, no API keys)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Evaluate the RAG system and write reports/eval_report.md (+ CI gate)
llm-eval eval

# A/B compare retrieval depth (k=1 vs k=3 vs k=5) -> reports/experiment_comparison.md
llm-eval compare

# Ask the system under test a single question
llm-eval ask "What does faithfulness measure in RAG evaluation?"
```

### Use real models + Langfuse

```bash
cp .env.example .env
# DEFAULT_PROVIDER=openai, OPENAI_API_KEY=...   (judge becomes a real model)
# LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY      (stream traces + scores)
```

The metric definitions don't change — only what's being graded.

---

## Why two configs differ (the point of evals)

`llm-eval compare` runs the same dataset at different retrieval depths. A shallow
retriever misses gold documents; deeper retrieval recovers them — and the metrics
*show* it instead of you guessing. See
[`reports/experiment_comparison_example.md`](reports/experiment_comparison_example.md).

---

## Design decisions

- **Offline-first & deterministic.** A mock provider grounds answers in retrieved
  context and doubles as a deterministic judge, so the whole suite is reproducible
  in CI with zero keys or spend. Swap providers with one env var.
- **Metrics are honest lexical implementations.** Faithfulness, relevancy, and
  context-recall are computed transparently (token-level), with an optional
  `ragas` extra for model-graded versions — same metric names, comparable reports.
- **Observability is a first-class output.** Every evaluated example is a Langfuse
  trace and every metric is a Langfuse score, which is how you track quality over
  time and catch regressions in prod, not just in CI.
- **Evaluation gates merges.** The CI workflow runs the golden dataset and fails if
  faithfulness, judge-correctness, or hit-rate drop below threshold.

---

## Project structure

```
src/llm_eval/
  harness.py         # runs the dataset, computes metrics, writes report, CI gate
  experiments.py     # A/B compare RAG configs
  rag.py             # the RAG system under test (BM25 + grounded generation)
  tracing.py         # Langfuse traces + scores (guarded, offline-safe)
  metrics/           # ragas_like · retrieval · judge
  providers/         # mock | openai | anthropic
data/                # corpus.jsonl + qa.jsonl (golden dataset)
reports/             # committed example reports
tests/               # pytest, fully offline
```

---

## Tech

Python · Pydantic · **Langfuse** · BM25 · RAGAS-style metrics · LLM-as-a-judge · pytest · Ruff · GitHub Actions

---

Built by [Taha Siddiqui](https://github.com/tahasiddiquii) — AI engineer focused on agent harness engineering and LLM observability. Part of a four-repo series: [agent harness](https://github.com/tahasiddiquii/ai-harness), evaluation & observability (this repo), [guardrails & red-teaming](https://github.com/tahasiddiquii/llm-guardrails-redteam), and [hybrid + graph RAG](https://github.com/tahasiddiquii/hybrid-graph-rag).
