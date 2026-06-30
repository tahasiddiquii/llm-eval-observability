> Committed example output of `llm-eval eval` on the deterministic **mock**
> provider — reproduce it verbatim with zero API keys. Swap `DEFAULT_PROVIDER`
> for a real model-graded run that also streams traces + scores to Langfuse.

# Evaluation report

Config: `default` · provider: `mock` · examples: 12

## Gated metrics

| Metric | Value | Threshold | Pass |
| --- | --- | --- | --- |
| faithfulness | 1.000 | 0.60 | ✅ |
| judge_correctness | 0.724 | 0.55 | ✅ |
| hit_rate | 1.000 | 0.70 | ✅ |

## All metrics

| Metric | Value |
| --- | --- |
| faithfulness | 1.000 |
| answer_relevancy | 0.708 |
| context_recall | 0.956 |
| judge_correctness | 0.724 |
| hit_rate | 1.000 |
| mrr | 0.861 |
| precision_at_k | 0.333 |

## Per-example

| id | gold | rank | faithful | relevancy | ctx_recall | judge |
| --- | --- | --- | --- | --- | --- | --- |
| q1 | langfuse | 1 | 1.00 | 0.75 | 1.00 | 1.00 |
| q2 | llm-judge | 1 | 1.00 | 0.80 | 1.00 | 1.00 |
| q3 | faithfulness | 1 | 1.00 | 0.50 | 0.90 | 0.27 |
| q4 | answer-relevancy | 1 | 1.00 | 0.75 | 1.00 | 1.00 |
| q5 | context-precision | 2 | 1.00 | 1.00 | 1.00 | 0.25 |
| q6 | context-recall | 3 | 1.00 | 0.60 | 0.90 | 0.27 |
| q7 | ragas | 1 | 1.00 | 0.25 | 0.91 | 0.91 |
| q8 | bm25 | 1 | 1.00 | 0.75 | 0.92 | 0.92 |
| q9 | dense | 1 | 1.00 | 0.60 | 0.92 | 0.92 |
| q10 | hallucination | 1 | 1.00 | 0.75 | 0.92 | 0.92 |
| q11 | eval-gate | 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| q12 | golden-dataset | 2 | 1.00 | 0.75 | 1.00 | 0.23 |

### Reading the low-judge rows

`q3`, `q5`, `q6`, `q12` score low on `judge_correctness` even when the gold doc was
retrieved: the system-under-test grounded its answer in a *neighbouring* passage
that shares the question's wording (e.g. "context precision" vs "context recall").
That is exactly the kind of subtle, lexically-plausible-but-wrong answer a single
aggregate accuracy number would hide — and why per-example traces matter.
