> Committed example output of `llm-eval compare` on the deterministic **mock**
> provider — reproducible with zero API keys.

# Experiment comparison

Provider: `mock` · examples: 12

| Metric | k=1 | k=3 | k=5 | Δ (last−first) |
| --- | --- | --- | --- | --- |
| faithfulness | 1.000 | 1.000 | 1.000 | = +0.000 |
| answer_relevancy | 0.688 | 0.708 | 0.708 | ▲ +0.020 |
| context_recall | 0.779 | 0.956 | 0.971 | ▲ +0.192 |
| judge_correctness | 0.770 | 0.724 | 0.724 | ▼ -0.046 |
| hit_rate | 0.750 | 1.000 | 1.000 | ▲ +0.250 |
| mrr | 0.750 | 0.861 | 0.861 | ▲ +0.111 |
| precision_at_k | 0.750 | 0.333 | 0.200 | ▼ -0.550 |

> Deeper retrieval recovers gold documents a shallow retriever misses, lifting
> **context_recall**, **hit_rate** and **MRR**. But the extra passages are distractors
> for already-easy questions, so **precision@k** falls and **judge_correctness** can dip
> slightly — a real precision/recall trade-off you only see because it is measured.

## Takeaway

`k=3` is the sweet spot for this corpus: it captures the recall gains (hit-rate
0.75 → 1.00) without the precision collapse of `k=5`. The decision is data-driven,
not guessed — which is the entire point of an evaluation harness.
