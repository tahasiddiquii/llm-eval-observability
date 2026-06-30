# Architecture

## The core idea

There are two systems here, and keeping them separate is the whole point:

1. **The system under test** — a small retrieve-then-generate RAG QA system
   (`RagSystem`). It is deliberately simple and transparent so the evaluation
   results are easy to reason about.
2. **The evaluation harness** — treats the RAG system as a black box, runs a
   golden dataset through it, scores the outputs along several axes, records each
   run as an observable trace, and gates CI on the aggregate scores.

This mirrors how you actually ship LLM features: the product code is one thing;
the evaluation + observability scaffolding around it is what lets you change the
product code with confidence.

## Flow

```mermaid
flowchart TD
    subgraph data[Golden data]
        C[corpus.jsonl] 
        Q[qa.jsonl<br/>question · gold_doc_id · reference]
    end

    subgraph sut[System under test]
        R[RagSystem]
        BM[BM25 retrieve top-k]
        GEN[Grounded generate<br/>answer from CONTEXT only]
        R --> BM --> GEN
    end

    subgraph harness[Evaluation harness]
        EV[EvalHarness.evaluate]
        M1[retrieval: hit_rate · mrr · precision@k]
        M2[ragas-like: faithfulness · answer_relevancy · context_recall]
        M3[LLM-as-a-judge: correctness]
        AGG[Aggregate + EvalReport]
        GATE{Quality gate<br/>THRESHOLDS}
    end

    OBS[(Langfuse<br/>traces + scores)]

    C --> R
    Q --> EV
    EV --> R
    GEN --> EV
    EV --> M1 & M2 & M3 --> AGG --> GATE
    EV -. per-example span + scores .-> OBS
    GATE -->|pass| OK[exit 0 · report]
    GATE -->|fail| BAD[exit 1 · failures]
```

## Metrics, and why each one

| Metric | Question it answers | Failure it catches |
| --- | --- | --- |
| `hit_rate` | Did the retriever find the gold doc at all? | Retrieval misses. |
| `mrr` | How highly was the gold doc ranked? | Right doc buried under distractors. |
| `precision_at_k` | How much of the context is signal vs noise? | Over-retrieval. |
| `faithfulness` | Is the answer grounded in the retrieved context? | Hallucination. |
| `answer_relevancy` | Does the answer address the question? | On-topic-but-evasive answers. |
| `context_recall` | Did the context contain the reference's facts? | Retrieval that looks right but lacks the key fact. |
| `judge_correctness` | Does a model-grader think the answer matches the reference? | Subtle, lexically-plausible-but-wrong answers. |

No single metric is sufficient — a faithful answer can be irrelevant; a retrieved
gold doc can still yield a wrong answer. The harness reports all of them and gates
on a chosen subset (`THRESHOLDS`).

## Observability

Every example is wrapped in a Langfuse span via `Tracer.trace(...)`. Inputs,
outputs, and all metric values are attached as **scores** so you can slice quality
by question, watch it over time, and catch regressions per-example rather than only
in aggregate. The Langfuse client is fully optional and guarded: with no keys set,
`Tracer.active` is `False` and every call is a no-op, so the suite stays offline.

## Determinism

The `mock` provider is keyword/overlap based: it grounds answers in the retrieved
context and grades by token overlap against the reference. That makes the entire
pipeline reproducible with zero keys — which is exactly what lets CI gate on real
numbers. Swap `DEFAULT_PROVIDER=openai|anthropic` (and optionally the `ragas`
extra) to run the same harness against real models without changing any metric
names or report formats.
