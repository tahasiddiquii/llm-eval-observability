"""RAGAS-style answer-quality metrics.

These are deterministic *lexical* implementations of the RAGAS ideas so the whole
suite runs offline with zero keys and reproducible numbers:

* faithfulness     — is the answer grounded in the retrieved context?
* answer_relevancy — does the answer actually address the question?
* context_recall   — did the context contain the reference answer's information?

For a real, model-graded run, install the ``ragas`` extra and swap these in; the
harness keeps the same metric names so reports stay comparable.
"""

from __future__ import annotations

from llm_eval.text import content_tokens


def faithfulness(answer: str, contexts: list[str]) -> float:
    """Share of the answer's content tokens that are supported by the context."""
    a = content_tokens(answer)
    if not a:
        return 0.0
    ctx = set().union(*(content_tokens(c) for c in contexts)) if contexts else set()
    return len(a & ctx) / len(a)


def answer_relevancy(answer: str, question: str) -> float:
    """Share of the question's content tokens addressed by the answer."""
    q = content_tokens(question)
    if not q:
        return 0.0
    a = content_tokens(answer)
    return len(a & q) / len(q)


def context_recall(contexts: list[str], reference: str) -> float:
    """Share of the reference answer's content tokens present in the context."""
    ref = content_tokens(reference)
    if not ref:
        return 0.0
    ctx = set().union(*(content_tokens(c) for c in contexts)) if contexts else set()
    return len(ref & ctx) / len(ref)
