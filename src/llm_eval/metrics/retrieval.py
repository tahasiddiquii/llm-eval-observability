"""Information-retrieval metrics for the retriever inside the RAG system.

Each example carries the retrieved ``context_ids`` (ranked) and the single
``gold_doc_id`` that should have been retrieved.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievalSample:
    retrieved_ids: list[str]
    gold_id: str

    @property
    def rank(self) -> int | None:
        """1-based rank of the gold doc, or None if not retrieved."""
        for i, doc_id in enumerate(self.retrieved_ids, start=1):
            if doc_id == self.gold_id:
                return i
        return None


def hit_rate(samples: list[RetrievalSample]) -> float:
    """Fraction of questions whose gold doc was retrieved (recall@k)."""
    if not samples:
        return 0.0
    return sum(1 for s in samples if s.rank is not None) / len(samples)


def mrr(samples: list[RetrievalSample]) -> float:
    """Mean reciprocal rank of the gold document."""
    if not samples:
        return 0.0
    return sum((1.0 / s.rank) if s.rank else 0.0 for s in samples) / len(samples)


def precision_at_k(samples: list[RetrievalSample], k: int) -> float:
    """Mean precision@k. With one gold doc per question, a hit contributes 1/k."""
    if not samples or k <= 0:
        return 0.0
    return sum((1.0 / k) if (s.rank is not None and s.rank <= k) else 0.0 for s in samples) / len(
        samples
    )
