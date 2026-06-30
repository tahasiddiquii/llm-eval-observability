"""The RAG system under test.

A deliberately small, transparent retrieve-then-generate QA system. It is the
*thing being evaluated* — the evaluation harness treats it as a black box and
scores its outputs. Retrieval depth (`k`) and prompt style are configurable so
experiments can A/B them and the metrics can show the difference.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

from llm_eval.config import Settings
from llm_eval.providers import LLMMessage, get_provider
from llm_eval.providers.base import LLMProvider

_CORPUS_PATH = Path(__file__).resolve().parents[2] / "data" / "corpus.jsonl"


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_corpus(path: Path | None = None) -> list[dict]:
    path = path or _CORPUS_PATH
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class RagConfig:
    name: str = "baseline"
    k: int = 3
    prompt_style: str = "strict"  # "strict" (grounded) | "loose"
    model: str = "mock-small"


@dataclass
class RagResult:
    answer: str
    contexts: list[str] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


_STRICT = (
    "You are a careful assistant. Answer the QUESTION using ONLY the CONTEXT. "
    "If the context does not contain the answer, say you don't know. Be concise."
)
_LOOSE = "Answer the question. Use the context if helpful."


class RagSystem:
    def __init__(
        self,
        settings: Settings,
        corpus: list[dict] | None = None,
        config: RagConfig | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.config = config or RagConfig(k=settings.retrieval_k)
        self.corpus = corpus or load_corpus()
        self._ids = [d["id"] for d in self.corpus]
        self._texts = [d["text"] for d in self.corpus]
        self._bm25 = BM25Okapi([_tok(t) for t in self._texts])
        self.provider = provider or get_provider(settings.default_provider, settings)

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[str, str, float]]:
        k = k or self.config.k
        scores = self._bm25.get_scores(_tok(question))
        ranked = sorted(
            zip(self._ids, self._texts, scores, strict=True), key=lambda x: x[2], reverse=True
        )
        return [(i, t, float(s)) for i, t, s in ranked[:k]]

    def answer(self, question: str) -> RagResult:
        retrieved = self.retrieve(question)
        context_block = "\n".join(f"[{i}] {t}" for i, t, _ in retrieved)
        system = (
            (_STRICT if self.config.prompt_style == "strict" else _LOOSE)
            + "\n\nCONTEXT:\n"
            + context_block
        )
        messages = [LLMMessage("system", system), LLMMessage("user", f"QUESTION: {question}")]
        result = self.provider.complete(
            messages, model=self.config.model, temperature=0.0, max_tokens=256
        )
        return RagResult(
            answer=result.text.strip(),
            contexts=[t for _, t, _ in retrieved],
            context_ids=[i for i, _, _ in retrieved],
            scores=[s for _, _, s in retrieved],
            usage={
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
            },
        )
