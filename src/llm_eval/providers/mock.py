"""Deterministic offline provider.

Two roles, selected by markers the harness puts in the system prompt:

* default       — answer a question *grounded in the provided CONTEXT* (so the
  system under test produces faithful, evaluable answers with no network).
* JUDGE_PROTOCOL — act as an LLM-as-a-judge and return a JSON score.

This is what makes every metric in this repo reproducible with zero API keys.
"""

from __future__ import annotations

import json
import re

from llm_eval.providers.base import LLMMessage, LLMResult

_STOP = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "of",
    "to",
    "and",
    "in",
    "on",
    "for",
    "with",
    "what",
    "how",
    "why",
    "do",
    "does",
    "this",
    "that",
    "it",
    "as",
    "by",
    "be",
    "which",
    "who",
    "whom",
    "from",
    "into",
    "using",
    "use",
}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


class MockProvider:
    name = "mock"

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResult:
        system = " ".join(m.content for m in messages if m.role == "system")
        full = "\n".join(m.content for m in messages)
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")

        text = self._judge(full) if "JUDGE_PROTOCOL" in system else self._answer(full, user)

        return LLMResult(
            text=text,
            prompt_tokens=max(1, len(full.split())),
            completion_tokens=max(1, len(text.split())),
            model=model,
        )

    # -- grounded answering ---------------------------------------------- #
    def _answer(self, full: str, user: str) -> str:
        contexts = self._contexts(full)
        if not contexts:
            return f"I don't have enough context to answer: {user.strip()[:120]}"
        question = self._question(user)
        q = _tokens(question)
        # Pick the context sentence with the most overlap with the question,
        # so the answer is faithful AND relevant.
        best = max(contexts, key=lambda c: len(_tokens(c) & q))
        sentence = re.split(r"(?<=[.!?])\s+", best.strip())[0]
        return sentence if sentence.endswith((".", "!", "?")) else sentence + "."

    @staticmethod
    def _contexts(full: str) -> list[str]:
        # Context docs are injected as "[doc-id] text" lines under a CONTEXT: header.
        block = ""
        idx = full.find("CONTEXT:")
        if idx != -1:
            block = full[idx + len("CONTEXT:") :]
        nxt = re.search(r"\nQUESTION:|\nQuestion:", block)
        if nxt:
            block = block[: nxt.start()]
        return [m.group(1).strip() for m in re.finditer(r"\[[^\]]+\]\s*(.+)", block)]

    @staticmethod
    def _question(user: str) -> str:
        m = re.search(r"(?:QUESTION:|Question:)\s*(.+)", user, re.S)
        return (m.group(1) if m else user).strip()

    # -- llm-as-a-judge --------------------------------------------------- #
    def _judge(self, full: str) -> str:
        answer = self._section(full, "ANSWER:")
        reference = self._section(full, "REFERENCE:")
        score = self._overlap(answer, reference)
        verdict = "correct" if score >= 0.5 else "incorrect"
        return json.dumps({"score": round(score, 2), "verdict": verdict})

    @staticmethod
    def _section(text: str, label: str) -> str:
        idx = text.find(label)
        if idx == -1:
            return ""
        rest = text[idx + len(label) :]
        nxt = re.search(r"\n[A-Z]{3,}:", rest)
        return rest[: nxt.start()].strip() if nxt else rest.strip()

    @staticmethod
    def _overlap(answer: str, reference: str) -> float:
        a, r = _tokens(answer), _tokens(reference)
        if not r:
            return 1.0 if a else 0.0
        return min(1.0, len(a & r) / len(r))
