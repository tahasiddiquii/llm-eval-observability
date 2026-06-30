"""LLM-as-a-judge correctness metric.

Asks a model (real or the deterministic mock) to grade an answer against a
reference and return a JSON score. The ``JUDGE_PROTOCOL`` marker switches the
mock provider into judge mode so this is reproducible offline.
"""

from __future__ import annotations

import json
import re

from llm_eval.providers.base import LLMMessage, LLMProvider

JUDGE_SYSTEM = (
    "You are a strict evaluation judge. JUDGE_PROTOCOL "
    'Return exactly one JSON object: {"score": <float 0..1>, "verdict": "correct|incorrect"}. '
    "Grade how well ANSWER matches the REFERENCE meaning for the QUESTION."
)


def judge_correctness(
    provider: LLMProvider,
    model: str,
    question: str,
    answer: str,
    reference: str,
) -> float:
    if not reference:
        return 0.0
    messages = [
        LLMMessage("system", JUDGE_SYSTEM),
        LLMMessage(
            "user",
            "Grade how well ANSWER matches REFERENCE and return one JSON object.\n\n"
            f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nREFERENCE:\n{reference}",
        ),
    ]
    text = provider.complete(messages, model=model, temperature=0.0, max_tokens=200).text
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return 0.0
    try:
        return max(0.0, min(1.0, float(json.loads(match.group(0)).get("score", 0.0))))
    except (ValueError, json.JSONDecodeError):
        return 0.0
