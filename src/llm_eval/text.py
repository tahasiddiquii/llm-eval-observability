"""Shared text utilities for metric computation."""

from __future__ import annotations

import re

STOPWORDS = {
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
    "was",
    "were",
    "or",
    "its",
    "their",
    "they",
    "you",
    "your",
    "about",
    "at",
    "if",
    "not",
    "no",
}


def content_tokens(text: str) -> set[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}
