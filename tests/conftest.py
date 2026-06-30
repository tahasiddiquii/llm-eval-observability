"""Hermetic fixtures: clear provider/Langfuse env and reset the provider cache."""

from __future__ import annotations

import pytest

from llm_eval.providers import reset_cache

_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEFAULT_PROVIDER",
    "JUDGE_MODEL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "RETRIEVAL_K",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    for var in _VARS:
        monkeypatch.delenv(var, raising=False)
    reset_cache()
    yield
    reset_cache()
