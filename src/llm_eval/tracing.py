"""Observability for evaluation runs.

Always records locally (so tests/CI are deterministic and offline); when Langfuse
keys are set it mirrors each evaluated example as a trace and attaches every metric
as a Langfuse *score* — which is exactly how you watch quality over time in prod.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

from llm_eval.config import Settings


def _init_langfuse(settings: Settings) -> Any | None:
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception:
        return None


def _safe(obj: Any, method: str, /, **kwargs: Any) -> Any:
    fn = getattr(obj, method, None)
    if fn is None:
        return None
    try:
        return fn(**kwargs)
    except Exception:
        return None


class Tracer:
    def __init__(self, settings: Settings) -> None:
        self._client = _init_langfuse(settings) if settings.langfuse_enabled else None

    @property
    def active(self) -> bool:
        return self._client is not None

    @contextmanager
    def trace(
        self, name: str, *, input: Any = None, metadata: dict | None = None
    ) -> Iterator[Span]:
        cm = None
        lf = None
        if self._client is not None:
            cm = _safe(self._client, "start_as_current_span", name=name, input=input)
            if cm is not None:
                with suppress(Exception):
                    lf = cm.__enter__()
                    _safe(lf, "update_trace", metadata=metadata or {})
        try:
            yield Span(self._client, lf)
        finally:
            if cm is not None:
                with suppress(Exception):
                    cm.__exit__(None, None, None)
            _safe(self._client, "flush")


class Span:
    def __init__(self, client: Any | None, lf_span: Any | None) -> None:
        self._client = client
        self._lf = lf_span

    def update(self, **kwargs: Any) -> None:
        if self._lf is not None:
            _safe(self._lf, "update", **kwargs)

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        if self._client is not None:
            _safe(self._client, "score_current_trace", name=name, value=value, comment=comment)
