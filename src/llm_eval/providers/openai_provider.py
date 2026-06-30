"""OpenAI provider (lazy import; only needed when DEFAULT_PROVIDER=openai)."""

from __future__ import annotations

from llm_eval.providers.base import LLMMessage, LLMResult


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "openai not installed. Run: pip install 'llm-eval-observability[openai]'"
            ) from exc
        self._client = OpenAI(api_key=api_key)

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResult:
        resp = self._client.chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0),
            completion_tokens=getattr(usage, "completion_tokens", 0),
            model=model,
        )
