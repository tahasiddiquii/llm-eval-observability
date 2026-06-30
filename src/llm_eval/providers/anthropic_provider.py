"""Anthropic provider (lazy import; only needed when DEFAULT_PROVIDER=anthropic)."""

from __future__ import annotations

from llm_eval.providers.base import LLMMessage, LLMResult


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "anthropic not installed. Run: pip install 'llm-eval-observability[anthropic]'"
            ) from exc
        self._client = Anthropic(api_key=api_key)

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResult:
        system = "\n".join(m.content for m in messages if m.role == "system")
        convo = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        resp = self._client.messages.create(
            model=model,
            system=system or None,
            messages=convo,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = "".join(getattr(block, "text", "") for block in resp.content)
        usage = resp.usage
        return LLMResult(
            text=text,
            prompt_tokens=getattr(usage, "input_tokens", 0),
            completion_tokens=getattr(usage, "output_tokens", 0),
            model=model,
        )
