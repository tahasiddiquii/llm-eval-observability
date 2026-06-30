"""Provider registry — pick a backend from settings, fall back to mock."""

from __future__ import annotations

from llm_eval.config import Settings
from llm_eval.providers.base import LLMProvider
from llm_eval.providers.mock import MockProvider

_CACHE: dict[str, LLMProvider] = {}


def build_provider(name: str, settings: Settings) -> LLMProvider:
    name = (name or "mock").lower()
    if name == "openai" and settings.openai_api_key:
        from llm_eval.providers.openai_provider import OpenAIProvider

        return OpenAIProvider(settings.openai_api_key)  # type: ignore[return-value]
    if name == "anthropic" and settings.anthropic_api_key:
        from llm_eval.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(settings.anthropic_api_key)  # type: ignore[return-value]
    return MockProvider()  # type: ignore[return-value]


def get_provider(name: str, settings: Settings) -> LLMProvider:
    key = (name or "mock").lower()
    if key not in _CACHE:
        _CACHE[key] = build_provider(key, settings)
    return _CACHE[key]


def reset_cache() -> None:
    _CACHE.clear()
