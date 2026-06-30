"""Typed, environment-driven configuration."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    default_provider: str = "mock"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    judge_model: str | None = None

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    retrieval_k: int = 3

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def judge_model_name(self) -> str:
        if self.judge_model:
            return self.judge_model
        if self.default_provider == "openai" and self.openai_api_key:
            return "gpt-4o-mini"
        if self.default_provider == "anthropic" and self.anthropic_api_key:
            return "claude-3-5-haiku-latest"
        return "mock-judge"


@lru_cache
def get_settings() -> Settings:
    return Settings()
