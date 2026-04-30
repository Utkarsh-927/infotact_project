

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM provider ────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic"] = Field(
        default="anthropic",
        description="Which LLM provider to use.",
    )

    # OpenAI
    openai_api_key: str = Field(default="", repr=False)
    openai_model: str = Field(default="gpt-4o")

    # Anthropic
    anthropic_api_key: str = Field(default="", repr=False)
    anthropic_model: str = Field(default="claude-sonnet-4-20250514")

    # ── Workflow ─────────────────────────────────────────────────────────────
    max_iterations: int = Field(default=5, ge=1, le=20)

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")

    # ── Derived helpers ──────────────────────────────────────────────────────
    @property
    def active_model(self) -> str:
        return (
            self.anthropic_model
            if self.llm_provider == "anthropic"
            else self.openai_model
        )

    @property
    def active_api_key(self) -> str:
        return (
            self.anthropic_api_key
            if self.llm_provider == "anthropic"
            else self.openai_api_key
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of Settings."""
    return Settings()
