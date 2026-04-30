"""
app/utils/llm_client.py
───────────────────────
Reusable, provider-agnostic LLM client.
Returns a LangChain BaseChatModel so every agent uses the same interface.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

from app.config import get_settings

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def get_llm(temperature: float = 0.3) -> "BaseChatModel":
    """
    Build and cache a chat model for the configured provider.

    Args:
        temperature: Sampling temperature (0 = deterministic, 1 = creative).

    Returns:
        A LangChain-compatible chat model instance.

    Raises:
        ValueError: If the provider is unsupported or no API key is set.
    """
    settings = get_settings()
    provider = settings.llm_provider

    if not settings.active_api_key:
        raise ValueError(
            f"No API key found for provider '{provider}'. "
            "Set ANTHROPIC_API_KEY or OPENAI_API_KEY in your .env file."
        )

    logger.info("Initialising LLM: provider=%s model=%s", provider, settings.active_model)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.anthropic_api_key,
            temperature=temperature,
            max_tokens=4096,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
            max_tokens=4096,
        )

    raise ValueError(f"Unsupported LLM provider: '{provider}'")
