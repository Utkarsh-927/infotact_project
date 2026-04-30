"""
app/utils/parser.py
───────────────────
JSON extraction & validation helpers used by agents.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Matches ```json ... ``` or ``` ... ``` markdown fences
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json(text: str) -> dict[str, Any]:
    """
    Robustly extract a JSON object from an LLM response.

    Strategy:
      1. Try raw parse first (response may already be clean JSON).
      2. Try extracting from a markdown code fence.
      3. Try finding the first '{' … last '}' substring.

    Args:
        text: Raw LLM response string.

    Returns:
        Parsed dictionary.

    Raises:
        ValueError: If no valid JSON object can be extracted.
    """
    text = text.strip()

    # 1. Raw parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Markdown fence
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Brace extraction
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    logger.error("Failed to extract JSON from LLM response:\n%s", text[:500])
    raise ValueError("Could not extract valid JSON from LLM response.")


def safe_extract_json(text: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Like ``extract_json`` but returns *fallback* instead of raising.
    """
    try:
        return extract_json(text)
    except ValueError:
        return fallback or {}
