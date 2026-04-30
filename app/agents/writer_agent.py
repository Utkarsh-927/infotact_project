"""
app/agents/writer_agent.py
──────────────────────────
Writer agent: generates a structured PRD JSON document.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.prompts import (
    WRITER_FEEDBACK_SECTION,
    WRITER_HUMAN_PROMPT,
    WRITER_SYSTEM_PROMPT,
)
from app.utils.llm_client import get_llm
from app.utils.parser import extract_json

logger = logging.getLogger(__name__)


class WriterAgent:
    """
    Generates or refines a PRD document based on a topic and optional
    critic feedback from a previous iteration.
    """

    def __init__(self, temperature: float = 0.4) -> None:
        self._llm = get_llm(temperature=temperature)

    # ── public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        topic: str,
        context: str = "",
        feedback: list[dict[str, Any]] | None = None,
        iteration: int = 1,
    ) -> dict[str, Any]:
        """
        Invoke the writer LLM and return the parsed PRD as a dict.

        Args:
            topic:     Short product/feature name.
            context:   Optional additional context or requirements.
            feedback:  List of failed-rule dicts from the Critic agent.
            iteration: Current workflow iteration number (used in the prompt).

        Returns:
            Parsed PRD dictionary.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
        """
        logger.info("WriterAgent.generate | iteration=%d topic='%s'", iteration, topic)

        feedback_section = self._build_feedback_section(feedback, iteration)
        human_text = WRITER_HUMAN_PROMPT.format(
            topic=topic,
            context=context or "None provided.",
            feedback_section=feedback_section,
        )

        messages = [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=human_text),
        ]

        response = self._llm.invoke(messages)
        raw = response.content if hasattr(response, "content") else str(response)

        logger.debug("WriterAgent raw response (first 300 chars): %s", raw[:300])

        document = extract_json(raw)
        # Ensure the status field is always "draft" for a freshly written doc
        document.setdefault("status", "draft")
        return document

    # ── private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _build_feedback_section(
        feedback: list[dict[str, Any]] | None,
        iteration: int,
    ) -> str:
        if not feedback:
            return ""
        points = "\n".join(
            f"  [{item.get('rule', '?')}] {item.get('issue', '')} "
            f"→ Suggestion: {item.get('suggestion', '')}"
            for item in feedback
        )
        return WRITER_FEEDBACK_SECTION.format(iteration=iteration, feedback_points=points)
