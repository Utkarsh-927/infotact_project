"""
app/agents/critic_agent.py
──────────────────────────
Critic agent: evaluates a PRD document against quality rules.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.prompts import CRITIC_HUMAN_PROMPT, CRITIC_SYSTEM_PROMPT
from app.utils.llm_client import get_llm
from app.utils.parser import extract_json

logger = logging.getLogger(__name__)

CriticStatus = Literal["approve", "reject"]


class CriticAgent:
    """
    Evaluates a PRD draft and returns structured JSON feedback including
    a pass/fail status, score, and per-rule assessments.
    """

    def __init__(self, temperature: float = 0.1) -> None:
        # Low temperature → deterministic, rule-based evaluation
        self._llm = get_llm(temperature=temperature)

    # ── public API ────────────────────────────────────────────────────────────

    def review(self, document: dict[str, Any]) -> dict[str, Any]:
        """
        Review a PRD document and return structured critic output.

        Args:
            document: Parsed PRD dictionary produced by the WriterAgent.

        Returns:
            Dictionary with keys: status, score, summary, passed_rules,
            failed_rules, overall_feedback.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
        """
        logger.info("CriticAgent.review | doc_title='%s'", document.get("title", "?"))

        draft_text = json.dumps(document, indent=2)
        human_text = CRITIC_HUMAN_PROMPT.format(draft=draft_text)

        messages = [
            SystemMessage(content=CRITIC_SYSTEM_PROMPT),
            HumanMessage(content=human_text),
        ]

        response = self._llm.invoke(messages)
        raw = response.content if hasattr(response, "content") else str(response)

        logger.debug("CriticAgent raw response (first 300 chars): %s", raw[:300])

        feedback = extract_json(raw)
        self._normalise_feedback(feedback)

        logger.info(
            "CriticAgent result | status=%s score=%s failed=%d",
            feedback.get("status"),
            feedback.get("score"),
            len(feedback.get("failed_rules", [])),
        )
        return feedback

    # ── private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _normalise_feedback(feedback: dict[str, Any]) -> None:
        """Ensure the feedback dict has all expected keys with sensible defaults."""
        feedback.setdefault("status", "reject")
        feedback.setdefault("score", 0)
        feedback.setdefault("summary", "No summary provided.")
        feedback.setdefault("passed_rules", [])
        feedback.setdefault("failed_rules", [])
        feedback.setdefault("overall_feedback", "")

        # Enforce status consistency
        if feedback["failed_rules"] and feedback["status"] == "approve":
            logger.warning(
                "Critic returned 'approve' with %d failed rules — overriding to 'reject'.",
                len(feedback["failed_rules"]),
            )
            feedback["status"] = "reject"
