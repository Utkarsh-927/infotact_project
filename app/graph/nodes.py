"""
app/graph/nodes.py
──────────────────
LangGraph node functions.

Each function receives the current DocumentState, performs one agent step,
and returns a *partial* state update dict (LangGraph merges it automatically).
"""

from __future__ import annotations

import logging
from typing import Any

from app.agents.critic_agent import CriticAgent
from app.agents.writer_agent import WriterAgent
from app.config import get_settings
from app.graph.state import DocumentState

logger = logging.getLogger(__name__)

# Lazy-init singletons (created once, reused across invocations)
_writer: WriterAgent | None = None
_critic: CriticAgent | None = None


def _get_writer() -> WriterAgent:
    global _writer
    if _writer is None:
        _writer = WriterAgent()
    return _writer


def _get_critic() -> CriticAgent:
    global _critic
    if _critic is None:
        _critic = CriticAgent()
    return _critic


# ─────────────────────────────────────────────────────────────────────────────
# NODE: writer_node
# ─────────────────────────────────────────────────────────────────────────────

def writer_node(state: DocumentState) -> dict[str, Any]:
    """
    Invoke the WriterAgent to (re)generate the PRD draft.

    Reads : topic, context, feedback, feedback_history, iteration
    Writes: current_draft, iteration, status
    """
    iteration = state.get("iteration", 0) + 1
    previous_feedback = state.get("feedback", {})
    failed_rules: list[dict[str, Any]] = previous_feedback.get("failed_rules", [])

    logger.info("writer_node | iteration=%d", iteration)

    try:
        draft = _get_writer().generate(
            topic=state["topic"],
            context=state.get("context", ""),
            feedback=failed_rules if failed_rules else None,
            iteration=iteration,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("writer_node error: %s", exc)
        return {"error": str(exc), "status": "error", "iteration": iteration}

    return {
        "current_draft": draft,
        "iteration": iteration,
        "status": "draft",
        "error": "",
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE: critic_node
# ─────────────────────────────────────────────────────────────────────────────

def critic_node(state: DocumentState) -> dict[str, Any]:
    """
    Invoke the CriticAgent to evaluate the current draft.

    Reads : current_draft, feedback_history
    Writes: feedback, feedback_history, status
    """
    logger.info("critic_node | iteration=%d", state.get("iteration", "?"))

    try:
        evaluation = _get_critic().review(state["current_draft"])
    except Exception as exc:  # noqa: BLE001
        logger.exception("critic_node error: %s", exc)
        return {"error": str(exc), "status": "error"}

    history: list[dict[str, Any]] = list(state.get("feedback_history", []))
    history.append(
        {
            "iteration": state.get("iteration"),
            "status": evaluation.get("status"),
            "score": evaluation.get("score"),
            "summary": evaluation.get("summary"),
            "failed_rules": evaluation.get("failed_rules", []),
        }
    )

    status = "approved" if evaluation.get("status") == "approve" else "draft"

    return {
        "feedback": evaluation,
        "feedback_history": history,
        "status": status,
        "error": "",
    }


# ─────────────────────────────────────────────────────────────────────────────
# CONDITIONAL EDGE: should_continue
# ─────────────────────────────────────────────────────────────────────────────

def should_continue(state: DocumentState) -> str:
    """
    Routing function for the conditional edge after the critic node.

    Returns:
        "approve"        → document approved; end the graph.
        "reject"         → document rejected; loop back to writer.
        "max_iterations" → iteration cap hit; end the graph.
        "error"          → an unhandled error occurred; end the graph.
    """
    settings = get_settings()

    if state.get("error"):
        return "error"

    if state.get("status") == "approved":
        return "approve"

    if state.get("iteration", 0) >= settings.max_iterations:
        logger.warning(
            "Max iterations (%d) reached without approval.", settings.max_iterations
        )
        return "max_iterations"

    return "reject"
