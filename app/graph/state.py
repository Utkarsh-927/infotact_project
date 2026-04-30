"""
app/graph/state.py
──────────────────
Shared LangGraph state definition.

TypedDict is the idiomatic way to declare state in LangGraph.
Every node reads from and writes back to this structure.
"""

from __future__ import annotations

from typing import Any, TypedDict


class DocumentState(TypedDict, total=False):
    """
    Shared mutable state flowing through the agent graph.

    Fields
    ──────
    topic           : User-supplied product/feature name.
    context         : Optional supplementary requirements.
    current_draft   : Latest PRD document dict (from WriterAgent).
    feedback        : Latest critic evaluation dict (from CriticAgent).
    feedback_history: All critic evaluations in chronological order.
    iteration       : Current loop count (1-indexed).
    status          : "draft" | "approved" | "max_iterations_reached".
    error           : Non-empty string if an unhandled exception occurred.
    """

    topic: str
    context: str
    current_draft: dict[str, Any]
    feedback: dict[str, Any]
    feedback_history: list[dict[str, Any]]
    iteration: int
    status: str
    error: str
