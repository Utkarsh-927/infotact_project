"""
app/graph/workflow.py
─────────────────────
Builds and compiles the LangGraph state-machine workflow.

Graph topology
──────────────

    ┌──────────┐
    │  START   │
    └────┬─────┘
         │
         ▼
    ┌──────────┐
    │  writer  │◄──────────────┐
    └────┬─────┘               │ reject
         │                     │
         ▼                     │
    ┌──────────┐     approve   │
    │  critic  ├───────────────┴──► END
    └────┬─────┘
         │ max_iterations / error
         ▼
        END
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import critic_node, should_continue, writer_node
from app.graph.state import DocumentState

logger = logging.getLogger(__name__)


def build_workflow() -> StateGraph:
    """Construct the LangGraph workflow (not yet compiled)."""
    graph = StateGraph(DocumentState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    # ── Edges ─────────────────────────────────────────────────────────────────
    graph.add_edge(START, "writer")
    graph.add_edge("writer", "critic")

    graph.add_conditional_edges(
        "critic",
        should_continue,
        {
            "approve": END,
            "reject": "writer",          # loop back
            "max_iterations": END,
            "error": END,
        },
    )

    return graph


def compile_workflow():
    """Build and compile the workflow, returning a runnable graph."""
    wf = build_workflow()
    compiled = wf.compile()
    logger.info("LangGraph workflow compiled successfully.")
    return compiled


# Module-level compiled graph (lazy singleton)
_compiled_graph = None


def get_compiled_graph():
    """Return a cached compiled graph instance."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_workflow()
    return _compiled_graph
