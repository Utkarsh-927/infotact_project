"""
app/services/doc_service.py
────────────────────────────
Business-logic layer that bridges FastAPI endpoints and the LangGraph workflow.

Responsibilities:
  • Build the initial DocumentState.
  • Invoke the compiled graph.
  • Map the final state to a GenerateDocResponse.
  • Handle errors uniformly.
"""

from __future__ import annotations

import logging
from typing import Any

from app.graph.workflow import get_compiled_graph
from app.schemas.request_schema import GenerateDocRequest
from app.schemas.response_schema import GenerateDocResponse

logger = logging.getLogger(__name__)


class DocumentService:
    """Orchestrates the full document generation pipeline."""

    async def generate_document(self, request: GenerateDocRequest) -> GenerateDocResponse:
        """
        Run the writer→critic LangGraph loop for the given request.

        Args:
            request: Validated GenerateDocRequest from the API layer.

        Returns:
            GenerateDocResponse with the final document and feedback history.
        """
        logger.info("DocumentService.generate_document | topic='%s'", request.topic)

        initial_state: dict[str, Any] = {
            "topic": request.topic,
            "context": request.context,
            "current_draft": {},
            "feedback": {},
            "feedback_history": [],
            "iteration": 0,
            "status": "draft",
            "error": "",
        }

        try:
            graph = get_compiled_graph()
            final_state: dict[str, Any] = await graph.ainvoke(initial_state)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Graph invocation failed: %s", exc)
            return GenerateDocResponse(
                workflow_status="error",
                iterations_used=initial_state["iteration"],
                document={},
                final_feedback={},
                feedback_history=[],
                error=str(exc),
            )

        return self._map_to_response(final_state)

    # ── private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _map_to_response(state: dict[str, Any]) -> GenerateDocResponse:
        """Convert the final graph state to a GenerateDocResponse."""
        raw_status = state.get("status", "")
        error = state.get("error", "")

        if error:
            workflow_status = "error"
        elif raw_status == "approved":
            workflow_status = "approved"
        else:
            workflow_status = "max_iterations_reached"

        return GenerateDocResponse(
            workflow_status=workflow_status,
            iterations_used=state.get("iteration", 0),
            document=state.get("current_draft", {}),
            final_feedback=state.get("feedback", {}),
            feedback_history=state.get("feedback_history", []),
            error=error,
        )
