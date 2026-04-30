"""
tests/test_graph.py
────────────────────
Unit tests for LangGraph nodes and routing logic.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from app.graph.state import DocumentState

# ── Shared test data ──────────────────────────────────────────────────────────

GOOD_DRAFT = {
    "title": "Sample Product v1",
    "version": "1.0",
    "status": "draft",
    "overview": "This is a sample product overview for testing purposes only.",
    "problem_statement": "Users struggle with X because of Y.",
    "goals": ["Goal 1 with metric", "Goal 2 with metric", "Goal 3 with metric"],
    "non_goals": ["Not doing A", "Not doing B"],
    "features": [
        {"id": "F-01", "name": "Feature A", "description": "Does A well", "priority": "High"},
        {"id": "F-02", "name": "Feature B", "description": "Does B well", "priority": "Medium"},
        {"id": "F-03", "name": "Feature C", "description": "Does C well", "priority": "Low"},
    ],
    "user_stories": [
        {"id": "US-01", "persona": "Admin", "story": "As a admin, I want X so that Y.", "acceptance_criteria": ["AC1"]},
        {"id": "US-02", "persona": "User", "story": "As a user, I want A so that B.", "acceptance_criteria": ["AC1"]},
        {"id": "US-03", "persona": "Guest", "story": "As a guest, I want Z so that W.", "acceptance_criteria": ["AC1"]},
    ],
    "success_metrics": [
        {"metric": "Retention", "target": "80%", "measurement_method": "Analytics"},
        {"metric": "NPS", "target": "> 50", "measurement_method": "Survey"},
    ],
    "risks": [
        {"risk": "Scope creep", "mitigation": "Strict backlog"},
        {"risk": "API changes", "mitigation": "Versioned endpoints"},
    ],
    "timeline": "Q1 MVP, Q2 full release",
}

APPROVE_FEEDBACK = {
    "status": "approve",
    "score": 90,
    "summary": "Approved.",
    "passed_rules": ["R1"],
    "failed_rules": [],
    "overall_feedback": "Looks great!",
}

REJECT_FEEDBACK = {
    "status": "reject",
    "score": 40,
    "summary": "Rejected.",
    "passed_rules": [],
    "failed_rules": [{"rule": "R4", "issue": "Goals vague", "suggestion": "Add metrics"}],
    "overall_feedback": "Revise goals.",
}


def _make_state(**kwargs) -> DocumentState:
    defaults: DocumentState = {
        "topic": "Test Topic",
        "context": "",
        "current_draft": {},
        "feedback": {},
        "feedback_history": [],
        "iteration": 0,
        "status": "draft",
        "error": "",
    }
    defaults.update(kwargs)
    return defaults


def _mock_llm_call(content: dict) -> MagicMock:
    mock = MagicMock()
    mock.content = json.dumps(content)
    return mock


# ── writer_node tests ─────────────────────────────────────────────────────────

class TestWriterNode:

    @patch("app.graph.nodes._get_writer")
    def test_increments_iteration(self, mock_get_writer):
        mock_writer = MagicMock()
        mock_writer.generate.return_value = GOOD_DRAFT
        mock_get_writer.return_value = mock_writer

        from app.graph.nodes import writer_node
        state = _make_state(iteration=2)
        result = writer_node(state)

        assert result["iteration"] == 3

    @patch("app.graph.nodes._get_writer")
    def test_returns_draft_and_status(self, mock_get_writer):
        mock_writer = MagicMock()
        mock_writer.generate.return_value = GOOD_DRAFT
        mock_get_writer.return_value = mock_writer

        from app.graph.nodes import writer_node
        state = _make_state()
        result = writer_node(state)

        assert result["current_draft"] == GOOD_DRAFT
        assert result["status"] == "draft"
        assert result["error"] == ""

    @patch("app.graph.nodes._get_writer")
    def test_handles_writer_exception(self, mock_get_writer):
        mock_writer = MagicMock()
        mock_writer.generate.side_effect = RuntimeError("LLM unreachable")
        mock_get_writer.return_value = mock_writer

        from app.graph.nodes import writer_node
        state = _make_state()
        result = writer_node(state)

        assert result["status"] == "error"
        assert "LLM unreachable" in result["error"]


# ── critic_node tests ─────────────────────────────────────────────────────────

class TestCriticNode:

    @patch("app.graph.nodes._get_critic")
    def test_approve_sets_status(self, mock_get_critic):
        mock_critic = MagicMock()
        mock_critic.review.return_value = APPROVE_FEEDBACK
        mock_get_critic.return_value = mock_critic

        from app.graph.nodes import critic_node
        state = _make_state(current_draft=GOOD_DRAFT, iteration=1)
        result = critic_node(state)

        assert result["status"] == "approved"
        assert result["feedback"] == APPROVE_FEEDBACK

    @patch("app.graph.nodes._get_critic")
    def test_reject_sets_status(self, mock_get_critic):
        mock_critic = MagicMock()
        mock_critic.review.return_value = REJECT_FEEDBACK
        mock_get_critic.return_value = mock_critic

        from app.graph.nodes import critic_node
        state = _make_state(current_draft=GOOD_DRAFT, iteration=1)
        result = critic_node(state)

        assert result["status"] == "draft"

    @patch("app.graph.nodes._get_critic")
    def test_appends_to_feedback_history(self, mock_get_critic):
        mock_critic = MagicMock()
        mock_critic.review.return_value = REJECT_FEEDBACK
        mock_get_critic.return_value = mock_critic

        existing_history = [{"iteration": 1, "status": "reject", "score": 30, "summary": "Old", "failed_rules": []}]
        from app.graph.nodes import critic_node
        state = _make_state(current_draft=GOOD_DRAFT, iteration=2, feedback_history=existing_history)
        result = critic_node(state)

        assert len(result["feedback_history"]) == 2


# ── should_continue routing tests ─────────────────────────────────────────────

class TestShouldContinue:

    def test_routes_to_approve(self):
        from app.graph.nodes import should_continue
        state = _make_state(status="approved")
        assert should_continue(state) == "approve"

    def test_routes_to_reject(self):
        from app.graph.nodes import should_continue
        state = _make_state(status="draft", iteration=1)
        assert should_continue(state) == "reject"

    def test_routes_to_max_iterations(self):
        from app.graph.nodes import should_continue
        from app.config import get_settings
        max_iter = get_settings().max_iterations
        state = _make_state(status="draft", iteration=max_iter)
        assert should_continue(state) == "max_iterations"

    def test_routes_to_error(self):
        from app.graph.nodes import should_continue
        state = _make_state(error="something broke")
        assert should_continue(state) == "error"


# ── Workflow compilation test ─────────────────────────────────────────────────

class TestWorkflow:

    def test_workflow_compiles(self):
        """Smoke test: the graph should compile without errors."""
        from app.graph.workflow import compile_workflow
        compiled = compile_workflow()
        assert compiled is not None
