"""
tests/test_agents.py
────────────────────
Unit tests for WriterAgent and CriticAgent.

These tests mock the LLM so no real API calls are made.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_PRD = {
    "title": "AI Expense Tracker – Mobile App",
    "version": "1.0",
    "status": "draft",
    "overview": "A mobile app for freelancers to track expenses and integrate with Stripe for invoicing.",
    "problem_statement": "Freelancers lack a simple tool to track expenses and generate invoices automatically.",
    "goals": [
        "Reduce expense-tracking time by 60%",
        "Achieve 1000 active users in first 3 months",
        "Integrate Stripe for seamless payments",
    ],
    "non_goals": [
        "We will not build a desktop version in v1",
        "We will not support multi-currency in v1",
    ],
    "features": [
        {"id": "F-01", "name": "Expense Logging", "description": "Log expenses with receipt photo", "priority": "High"},
        {"id": "F-02", "name": "Stripe Integration", "description": "Connect to Stripe for invoicing", "priority": "High"},
        {"id": "F-03", "name": "Reports Dashboard", "description": "Monthly expense summary", "priority": "Medium"},
    ],
    "user_stories": [
        {
            "id": "US-01",
            "persona": "Freelancer",
            "story": "As a freelancer, I want to log expenses quickly so that I can save time on bookkeeping.",
            "acceptance_criteria": ["Can add expense in < 10 seconds", "Photo receipt supported"],
        },
        {
            "id": "US-02",
            "persona": "Freelancer",
            "story": "As a freelancer, I want Stripe integration so that I can invoice clients directly.",
            "acceptance_criteria": ["Stripe OAuth flow", "Invoice sent via email"],
        },
        {
            "id": "US-03",
            "persona": "Freelancer",
            "story": "As a freelancer, I want monthly reports so that I can file taxes easily.",
            "acceptance_criteria": ["PDF export", "Categorised by type"],
        },
    ],
    "success_metrics": [
        {"metric": "DAU", "target": "500", "measurement_method": "Mixpanel analytics"},
        {"metric": "Expense log time", "target": "< 10 seconds", "measurement_method": "In-app timer"},
    ],
    "risks": [
        {"risk": "Stripe API deprecation", "mitigation": "Abstract payment layer for provider swap"},
        {"risk": "Low adoption", "mitigation": "Onboarding flow A/B testing"},
    ],
    "timeline": "MVP in 3 months, v1.1 in 6 months",
}

SAMPLE_CRITIC_APPROVE = {
    "status": "approve",
    "score": 92,
    "summary": "Document meets all quality standards.",
    "passed_rules": ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13", "R14"],
    "failed_rules": [],
    "overall_feedback": "Excellent document. Ready for engineering review.",
}

SAMPLE_CRITIC_REJECT = {
    "status": "reject",
    "score": 55,
    "summary": "Several quality rules failed.",
    "passed_rules": ["R1", "R2"],
    "failed_rules": [
        {"rule": "R4", "issue": "Goals are too vague", "suggestion": "Add measurable KPIs"},
        {"rule": "R10", "issue": "Success metrics missing measurement method", "suggestion": "Specify the analytics tool"},
    ],
    "overall_feedback": "Please revise goals and success metrics.",
}


def _mock_llm_response(content: dict) -> MagicMock:
    """Build a mock LLM response object."""
    mock_response = MagicMock()
    mock_response.content = json.dumps(content)
    return mock_response


# ── WriterAgent tests ─────────────────────────────────────────────────────────

class TestWriterAgent:

    @patch("app.utils.llm_client.get_llm")
    def test_generate_returns_dict(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(SAMPLE_PRD)
        mock_get_llm.return_value = mock_llm

        from app.agents.writer_agent import WriterAgent
        agent = WriterAgent()
        agent._llm = mock_llm

        result = agent.generate(topic="AI Expense Tracker")

        assert isinstance(result, dict)
        assert result["title"] == SAMPLE_PRD["title"]
        mock_llm.invoke.assert_called_once()

    @patch("app.utils.llm_client.get_llm")
    def test_generate_with_feedback_includes_feedback_section(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(SAMPLE_PRD)
        mock_get_llm.return_value = mock_llm

        from app.agents.writer_agent import WriterAgent
        agent = WriterAgent()
        agent._llm = mock_llm

        feedback = [{"rule": "R4", "issue": "Goals too vague", "suggestion": "Be specific"}]
        agent.generate(topic="Test", feedback=feedback, iteration=2)

        call_args = mock_llm.invoke.call_args[0][0]
        human_message = call_args[1].content
        assert "CRITIC FEEDBACK" in human_message
        assert "R4" in human_message

    @patch("app.utils.llm_client.get_llm")
    def test_generate_sets_draft_status(self, mock_get_llm):
        mock_llm = MagicMock()
        prd_no_status = {**SAMPLE_PRD}
        prd_no_status.pop("status", None)
        mock_llm.invoke.return_value = _mock_llm_response(prd_no_status)
        mock_get_llm.return_value = mock_llm

        from app.agents.writer_agent import WriterAgent
        agent = WriterAgent()
        agent._llm = mock_llm

        result = agent.generate(topic="Test")
        assert result.get("status") == "draft"

    @patch("app.utils.llm_client.get_llm")
    def test_generate_raises_on_invalid_json(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "This is not JSON at all !!!"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        from app.agents.writer_agent import WriterAgent
        agent = WriterAgent()
        agent._llm = mock_llm

        with pytest.raises(ValueError, match="Could not extract valid JSON"):
            agent.generate(topic="Test")


# ── CriticAgent tests ─────────────────────────────────────────────────────────

class TestCriticAgent:

    @patch("app.utils.llm_client.get_llm")
    def test_review_returns_approve(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(SAMPLE_CRITIC_APPROVE)
        mock_get_llm.return_value = mock_llm

        from app.agents.critic_agent import CriticAgent
        agent = CriticAgent()
        agent._llm = mock_llm

        result = agent.review(SAMPLE_PRD)

        assert result["status"] == "approve"
        assert result["score"] == 92
        assert result["failed_rules"] == []

    @patch("app.utils.llm_client.get_llm")
    def test_review_returns_reject(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(SAMPLE_CRITIC_REJECT)
        mock_get_llm.return_value = mock_llm

        from app.agents.critic_agent import CriticAgent
        agent = CriticAgent()
        agent._llm = mock_llm

        result = agent.review(SAMPLE_PRD)

        assert result["status"] == "reject"
        assert len(result["failed_rules"]) == 2

    @patch("app.utils.llm_client.get_llm")
    def test_review_normalises_inconsistent_approve(self, mock_get_llm):
        """Critic that says 'approve' but has failed_rules must be overridden to 'reject'."""
        mock_llm = MagicMock()
        bad_response = {**SAMPLE_CRITIC_APPROVE, "failed_rules": [{"rule": "R1", "issue": "x", "suggestion": "y"}]}
        bad_response["status"] = "approve"  # inconsistent
        mock_llm.invoke.return_value = _mock_llm_response(bad_response)
        mock_get_llm.return_value = mock_llm

        from app.agents.critic_agent import CriticAgent
        agent = CriticAgent()
        agent._llm = mock_llm

        result = agent.review(SAMPLE_PRD)
        assert result["status"] == "reject"

    @patch("app.utils.llm_client.get_llm")
    def test_review_sets_default_keys(self, mock_get_llm):
        """Incomplete critic response must still have all required keys."""
        mock_llm = MagicMock()
        minimal = {"status": "approve"}
        mock_llm.invoke.return_value = _mock_llm_response(minimal)
        mock_get_llm.return_value = mock_llm

        from app.agents.critic_agent import CriticAgent
        agent = CriticAgent()
        agent._llm = mock_llm

        result = agent.review(SAMPLE_PRD)
        assert "score" in result
        assert "summary" in result
        assert "passed_rules" in result
        assert "failed_rules" in result
        assert "overall_feedback" in result
