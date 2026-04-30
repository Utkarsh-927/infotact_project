"""
tests/test_api.py
──────────────────
Integration tests for the FastAPI endpoints.
The document service is mocked so no real LLM calls are made.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas.response_schema import GenerateDocResponse

# ── Test client ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ── Shared mock response ──────────────────────────────────────────────────────

MOCK_RESPONSE = GenerateDocResponse(
    workflow_status="approved",
    iterations_used=2,
    document={
        "title": "Test PRD",
        "version": "1.0",
        "status": "approved",
        "overview": "A test document overview.",
        "problem_statement": "Test problem.",
        "goals": ["Goal 1", "Goal 2", "Goal 3"],
        "non_goals": ["Non-goal 1", "Non-goal 2"],
        "features": [
            {"id": "F-01", "name": "Feature A", "description": "Desc A", "priority": "High"},
            {"id": "F-02", "name": "Feature B", "description": "Desc B", "priority": "Medium"},
            {"id": "F-03", "name": "Feature C", "description": "Desc C", "priority": "Low"},
        ],
        "user_stories": [
            {"id": "US-01", "persona": "User", "story": "As a user, I want X so that Y.", "acceptance_criteria": ["AC1"]},
            {"id": "US-02", "persona": "Admin", "story": "As an admin, I want A so that B.", "acceptance_criteria": ["AC1"]},
            {"id": "US-03", "persona": "Guest", "story": "As a guest, I want Z so that W.", "acceptance_criteria": ["AC1"]},
        ],
        "success_metrics": [
            {"metric": "DAU", "target": "1000", "measurement_method": "Analytics"},
            {"metric": "NPS", "target": "> 50", "measurement_method": "Survey"},
        ],
        "risks": [
            {"risk": "Risk 1", "mitigation": "Mitigation 1"},
            {"risk": "Risk 2", "mitigation": "Mitigation 2"},
        ],
        "timeline": "Q1 2025",
    },
    final_feedback={
        "status": "approve",
        "score": 95,
        "summary": "Excellent document.",
        "passed_rules": ["R1", "R2"],
        "failed_rules": [],
        "overall_feedback": "Approved.",
    },
    feedback_history=[
        {"iteration": 1, "status": "reject", "score": 60, "summary": "Needs work.", "failed_rules": []},
        {"iteration": 2, "status": "approve", "score": 95, "summary": "Approved.", "failed_rules": []},
    ],
    error="",
)


# ── Health endpoint tests ─────────────────────────────────────────────────────

class TestHealthEndpoints:

    def test_root_returns_ok(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "provider" in data
        assert "model" in data
        assert "max_iterations" in data


# ── POST /generate-doc tests ──────────────────────────────────────────────────

class TestGenerateDoc:

    @patch("app.main.get_doc_service")
    def test_successful_generation(self, mock_get_service, client):
        mock_service = MagicMock()
        mock_service.generate_document = AsyncMock(return_value=MOCK_RESPONSE)
        mock_get_service.return_value = mock_service

        response = client.post(
            "/generate-doc",
            json={"topic": "AI Expense Tracker", "context": "For freelancers."},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["workflow_status"] == "approved"
        assert data["iterations_used"] == 2
        assert "document" in data
        assert "feedback_history" in data

    def test_missing_topic_returns_422(self, client):
        response = client.post("/generate-doc", json={"context": "No topic here."})
        assert response.status_code == 422

    def test_topic_too_short_returns_422(self, client):
        response = client.post("/generate-doc", json={"topic": "ab"})
        assert response.status_code == 422

    @patch("app.main.get_doc_service")
    def test_response_has_all_required_fields(self, mock_get_service, client):
        mock_service = MagicMock()
        mock_service.generate_document = AsyncMock(return_value=MOCK_RESPONSE)
        mock_get_service.return_value = mock_service

        response = client.post("/generate-doc", json={"topic": "Test Product"})
        assert response.status_code == 200

        data = response.json()
        required_keys = {
            "workflow_status", "iterations_used", "document",
            "final_feedback", "feedback_history", "error",
        }
        assert required_keys.issubset(data.keys())

    @patch("app.main.get_doc_service")
    def test_max_iterations_workflow_status(self, mock_get_service, client):
        mock_service = MagicMock()
        max_iter_response = MOCK_RESPONSE.model_copy(
            update={"workflow_status": "max_iterations_reached"}
        )
        mock_service.generate_document = AsyncMock(return_value=max_iter_response)
        mock_get_service.return_value = mock_service

        response = client.post("/generate-doc", json={"topic": "Hard to approve doc"})
        assert response.status_code == 200
        assert response.json()["workflow_status"] == "max_iterations_reached"

    def test_context_is_optional(self, client):
        """Posting without 'context' should not raise a validation error."""
        with patch("app.main.get_doc_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.generate_document = AsyncMock(return_value=MOCK_RESPONSE)
            mock_get_service.return_value = mock_service

            response = client.post("/generate-doc", json={"topic": "Minimal request"})
            assert response.status_code == 200


# ── Parser utility tests ──────────────────────────────────────────────────────

class TestParser:

    def test_extract_clean_json(self):
        from app.utils.parser import extract_json
        text = '{"key": "value", "num": 42}'
        result = extract_json(text)
        assert result == {"key": "value", "num": 42}

    def test_extract_json_from_fence(self):
        from app.utils.parser import extract_json
        text = '```json\n{"key": "value"}\n```'
        result = extract_json(text)
        assert result["key"] == "value"

    def test_extract_json_from_surrounding_text(self):
        from app.utils.parser import extract_json
        text = 'Here is the result: {"key": "value"} done!'
        result = extract_json(text)
        assert result["key"] == "value"

    def test_extract_json_raises_on_garbage(self):
        from app.utils.parser import extract_json
        with pytest.raises(ValueError):
            extract_json("No JSON here at all!")

    def test_safe_extract_returns_fallback(self):
        from app.utils.parser import safe_extract_json
        result = safe_extract_json("garbage input", fallback={"default": True})
        assert result == {"default": True}
