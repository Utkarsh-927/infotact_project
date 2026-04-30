"""
app/schemas/response_schema.py
───────────────────────────────
Pydantic models for API responses.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ── PRD sub-models ────────────────────────────────────────────────────────────

class Feature(BaseModel):
    id: str
    name: str
    description: str
    priority: Literal["High", "Medium", "Low"]


class UserStory(BaseModel):
    id: str
    persona: str
    story: str
    acceptance_criteria: list[str]


class SuccessMetric(BaseModel):
    metric: str
    target: str
    measurement_method: str


class Risk(BaseModel):
    risk: str
    mitigation: str


class PRDDocument(BaseModel):
    """Structured PRD document produced by the WriterAgent."""

    title: str
    version: str = "1.0"
    status: str = "draft"
    overview: str
    problem_statement: str
    goals: list[str]
    non_goals: list[str]
    features: list[Feature]
    user_stories: list[UserStory]
    success_metrics: list[SuccessMetric]
    risks: list[Risk]
    timeline: str

    model_config = {"extra": "allow"}          # tolerate extra LLM fields


# ── Critic feedback models ────────────────────────────────────────────────────

class FailedRule(BaseModel):
    rule: str
    issue: str
    suggestion: str


class CriticFeedback(BaseModel):
    """Structured critic evaluation."""

    status: Literal["approve", "reject"]
    score: int = Field(ge=0, le=100)
    summary: str
    passed_rules: list[str]
    failed_rules: list[FailedRule]
    overall_feedback: str

    model_config = {"extra": "allow"}


# ── Feedback history entry ────────────────────────────────────────────────────

class FeedbackHistoryEntry(BaseModel):
    iteration: int
    status: Literal["approve", "reject"]
    score: int
    summary: str
    failed_rules: list[FailedRule]


# ── Top-level API response ────────────────────────────────────────────────────

class GenerateDocResponse(BaseModel):
    """Response body for POST /generate-doc."""

    workflow_status: Literal["approved", "max_iterations_reached", "error"]
    iterations_used: int
    document: dict[str, Any] = Field(
        description="Final PRD document (may be partial on error)."
    )
    final_feedback: dict[str, Any] = Field(
        description="Last critic evaluation.",
        default_factory=dict,
    )
    feedback_history: list[dict[str, Any]] = Field(
        description="All critic evaluations in chronological order.",
        default_factory=list,
    )
    error: str = Field(default="", description="Error message if workflow failed.")
