"""
app/schemas/request_schema.py
──────────────────────────────
Pydantic models for incoming API requests.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class GenerateDocRequest(BaseModel):
    """Request body for POST /generate-doc."""

    topic: str = Field(
        ...,
        min_length=3,
        max_length=200,
        description="Short product or feature name to document.",
        examples=["AI-powered expense tracker mobile app"],
    )
    context: str = Field(
        default="",
        max_length=2000,
        description="Optional additional context, constraints, or requirements.",
        examples=["Target users are freelancers. Must integrate with Stripe."],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "topic": "AI-powered expense tracker mobile app",
                "context": "Target users are freelancers. Must integrate with Stripe and support iOS/Android.",
            }
        }
    }
