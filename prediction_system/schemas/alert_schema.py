"""Pydantic schemas for StudentWell AI inputs, intermediate outputs, and final alerts."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from config.department_mapping import APPROVED_ROUTING_DEPARTMENTS

AlertStatus = Literal[
    "Pending human review",
    "No significant change detected",
    "Insufficient data",
    "Processing error",
]

DetectionOutcome = Literal[
    "rule_and_anomaly",
    "rule_only",
    "anomaly_only",
    "neither",
    "insufficient_data",
]


class IndicatorMeasurement(BaseModel):
    """Previous, current, and change values for a single academic indicator."""

    previous: Optional[float] = Field(
        default=None, description="Previous percentage value (0-100)."
    )
    current: Optional[float] = Field(
        default=None, description="Current percentage value (0-100)."
    )
    drop: Optional[float] = Field(
        default=None,
        description="Percentage-point decline: previous - current (positive means decline).",
    )
    relative_change_pct: Optional[float] = Field(
        default=None,
        description="Relative percentage change: ((current - previous) / previous) * 100.",
    )


class MeasurementsSchema(BaseModel):
    """Academic engagement indicator measurements."""

    attendance: IndicatorMeasurement = Field(default_factory=IndicatorMeasurement)
    assignments: IndicatorMeasurement = Field(default_factory=IndicatorMeasurement)
    marks: IndicatorMeasurement = Field(default_factory=IndicatorMeasurement)


class DetectionSchema(BaseModel):
    """Combined rule-based and Isolation Forest anomaly detection results."""

    rule_triggered: bool = False
    triggered_rules: list[str] = Field(default_factory=list)
    rule_evidence: dict[str, str] = Field(default_factory=dict)
    anomaly_detected: bool = False
    anomaly_score: Optional[float] = Field(
        default=None,
        description="Isolation Forest decision_function score (lower = more unusual). Not a wellbeing probability.",
    )
    anomaly_note: str = (
        "Anomaly detection identifies unusual indicator patterns; it is not a wellbeing probability or diagnosis."
    )
    support_request: bool = False
    review_required: bool = False
    outcome_category: DetectionOutcome = "neither"


class LLMExplanationOutput(BaseModel):
    """Structured Pydantic schema expected from the Groq LLM."""

    explanation: str = Field(
        ...,
        min_length=15,
        max_length=700,
        description="Factual, non-diagnostic explanation citing exact observed values.",
    )


class ExplanationSchema(BaseModel):
    """Explanation section of the final alert."""

    text: str
    generation_method: Literal["groq_llm", "deterministic_fallback", "not_required"] = (
        "deterministic_fallback"
    )
    model_used: Optional[str] = None


class RoutingSchema(BaseModel):
    """Department routing recommendation constrained to the 12 approved departments."""

    recommended_departments: list[str] = Field(default_factory=list)
    routing_reason: str
    manual_review_required: bool = True
    manual_reassignment_supported: bool = True
    available_departments_count: int = len(APPROVED_ROUTING_DEPARTMENTS)

    @field_validator("recommended_departments")
    @classmethod
    def validate_approved_departments(cls, departments: list[str]) -> list[str]:
        invalid = [d for d in departments if d not in APPROVED_ROUTING_DEPARTMENTS]
        if invalid:
            raise ValueError(
                f"Unapproved routing departments detected: {invalid}"
            )
        return departments


class SupportSchema(BaseModel):
    """Evidence-based, human-approved support recommendation and draft outreach."""

    recommended_action: str
    draft_message: str
    approval_required: bool = True
    suggested_resources: list[str] = Field(default_factory=list)


class StudentWellAlert(BaseModel):
    """Top-level JSON-serializable alert schema returned to the FastAPI backend."""

    student_id: str
    academic_department: Optional[str] = None
    measurements: MeasurementsSchema = Field(default_factory=MeasurementsSchema)
    detection: DetectionSchema = Field(default_factory=DetectionSchema)
    explanation: ExplanationSchema
    routing: RoutingSchema
    support: SupportSchema
    status: AlertStatus
    errors: list[str] = Field(default_factory=list)
