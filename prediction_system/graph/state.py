"""Shared LangGraph state definition for StudentWell AI."""

from __future__ import annotations

from typing import Any, TypedDict


class StudentWellState(TypedDict, total=False):
    """Shared state passed across the LangGraph early warning workflow."""

    student_data: dict[str, Any]
    processed_features: dict[str, Any]
    detection_results: dict[str, Any]
    explanation: dict[str, Any]
    routing_recommendation: dict[str, Any]
    support_recommendation: dict[str, Any]
    final_alert: dict[str, Any]
    errors: list[str]
    status: str
