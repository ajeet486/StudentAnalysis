"""End-to-end LangGraph workflow tests for StudentWell AI."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

from graph.workflow import run_studentwell_workflow
from schemas.alert_schema import StudentWellAlert


class _FailingLLMClient:
    def invoke(self, _messages):
        raise RuntimeError("Simulated Groq API connection timeout")


class _MalformedLLMClient:
    def invoke(self, _messages):
        return SimpleNamespace(content="This is not valid JSON at all {bad")


class _DiagnosticLLMClient:
    def invoke(self, _messages):
        return SimpleNamespace(
            content='{"explanation": "The student likely has severe depression and anxiety causing missed classes."}'
        )


class _ValidLLMClient:
    def invoke(self, _messages):
        return SimpleNamespace(
            content='{"explanation": "Attendance declined from 95.0% to 58.0% and assignment completion declined from 90.0% to 45.0%. These observable changes may warrant a supportive academic check-in."}'
        )


def test_workflow_normal_engagement_skips_llm(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_WF_NORM",
        "department": "Computer Science",
        "previous_attendance": 88.0,
        "current_attendance": 87.0,
        "previous_assignments": 85.0,
        "current_assignments": 84.0,
        "previous_marks": 79.0,
        "current_marks": 78.0,
        "support_request": False,
    }
    # Even with a failing LLM client, normal engagement should not call LLM
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=True,
        llm_client=_FailingLLMClient(),
    )
    validated = StudentWellAlert.model_validate(result)
    assert validated.status == "No significant change detected"
    assert validated.explanation.generation_method == "not_required"
    assert validated.support.approval_required is True
    json.dumps(result)  # Must be JSON serializable


def test_workflow_groq_api_failure_uses_deterministic_fallback(
    fitted_isolation_forest,
) -> None:
    record = {
        "student_id": "STU_WF_FAIL_LLM",
        "department": "Mechanical Engineering",
        "previous_attendance": 95.0,
        "current_attendance": 58.0,
        "previous_assignments": 90.0,
        "current_assignments": 45.0,
        "previous_marks": 85.0,
        "current_marks": 68.0,
        "support_request": False,
    }
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=True,
        llm_client=_FailingLLMClient(),
    )
    validated = StudentWellAlert.model_validate(result)
    assert validated.status == "Pending human review"
    assert validated.explanation.generation_method == "deterministic_fallback"
    assert "95.0%" in validated.explanation.text
    assert "58.0%" in validated.explanation.text
    assert validated.routing.recommended_departments == ["Academic Advising & Mentoring"]
    assert validated.support.approval_required is True


def test_workflow_malformed_llm_response_uses_fallback(
    fitted_isolation_forest,
) -> None:
    record = {
        "student_id": "STU_WF_BAD_LLM",
        "department": "Electrical Engineering",
        "previous_attendance": 90.0,
        "current_attendance": 62.0,
        "previous_assignments": 85.0,
        "current_assignments": 82.0,
        "previous_marks": 80.0,
        "current_marks": 78.0,
        "support_request": False,
    }
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=True,
        llm_client=_MalformedLLMClient(),
    )
    assert result["status"] == "Pending human review"
    assert result["explanation"]["generation_method"] == "deterministic_fallback"
    assert "90.0%" in result["explanation"]["text"]


def test_workflow_diagnostic_llm_response_rejected_and_falls_back(
    fitted_isolation_forest,
) -> None:
    record = {
        "student_id": "STU_WF_DIAG_LLM",
        "department": "Physics",
        "previous_attendance": 92.0,
        "current_attendance": 60.0,
        "previous_assignments": 85.0,
        "current_assignments": 83.0,
        "previous_marks": 80.0,
        "current_marks": 79.0,
        "support_request": False,
    }
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=True,
        llm_client=_DiagnosticLLMClient(),
    )
    assert result["explanation"]["generation_method"] == "deterministic_fallback"
    assert "depression" not in result["explanation"]["text"].lower()


def test_workflow_valid_mock_llm_response(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_WF_OK_LLM",
        "department": "Computer Science",
        "previous_attendance": 95.0,
        "current_attendance": 58.0,
        "previous_assignments": 90.0,
        "current_assignments": 45.0,
        "previous_marks": 85.0,
        "current_marks": 68.0,
        "support_request": False,
    }
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=True,
        llm_client=_ValidLLMClient(),
    )
    assert result["explanation"]["generation_method"] == "groq_llm"
    assert "95.0%" in result["explanation"]["text"]


def test_workflow_missing_attendance_returns_insufficient_data(
    fitted_isolation_forest,
) -> None:
    record = {
        "student_id": "STU_WF_INSUFF",
        "department": "Civil Engineering",
        "previous_attendance": 90.0,
        "current_attendance": math.nan,
        "previous_assignments": 85.0,
        "current_assignments": 80.0,
        "previous_marks": 78.0,
        "current_marks": 76.0,
        "support_request": False,
    }
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=False,
    )
    validated = StudentWellAlert.model_validate(result)
    assert validated.status == "Insufficient data"
    assert validated.detection.outcome_category == "insufficient_data"
    assert validated.routing.manual_review_required is True


def test_workflow_invalid_percentage_returns_processing_error(
    fitted_isolation_forest,
) -> None:
    record = {
        "student_id": "STU_WF_ERR",
        "department": "Mathematics",
        "previous_attendance": 90.0,
        "current_attendance": 120.0,
        "previous_assignments": 85.0,
        "current_assignments": 80.0,
        "previous_marks": 78.0,
        "current_marks": 76.0,
        "support_request": False,
    }
    result = run_studentwell_workflow(
        record,
        anomaly_model=fitted_isolation_forest,
        use_llm=False,
    )
    validated = StudentWellAlert.model_validate(result)
    assert validated.status == "Processing error"
    assert len(validated.errors) >= 1
    assert validated.routing.manual_review_required is True
