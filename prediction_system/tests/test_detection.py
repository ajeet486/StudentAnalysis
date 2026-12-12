"""Tests for Early Warning Agent (rule-based + combined detection)."""

from __future__ import annotations

from agents.data_analysis import analyze_student_record
from agents.early_warning import determine_outcome_category, run_early_warning
from config.thresholds import DetectionThresholds


def test_normal_engagement_triggers_nothing(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_NORM",
        "department": "Computer Science",
        "previous_attendance": 86.0,
        "current_attendance": 84.0,
        "previous_assignments": 84.0,
        "current_assignments": 82.0,
        "previous_marks": 78.0,
        "current_marks": 77.0,
        "support_request": False,
    }
    processed = analyze_student_record(record)
    det = run_early_warning(processed, anomaly_model=fitted_isolation_forest)

    assert det["rule_triggered"] is False
    assert det["triggered_rules"] == []
    assert det["anomaly_detected"] is False
    assert det["support_request"] is False
    assert det["review_required"] is False
    assert det["outcome_category"] == "neither"


def test_significant_attendance_decline(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_ATT",
        "department": "Civil Engineering",
        "previous_attendance": 92.0,
        "current_attendance": 64.0,
        "previous_assignments": 82.0,
        "current_assignments": 80.0,
        "previous_marks": 76.0,
        "current_marks": 74.0,
        "support_request": False,
    }
    processed = analyze_student_record(record)
    det = run_early_warning(processed, anomaly_model=fitted_isolation_forest)

    assert det["rule_triggered"] is True
    assert det["triggered_rules"] == ["attendance_decline"]
    assert "28.00 percentage points" in det["rule_evidence"]["attendance_decline"]
    assert det["review_required"] is True


def test_significant_assignment_decline(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_ASS",
        "department": "Mathematics",
        "previous_attendance": 85.0,
        "current_attendance": 83.0,
        "previous_assignments": 90.0,
        "current_assignments": 55.0,
        "previous_marks": 75.0,
        "current_marks": 73.0,
        "support_request": False,
    }
    processed = analyze_student_record(record)
    det = run_early_warning(processed, anomaly_model=fitted_isolation_forest)

    assert det["rule_triggered"] is True
    assert det["triggered_rules"] == ["assignment_decline"]
    assert det["review_required"] is True


def test_declines_in_all_three_indicators(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_ALL3",
        "department": "Biotechnology",
        "previous_attendance": 95.0,
        "current_attendance": 58.0,
        "previous_assignments": 90.0,
        "current_assignments": 45.0,
        "previous_marks": 85.0,
        "current_marks": 68.0,
        "support_request": False,
    }
    processed = analyze_student_record(record)
    det = run_early_warning(processed, anomaly_model=fitted_isolation_forest)

    assert det["rule_triggered"] is True
    assert det["triggered_rules"] == [
        "attendance_decline",
        "assignment_decline",
        "marks_decline",
    ]
    assert det["anomaly_detected"] is True
    assert det["outcome_category"] == "rule_and_anomaly"
    assert det["review_required"] is True


def test_voluntary_support_request_without_decline(fitted_isolation_forest) -> None:
    record = {
        "student_id": "STU_VOL",
        "department": "Business Administration",
        "previous_attendance": 88.0,
        "current_attendance": 87.0,
        "previous_assignments": 86.0,
        "current_assignments": 86.0,
        "previous_marks": 80.0,
        "current_marks": 81.0,
        "support_request": True,
    }
    processed = analyze_student_record(record)
    det = run_early_warning(processed, anomaly_model=fitted_isolation_forest)

    assert det["rule_triggered"] is False
    assert det["anomaly_detected"] is False
    assert det["support_request"] is True
    assert det["review_required"] is True
    assert det["outcome_category"] == "neither"


def test_configurable_thresholds_respected() -> None:
    strict = DetectionThresholds(
        attendance_decline=10.0,
        assignment_decline=10.0,
        marks_decline=10.0,
    )
    record = {
        "student_id": "STU_CFG",
        "department": "Physics",
        "previous_attendance": 85.0,
        "current_attendance": 73.0,
        "previous_assignments": 80.0,
        "current_assignments": 79.0,
        "previous_marks": 75.0,
        "current_marks": 74.0,
        "support_request": False,
    }
    processed = analyze_student_record(record)
    det = run_early_warning(processed, thresholds=strict, anomaly_model=None)
    assert det["rule_triggered"] is True
    assert det["triggered_rules"] == ["attendance_decline"]


def test_outcome_categories() -> None:
    assert determine_outcome_category(True, True, "valid") == "rule_and_anomaly"
    assert determine_outcome_category(True, False, "valid") == "rule_only"
    assert determine_outcome_category(False, True, "valid") == "anomaly_only"
    assert determine_outcome_category(False, False, "valid") == "neither"
    assert determine_outcome_category(False, False, "insufficient_data") == "insufficient_data"
