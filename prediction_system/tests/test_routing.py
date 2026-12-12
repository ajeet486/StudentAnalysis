"""Tests for the 12-department routing recommendation service."""

from __future__ import annotations

import pytest

from config.department_mapping import APPROVED_ROUTING_DEPARTMENTS
from routing.department_router import (
    apply_manual_reassignment,
    recommend_department_routing,
)


def test_twelve_approved_departments_defined() -> None:
    assert len(APPROVED_ROUTING_DEPARTMENTS) == 12


def test_academic_decline_routes_to_advising_with_manual_review() -> None:
    processed = {"student_id": "STU_R1", "support_context": None}
    detection = {
        "outcome_category": "rule_and_anomaly",
        "rule_triggered": True,
        "triggered_rules": ["attendance_decline", "assignment_decline"],
        "anomaly_detected": True,
        "support_request": False,
        "review_required": True,
    }
    routing = recommend_department_routing(processed, detection)
    assert routing["recommended_departments"] == ["Academic Advising & Mentoring"]
    assert routing["manual_review_required"] is True
    assert "academic" in routing["routing_reason"].lower()
    # Must not guess financial, hostel, or IT destinations from academic drops
    for forbidden in (
        "Finance & Accounts",
        "Scholarships & Financial Aid",
        "Hostel, Transport & Campus Facilities",
        "IT & Learning Management Systems",
    ):
        assert forbidden not in routing["recommended_departments"]


def test_anomaly_only_requires_manual_review_without_arbitrary_routing() -> None:
    processed = {"student_id": "STU_R2", "support_context": None}
    detection = {
        "outcome_category": "anomaly_only",
        "rule_triggered": False,
        "triggered_rules": [],
        "anomaly_detected": True,
        "support_request": False,
        "review_required": True,
    }
    routing = recommend_department_routing(processed, detection)
    assert routing["recommended_departments"] == []
    assert routing["manual_review_required"] is True
    assert "manual review is required" in routing["routing_reason"].lower()


def test_voluntary_support_without_context_requires_manual_review() -> None:
    processed = {"student_id": "STU_R3", "support_context": None}
    detection = {
        "outcome_category": "neither",
        "rule_triggered": False,
        "triggered_rules": [],
        "anomaly_detected": False,
        "support_request": True,
        "review_required": True,
    }
    routing = recommend_department_routing(processed, detection)
    assert routing["recommended_departments"] == []
    assert routing["manual_review_required"] is True


def test_explicit_support_context_matches_approved_department() -> None:
    processed = {
        "student_id": "STU_R4",
        "support_context": "Unable to access LMS portal and assignment submission page",
    }
    detection = {
        "outcome_category": "neither",
        "rule_triggered": False,
        "triggered_rules": [],
        "anomaly_detected": False,
        "support_request": True,
        "review_required": True,
    }
    routing = recommend_department_routing(processed, detection)
    assert "IT & Learning Management Systems" in routing["recommended_departments"]


def test_manual_reassignment_validates_department_list() -> None:
    base_routing = {
        "recommended_departments": [],
        "routing_reason": "Pending review.",
        "manual_review_required": True,
        "manual_reassignment_supported": True,
        "available_departments_count": 12,
    }
    reassigned = apply_manual_reassignment(
        base_routing,
        ["Examination Cell"],
        "Student clarified exam timetable conflict.",
    )
    assert reassigned["recommended_departments"] == ["Examination Cell"]
    assert reassigned["manual_review_required"] is False

    with pytest.raises(ValueError):
        apply_manual_reassignment(base_routing, ["Invented Department"], "Invalid")
