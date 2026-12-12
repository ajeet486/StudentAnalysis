"""Tests for Data Analysis Agent and input validators (preprocessing)."""

from __future__ import annotations

import math

import pandas as pd

from agents.data_analysis import analyze_student_record, load_and_validate_dataset


def test_normal_preprocessing_and_change_distinction() -> None:
    record = {
        "student_id": "STU_T1",
        "department": "Computer Science",
        "previous_attendance": 80.0,
        "current_attendance": 60.0,
        "previous_assignments": 90.0,
        "current_assignments": 90.0,
        "previous_marks": 50.0,
        "current_marks": 60.0,
        "support_request": False,
    }
    res = analyze_student_record(record)
    assert res["data_quality_status"] == "valid"
    assert res["validation_errors"] == []

    # 80 -> 60 is 20 percentage-point drop, but -25% relative change
    att = res["measurements"]["attendance"]
    assert att["drop"] == 20.0
    assert att["relative_change_pct"] == -25.0

    # Improvement gives negative drop and positive relative change
    mrk = res["measurements"]["marks"]
    assert mrk["drop"] == -10.0
    assert mrk["relative_change_pct"] == 20.0


def test_missing_attendance_marks_insufficient_data() -> None:
    record = {
        "student_id": "STU_MISS_ATT",
        "department": "Electrical Engineering",
        "previous_attendance": 90.0,
        "current_attendance": math.nan,
        "previous_assignments": 85.0,
        "current_assignments": 82.0,
        "previous_marks": 78.0,
        "current_marks": 76.0,
        "support_request": False,
    }
    res = analyze_student_record(record)
    assert res["data_quality_status"] == "insufficient_data"
    assert "current_attendance" in res["missing_fields"]
    assert res["measurements"]["attendance"]["current"] is None
    assert res["measurements"]["attendance"]["drop"] is None
    assert res["measurements"]["assignments"]["drop"] == 3.0
    assert res["numerical_features"] is None


def test_invalid_percentage_values() -> None:
    for bad_value in (-1.0, 105.0, "not-a-number"):
        record = {
            "student_id": "STU_BAD_PCT",
            "department": "Physics",
            "previous_attendance": 90.0,
            "current_attendance": bad_value,
            "previous_assignments": 85.0,
            "current_assignments": 82.0,
            "previous_marks": 78.0,
            "current_marks": 76.0,
            "support_request": False,
        }
        res = analyze_student_record(record)
        assert res["data_quality_status"] == "error"
        assert len(res["validation_errors"]) >= 1


def test_unknown_academic_department_handled_gracefully() -> None:
    record = {
        "student_id": "STU_UNK_DEPT",
        "department": "Aerospace & Quantum Robotics",
        "previous_attendance": 88.0,
        "current_attendance": 86.0,
        "previous_assignments": 84.0,
        "current_assignments": 83.0,
        "previous_marks": 80.0,
        "current_marks": 79.0,
        "support_request": False,
    }
    res = analyze_student_record(record)
    assert res["data_quality_status"] == "valid"
    assert res["academic_department"] == "Aerospace & Quantum Robotics"


def test_duplicate_student_detection_in_batch_csv(tmp_path) -> None:
    csv_file = tmp_path / "dup.csv"
    df = pd.DataFrame(
        [
            {
                "student_id": "STU001",
                "department": "CS",
                "previous_attendance": 90,
                "current_attendance": 88,
                "previous_assignments": 85,
                "current_assignments": 84,
                "previous_marks": 80,
                "current_marks": 79,
                "support_request": False,
            },
            {
                "student_id": "STU001",
                "department": "CS",
                "previous_attendance": 90,
                "current_attendance": 88,
                "previous_assignments": 85,
                "current_assignments": 84,
                "previous_marks": 80,
                "current_marks": 79,
                "support_request": False,
            },
        ]
    )
    df.to_csv(csv_file, index=False)
    _, summary = load_and_validate_dataset(csv_file)
    assert summary["has_duplicates"] is True
    assert summary["duplicate_student_ids"] == ["STU001"]
