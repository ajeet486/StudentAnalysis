"""Agent 1: Data Analysis Agent for StudentWell AI.

Responsibilities:
- Load student data (single record or CSV DataFrame).
- Validate required columns and data types.
- Handle missing values without fabricating data.
- Validate percentage ranges [0, 100].
- Detect duplicate student records in batch inputs.
- Calculate percentage-point drops and relative percentage changes.
- Engineer numerical engagement features for downstream ML and rule evaluation.

This agent does NOT generate alerts or recommendations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.validators import (
    PERCENTAGE_COLUMNS,
    REQUIRED_COLUMNS,
    detect_duplicate_students,
    is_missing,
    parse_support_request,
    sanitize_student_id,
    validate_dataframe_columns,
    validate_percentage,
)


def compute_indicator_metrics(
    previous: float | None,
    current: float | None,
) -> dict[str, float | None]:
    """Compute percentage-point drop and relative percentage change safely."""
    if previous is None or current is None:
        return {
            "previous": previous,
            "current": current,
            "drop": None,
            "relative_change_pct": None,
        }

    drop = round(previous - current, 2)
    if previous > 0.0:
        relative_change_pct = round(((current - previous) / previous) * 100.0, 2)
    elif current == 0.0:
        relative_change_pct = 0.0
    else:
        relative_change_pct = None

    return {
        "previous": previous,
        "current": current,
        "drop": drop,
        "relative_change_pct": relative_change_pct,
    }


def build_numerical_features(
    parsed_percentages: dict[str, float],
) -> dict[str, float]:
    """Build engineered numerical features from validated engagement percentages."""
    att_prev = parsed_percentages["previous_attendance"]
    att_curr = parsed_percentages["current_attendance"]
    ass_prev = parsed_percentages["previous_assignments"]
    ass_curr = parsed_percentages["current_assignments"]
    mrk_prev = parsed_percentages["previous_marks"]
    mrk_curr = parsed_percentages["current_marks"]

    att_drop = round(att_prev - att_curr, 2)
    ass_drop = round(ass_prev - ass_curr, 2)
    mrk_drop = round(mrk_prev - mrk_curr, 2)

    curr_vals = np.array([att_curr, ass_curr, mrk_curr], dtype=float)
    prev_vals = np.array([att_prev, ass_prev, mrk_prev], dtype=float)
    drops = np.array([att_drop, ass_drop, mrk_drop], dtype=float)

    return {
        "previous_attendance": att_prev,
        "current_attendance": att_curr,
        "previous_assignments": ass_prev,
        "current_assignments": ass_curr,
        "previous_marks": mrk_prev,
        "current_marks": mrk_curr,
        "attendance_drop": att_drop,
        "assignment_drop": ass_drop,
        "marks_drop": mrk_drop,
        "mean_previous_engagement": round(float(np.mean(prev_vals)), 2),
        "mean_current_engagement": round(float(np.mean(curr_vals)), 2),
        "overall_mean_drop": round(float(np.mean(drops)), 2),
        "max_drop": round(float(np.max(drops)), 2),
        "engagement_volatility": round(float(np.std(curr_vals)), 2),
        "change_dispersion": round(float(np.std(drops)), 2),
    }


def extract_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Compute engineered numerical feature columns across a clean DataFrame."""
    work = df.copy()
    for col in PERCENTAGE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=list(PERCENTAGE_COLUMNS)).copy()
    for col in PERCENTAGE_COLUMNS:
        work = work[(work[col] >= 0.0) & (work[col] <= 100.0)]

    work["attendance_drop"] = (
        work["previous_attendance"] - work["current_attendance"]
    ).round(2)
    work["assignment_drop"] = (
        work["previous_assignments"] - work["current_assignments"]
    ).round(2)
    work["marks_drop"] = (work["previous_marks"] - work["current_marks"]).round(2)

    curr_matrix = work[
        ["current_attendance", "current_assignments", "current_marks"]
    ].to_numpy(dtype=float)
    prev_matrix = work[
        ["previous_attendance", "previous_assignments", "previous_marks"]
    ].to_numpy(dtype=float)
    drop_matrix = work[
        ["attendance_drop", "assignment_drop", "marks_drop"]
    ].to_numpy(dtype=float)

    work["mean_previous_engagement"] = np.round(prev_matrix.mean(axis=1), 2)
    work["mean_current_engagement"] = np.round(curr_matrix.mean(axis=1), 2)
    work["overall_mean_drop"] = np.round(drop_matrix.mean(axis=1), 2)
    work["max_drop"] = np.round(drop_matrix.max(axis=1), 2)
    work["engagement_volatility"] = np.round(curr_matrix.std(axis=1), 2)
    work["change_dispersion"] = np.round(drop_matrix.std(axis=1), 2)
    return work


def load_and_validate_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV dataset and summarize schema, missing values, and duplicates."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    col_errors = validate_dataframe_columns(df)
    if col_errors:
        raise ValueError("; ".join(col_errors))

    duplicate_ids = detect_duplicate_students(df)
    missing_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}

    summary = {
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "missing_counts": missing_counts,
        "duplicate_student_ids": duplicate_ids,
        "has_duplicates": len(duplicate_ids) > 0,
    }
    return df, summary


def analyze_student_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate and engineer features for a single student record.

    Returns a structured dictionary containing:
    - student_id, academic_department, support_request, support_context
    - measurements (attendance, assignments, marks)
    - numerical_features (None if incomplete/invalid)
    - missing_fields, validation_errors
    - data_quality_status: 'valid' | 'insufficient_data' | 'error'
    """
    if not isinstance(record, dict):
        return {
            "student_id": "UNKNOWN_ID",
            "academic_department": None,
            "support_request": False,
            "support_context": None,
            "measurements": {
                "attendance": compute_indicator_metrics(None, None),
                "assignments": compute_indicator_metrics(None, None),
                "marks": compute_indicator_metrics(None, None),
            },
            "numerical_features": None,
            "missing_fields": [],
            "validation_errors": ["Input student_data must be a dictionary."],
            "data_quality_status": "error",
        }

    missing_keys = [col for col in REQUIRED_COLUMNS if col not in record]
    if missing_keys:
        return {
            "student_id": sanitize_student_id(record.get("student_id")),
            "academic_department": None,
            "support_request": False,
            "support_context": record.get("support_context"),
            "measurements": {
                "attendance": compute_indicator_metrics(None, None),
                "assignments": compute_indicator_metrics(None, None),
                "marks": compute_indicator_metrics(None, None),
            },
            "numerical_features": None,
            "missing_fields": [],
            "validation_errors": [
                f"Missing required fields in input: {', '.join(missing_keys)}"
            ],
            "data_quality_status": "error",
        }

    student_id = sanitize_student_id(record.get("student_id"))
    raw_dept = record.get("department")
    academic_department = (
        str(raw_dept).strip() if not is_missing(raw_dept) else "Unspecified"
    )

    support_request, support_errors = parse_support_request(record.get("support_request"))

    parsed_percentages: dict[str, float | None] = {}
    missing_fields: list[str] = []
    validation_errors: list[str] = list(support_errors)

    for col in PERCENTAGE_COLUMNS:
        parsed_val, err_msg, is_miss = validate_percentage(col, record.get(col))
        parsed_percentages[col] = parsed_val
        if is_miss:
            missing_fields.append(col)
        elif err_msg is not None:
            validation_errors.append(err_msg)

    measurements = {
        "attendance": compute_indicator_metrics(
            parsed_percentages["previous_attendance"],
            parsed_percentages["current_attendance"],
        ),
        "assignments": compute_indicator_metrics(
            parsed_percentages["previous_assignments"],
            parsed_percentages["current_assignments"],
        ),
        "marks": compute_indicator_metrics(
            parsed_percentages["previous_marks"],
            parsed_percentages["current_marks"],
        ),
    }

    if validation_errors:
        return {
            "student_id": student_id,
            "academic_department": academic_department,
            "support_request": support_request,
            "support_context": record.get("support_context"),
            "measurements": measurements,
            "numerical_features": None,
            "missing_fields": missing_fields,
            "validation_errors": validation_errors,
            "data_quality_status": "error",
        }

    if missing_fields:
        return {
            "student_id": student_id,
            "academic_department": academic_department,
            "support_request": support_request,
            "support_context": record.get("support_context"),
            "measurements": measurements,
            "numerical_features": None,
            "missing_fields": missing_fields,
            "validation_errors": [],
            "data_quality_status": "insufficient_data",
        }

    clean_percentages = {
        k: float(v) for k, v in parsed_percentages.items() if v is not None
    }
    numerical_features = build_numerical_features(clean_percentages)

    return {
        "student_id": student_id,
        "academic_department": academic_department,
        "support_request": support_request,
        "support_context": record.get("support_context"),
        "measurements": measurements,
        "numerical_features": numerical_features,
        "missing_fields": [],
        "validation_errors": [],
        "data_quality_status": "valid",
    }
