"""Validation and sanitization utilities for StudentWell AI."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "student_id",
    "department",
    "previous_attendance",
    "current_attendance",
    "previous_assignments",
    "current_assignments",
    "previous_marks",
    "current_marks",
    "support_request",
)

PERCENTAGE_COLUMNS: tuple[str, ...] = (
    "previous_attendance",
    "current_attendance",
    "previous_assignments",
    "current_assignments",
    "previous_marks",
    "current_marks",
)


def is_missing(value: Any) -> bool:
    """Return True if a scalar value is None, NaN, or blank string."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def parse_support_request(value: Any) -> tuple[bool, list[str]]:
    """Parse support_request into a boolean without guessing invalid values."""
    if is_missing(value):
        return False, ["Missing value for 'support_request'; defaulted to False."]
    if isinstance(value, bool):
        return value, []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(int(value)), []
        return False, [f"Invalid numeric value for 'support_request': {value!r}"]
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True, []
        if normalized in {"false", "0", "no", "n"}:
            return False, []
    return False, [f"Invalid value for 'support_request': {value!r}"]


def validate_percentage(field_name: str, value: Any) -> tuple[float | None, str | None, bool]:
    """Validate a percentage field in [0, 100].

    Returns:
        (parsed_float_or_none, error_message_or_none, is_missing_flag)
    """
    if is_missing(value):
        return None, f"Missing value for '{field_name}'.", True

    try:
        numeric_val = float(value)
    except (TypeError, ValueError):
        return None, f"Non-numeric percentage value for '{field_name}': {value!r}.", False

    if math.isnan(numeric_val) or math.isinf(numeric_val):
        return None, f"Invalid non-finite value for '{field_name}': {value!r}.", False

    if not (0.0 <= numeric_val <= 100.0):
        return (
            None,
            f"Percentage out of valid range [0, 100] for '{field_name}': {numeric_val}.",
            False,
        )

    return round(numeric_val, 2), None, False


def validate_dataframe_columns(df: pd.DataFrame) -> list[str]:
    """Verify all required columns exist in a DataFrame."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return [f"Missing required columns: {', '.join(missing_cols)}"]
    return []


def detect_duplicate_students(df: pd.DataFrame) -> list[str]:
    """Return duplicate student_id values found in a DataFrame."""
    if "student_id" not in df.columns:
        return []
    duplicated_mask = df["student_id"].duplicated(keep=False)
    if not duplicated_mask.any():
        return []
    return sorted(df.loc[duplicated_mask, "student_id"].astype(str).unique().tolist())


def sanitize_student_id(student_id: Any) -> str:
    """Ensure a safe pseudonymous identifier string."""
    if is_missing(student_id):
        return "UNKNOWN_ID"
    return str(student_id).strip()[:64]
