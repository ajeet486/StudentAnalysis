"""Tests for Isolation Forest anomaly detection model."""

from __future__ import annotations

import pandas as pd
import pytest

from agents.data_analysis import analyze_student_record
from models.isolation_forest import (
    EngagementIsolationForest,
    InsufficientReferenceDataError,
    get_or_train_model,
)


def test_unusual_engagement_pattern_detected(fitted_isolation_forest) -> None:
    # Low attendance (~35%), jump in assignments (45 -> 92), and very high marks (97%)
    # No decline thresholds crossed, yet statistically unusual vs cohort
    unusual_record = {
        "student_id": "STU_UNUSUAL",
        "department": "Mathematics",
        "previous_attendance": 36.0,
        "current_attendance": 35.0,
        "previous_assignments": 45.0,
        "current_assignments": 92.0,
        "previous_marks": 96.0,
        "current_marks": 97.0,
        "support_request": False,
    }
    processed = analyze_student_record(unusual_record)
    pred = fitted_isolation_forest.predict_one(processed["numerical_features"])

    assert pred["model_available"] is True
    assert pred["anomaly_detected"] is True
    assert isinstance(pred["anomaly_score"], float)
    assert pred["anomaly_score"] < 0.0
    assert "not a wellbeing probability" in pred["model_note"].lower()


def test_insufficient_reference_data_raises_error(synthetic_cohort_df: pd.DataFrame) -> None:
    tiny_df = synthetic_cohort_df.iloc[:5].copy()
    single_row_df = synthetic_cohort_df.iloc[:1].copy()

    model = EngagementIsolationForest()
    with pytest.raises(InsufficientReferenceDataError):
        model.fit(tiny_df)

    with pytest.raises(InsufficientReferenceDataError):
        model.fit(single_row_df)


def test_save_and_load_persistence(
    tmp_path,
    fitted_isolation_forest: EngagementIsolationForest,
    synthetic_cohort_df: pd.DataFrame,
) -> None:
    model_file = tmp_path / "if_model.joblib"
    fitted_isolation_forest.save(model_file)
    loaded = EngagementIsolationForest.load(model_file)

    sample = analyze_student_record(synthetic_cohort_df.iloc[900].to_dict())
    orig_pred = fitted_isolation_forest.predict_one(sample["numerical_features"])
    loaded_pred = loaded.predict_one(sample["numerical_features"])

    assert orig_pred["anomaly_detected"] == loaded_pred["anomaly_detected"]
    assert orig_pred["anomaly_score"] == loaded_pred["anomaly_score"]


def test_incompatible_model_retrains_from_reference_csv(
    tmp_path,
    synthetic_cohort_df: pd.DataFrame,
) -> None:
    import joblib

    ref_csv = tmp_path / "ref.csv"
    synthetic_cohort_df.iloc[:100].to_csv(ref_csv, index=False)

    bad_model = tmp_path / "bad_if.joblib"
    joblib.dump({"sklearn_version": "0.0.0-incompatible"}, bad_model)

    retrained = get_or_train_model(
        model_path=bad_model,
        reference_csv_path=ref_csv,
        retrain=False,
    )
    assert retrained.is_fitted is True
    assert retrained.training_sample_count == 100
