"""Unsupervised Isolation Forest anomaly detector for StudentWell AI.

IMPORTANT:
- This model detects statistically unusual combinations of observable academic
  engagement indicators relative to a reference cohort.
- Anomaly predictions and decision scores are NOT wellbeing probabilities,
  clinical indicators, or diagnoses.
- Never fit this model on a single student's record.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agents.data_analysis import extract_features_dataframe
from config.thresholds import DEFAULT_THRESHOLDS, DetectionThresholds

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "previous_attendance",
    "current_attendance",
    "previous_assignments",
    "current_assignments",
    "previous_marks",
    "current_marks",
    "attendance_drop",
    "assignment_drop",
    "marks_drop",
    "mean_current_engagement",
    "engagement_volatility",
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "isolation_forest.joblib"


class InsufficientReferenceDataError(ValueError):
    """Raised when the reference dataset is too small to fit Isolation Forest safely."""


class EngagementIsolationForest:
    """Pipeline wrapper around StandardScaler + scikit-learn IsolationForest."""

    def __init__(self, thresholds: DetectionThresholds = DEFAULT_THRESHOLDS) -> None:
        self.thresholds = thresholds
        self.feature_columns = list(MODEL_FEATURE_COLUMNS)
        self.pipeline: Pipeline | None = None
        self.training_sample_count: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.pipeline is not None

    def fit(self, reference_df: pd.DataFrame) -> "EngagementIsolationForest":
        """Fit scaler and IsolationForest strictly on reference cohort data."""
        if reference_df is None or len(reference_df) == 0:
            raise InsufficientReferenceDataError(
                "Reference dataset is empty; cannot fit Isolation Forest."
            )

        featured_df = extract_features_dataframe(reference_df)
        if len(featured_df) < self.thresholds.min_reference_samples:
            raise InsufficientReferenceDataError(
                f"Insufficient valid reference records ({len(featured_df)}). "
                f"At least {self.thresholds.min_reference_samples} records are required "
                "to fit Isolation Forest safely without training on single records."
            )

        x_train = featured_df[self.feature_columns]
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=self.thresholds.isolation_forest_n_estimators,
                        contamination=self.thresholds.isolation_forest_contamination,
                        random_state=self.thresholds.isolation_forest_random_state,
                    ),
                ),
            ]
        )
        self.pipeline.fit(x_train)
        self.training_sample_count = int(len(x_train))
        return self

    def predict_one(self, numerical_features: dict[str, float]) -> dict[str, Any]:
        """Score a single student's engineered numerical features without refitting."""
        if not self.is_fitted or self.pipeline is None:
            return {
                "anomaly_detected": False,
                "anomaly_score": None,
                "model_available": False,
                "model_note": "Isolation Forest model is not fitted.",
            }

        missing = [c for c in self.feature_columns if c not in numerical_features]
        if missing:
            return {
                "anomaly_detected": False,
                "anomaly_score": None,
                "model_available": False,
                "model_note": f"Missing model features: {', '.join(missing)}",
            }

        row_df = pd.DataFrame(
            [{col: float(numerical_features[col]) for col in self.feature_columns}],
            columns=self.feature_columns,
        )
        raw_pred = int(self.pipeline.predict(row_df)[0])
        raw_score = float(self.pipeline.decision_function(row_df)[0])

        return {
            "anomaly_detected": raw_pred == -1,
            "anomaly_score": round(raw_score, 4),
            "model_available": True,
            "model_note": (
                "Unsupervised Isolation Forest anomaly detection on engagement features "
                "(negative decision_function score indicates an unusual pattern; not a wellbeing probability)."
            ),
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict anomaly labels and scores across a batch DataFrame."""
        if not self.is_fitted or self.pipeline is None:
            raise RuntimeError("Isolation Forest model must be fitted before predict_batch().")

        featured_df = extract_features_dataframe(df)
        x_eval = featured_df[self.feature_columns]
        preds = self.pipeline.predict(x_eval)
        scores = self.pipeline.decision_function(x_eval)

        result = featured_df.copy()
        result["anomaly_detected"] = preds == -1
        result["anomaly_score"] = scores.round(4)
        return result

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        """Persist fitted pipeline and metadata using joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted EngagementIsolationForest.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "feature_columns": self.feature_columns,
            "thresholds": self.thresholds,
            "training_sample_count": self.training_sample_count,
            "sklearn_version": sklearn.__version__,
        }
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "EngagementIsolationForest":
        """Load a persisted EngagementIsolationForest model."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Saved Isolation Forest model not found at {source}")
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            payload = joblib.load(source)
        saved_version = payload.get("sklearn_version")
        if saved_version != sklearn.__version__:
            raise ValueError(
                f"Persisted model was saved with scikit-learn {saved_version!r}, "
                f"which does not match installed scikit-learn {sklearn.__version__!r}."
            )
        instance = cls(thresholds=payload["thresholds"])
        instance.pipeline = payload["pipeline"]
        instance.feature_columns = payload["feature_columns"]
        instance.training_sample_count = payload["training_sample_count"]
        return instance


def get_or_train_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    reference_csv_path: str | Path | None = None,
    thresholds: DetectionThresholds = DEFAULT_THRESHOLDS,
    retrain: bool = False,
) -> EngagementIsolationForest:
    """Load persisted model or train on a reference CSV dataset if available."""
    path = Path(model_path)
    if path.exists() and not retrain:
        try:
            return EngagementIsolationForest.load(path)
        except (
            InconsistentVersionWarning,
            TypeError,
            ValueError,
            KeyError,
            AttributeError,
            EOFError,
            ModuleNotFoundError,
        ):
            # Persisted artifact is incompatible (e.g. different scikit-learn version) or corrupt;
            # fall through and retrain cleanly from the reference dataset.
            pass

    if reference_csv_path is None:
        reference_csv_path = (
            Path(__file__).resolve().parent.parent / "data" / "students.csv"
        )
    ref_path = Path(reference_csv_path)
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Cannot train Isolation Forest; reference dataset not found at {ref_path}"
        )

    ref_df = pd.read_csv(ref_path)
    model = EngagementIsolationForest(thresholds=thresholds).fit(ref_df)
    model.save(path)
    return model
