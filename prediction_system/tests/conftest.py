"""Shared pytest fixtures for StudentWell AI tests."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.thresholds import DEFAULT_THRESHOLDS
from data.generate_dataset import generate_synthetic_students
from models.isolation_forest import EngagementIsolationForest


@pytest.fixture(scope="session")
def synthetic_cohort_df() -> pd.DataFrame:
    """Deterministic synthetic cohort DataFrame (1,000 rows)."""
    return generate_synthetic_students(seed=42)


@pytest.fixture(scope="session")
def fitted_isolation_forest(synthetic_cohort_df: pd.DataFrame) -> EngagementIsolationForest:
    """Fitted Isolation Forest trained on the first 800 synthetic reference rows."""
    train_df = synthetic_cohort_df.iloc[:800].copy()
    return EngagementIsolationForest(thresholds=DEFAULT_THRESHOLDS).fit(train_df)
