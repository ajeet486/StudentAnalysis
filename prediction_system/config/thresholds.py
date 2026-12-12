"""Configurable detection thresholds for StudentWell AI.

IMPORTANT NOTICE:
These thresholds are demonstration configuration values for identifying
observable changes in academic engagement indicators (attendance, assignment
completion, and marks). They are NOT scientifically validated wellbeing,
clinical, or psychological thresholds.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionThresholds:
    """Configurable thresholds for rule-based detection and Isolation Forest."""

    # Percentage-point decline thresholds (previous - current >= threshold)
    attendance_decline: float = 20.0
    assignment_decline: float = 25.0
    marks_decline: float = 15.0

    # Isolation Forest configuration
    min_reference_samples: int = 30
    isolation_forest_contamination: float = 0.12
    isolation_forest_n_estimators: int = 150
    isolation_forest_random_state: int = 42

    def __post_init__(self) -> None:
        for field_name in ("attendance_decline", "assignment_decline", "marks_decline"):
            value = getattr(self, field_name)
            if not (0.0 < value <= 100.0):
                raise ValueError(
                    f"{field_name} must be in (0, 100], got {value}"
                )
        if self.min_reference_samples < 10:
            raise ValueError("min_reference_samples must be at least 10")
        if not (0.0 < self.isolation_forest_contamination < 0.5):
            raise ValueError(
                "isolation_forest_contamination must be in (0, 0.5)"
            )


DEFAULT_THRESHOLDS = DetectionThresholds()
