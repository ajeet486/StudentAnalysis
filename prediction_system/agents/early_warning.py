"""Agent 2: Early Warning Agent for StudentWell AI.

Combines two independent detection mechanisms:
1. Rule-Based Detection (configurable percentage-point decline thresholds).
2. Unsupervised Isolation Forest anomaly detection (statistical pattern check).

Key principles:
- Rule detection and anomaly detection stay separate and transparent.
- Disagreements between methods are preserved, never hidden.
- Voluntary `support_request` is always surfaced separately.
- Isolation Forest output is an anomaly indicator, NOT a wellbeing probability.
"""

from __future__ import annotations

from typing import Any

from config.thresholds import DEFAULT_THRESHOLDS, DetectionThresholds
from models.isolation_forest import EngagementIsolationForest


def run_rule_based_detection(
    measurements: dict[str, dict[str, float | None]],
    thresholds: DetectionThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Evaluate configurable percentage-point decline rules independently of ML/LLM."""
    triggered_rules: list[str] = []
    rule_evidence: dict[str, str] = {}

    rule_specs = (
        ("attendance", "attendance_decline", thresholds.attendance_decline, "Attendance"),
        ("assignments", "assignment_decline", thresholds.assignment_decline, "Assignment completion"),
        ("marks", "marks_decline", thresholds.marks_decline, "Marks"),
    )

    for metric_key, rule_name, threshold, label in rule_specs:
        metric = measurements.get(metric_key, {})
        prev_val = metric.get("previous")
        curr_val = metric.get("current")
        drop_val = metric.get("drop")

        if prev_val is None or curr_val is None or drop_val is None:
            continue

        if drop_val >= threshold:
            triggered_rules.append(rule_name)
            rule_evidence[rule_name] = (
                f"{label} declined by {drop_val:.2f} percentage points "
                f"(from {prev_val:.2f}% to {curr_val:.2f}%; threshold >= {threshold:.1f} pp)."
            )

    return {
        "rule_triggered": len(triggered_rules) > 0,
        "triggered_rules": triggered_rules,
        "rule_evidence": rule_evidence,
    }


def determine_outcome_category(
    rule_triggered: bool,
    anomaly_detected: bool,
    data_quality_status: str,
) -> str:
    """Classify detection combination into one of five transparent outcomes."""
    if data_quality_status != "valid":
        return "insufficient_data"
    if rule_triggered and anomaly_detected:
        return "rule_and_anomaly"
    if rule_triggered and not anomaly_detected:
        return "rule_only"
    if not rule_triggered and anomaly_detected:
        return "anomaly_only"
    return "neither"


def run_early_warning(
    processed_features: dict[str, Any],
    thresholds: DetectionThresholds = DEFAULT_THRESHOLDS,
    anomaly_model: EngagementIsolationForest | None = None,
) -> dict[str, Any]:
    """Run rule-based detection and Isolation Forest on processed student features."""
    data_quality_status = processed_features.get("data_quality_status", "error")
    support_request = bool(processed_features.get("support_request", False))
    measurements = processed_features.get("measurements", {})
    numerical_features = processed_features.get("numerical_features")

    if data_quality_status != "valid" or numerical_features is None:
        return {
            "rule_triggered": False,
            "triggered_rules": [],
            "rule_evidence": {},
            "anomaly_detected": False,
            "anomaly_score": None,
            "anomaly_note": (
                "Anomaly detection skipped due to insufficient or invalid input measurements."
            ),
            "support_request": support_request,
            "review_required": support_request,
            "outcome_category": "insufficient_data",
        }

    # 1. Rule-based detection (independent)
    rule_results = run_rule_based_detection(measurements, thresholds=thresholds)

    # 2. Isolation Forest anomaly detection (independent)
    if anomaly_model is not None and anomaly_model.is_fitted:
        ml_results = anomaly_model.predict_one(numerical_features)
    else:
        ml_results = {
            "anomaly_detected": False,
            "anomaly_score": None,
            "model_available": False,
            "model_note": (
                "Isolation Forest reference model unavailable; evaluated using rule engine only."
            ),
        }

    rule_triggered = bool(rule_results["rule_triggered"])
    anomaly_detected = bool(ml_results["anomaly_detected"])
    outcome_category = determine_outcome_category(
        rule_triggered=rule_triggered,
        anomaly_detected=anomaly_detected,
        data_quality_status=data_quality_status,
    )

    # Transparent review flag: any rule trigger, ML anomaly, or voluntary support request
    review_required = rule_triggered or anomaly_detected or support_request

    return {
        "rule_triggered": rule_triggered,
        "triggered_rules": rule_results["triggered_rules"],
        "rule_evidence": rule_results["rule_evidence"],
        "anomaly_detected": anomaly_detected,
        "anomaly_score": ml_results["anomaly_score"],
        "anomaly_note": ml_results["model_note"],
        "support_request": support_request,
        "review_required": review_required,
        "outcome_category": outcome_category,
    }
