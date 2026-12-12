"""12-Department Routing Recommendation Service for StudentWell AI.

IMPORTANT:
- Only recommends from the 12 approved university routing departments.
- Never infers financial, hostel, IT, examination, or personal issues from
  academic engagement drops alone.
- When evidence is insufficient to pinpoint a destination confidently, sets
  `manual_review_required = True` and explains why.
- Supports manual reassignment by authorized university staff.
"""

from __future__ import annotations

from typing import Any

from config.department_mapping import (
    APPROVED_ROUTING_DEPARTMENTS,
    DEPARTMENT_SUPPORT_MAPPING,
)


def _match_support_context(support_context: str | None) -> list[str]:
    """Match explicit structured support context against approved categories."""
    if not support_context or not isinstance(support_context, str):
        return []

    text = support_context.strip().lower()
    if not text:
        return []

    matched_departments: list[str] = []

    # Direct category key match first
    if text in DEPARTMENT_SUPPORT_MAPPING:
        dept = DEPARTMENT_SUPPORT_MAPPING[text].department
        if dept not in matched_departments:
            matched_departments.append(dept)
        return matched_departments

    # Keyword match from approved resource mapping
    for resource in DEPARTMENT_SUPPORT_MAPPING.values():
        if any(keyword in text for keyword in resource.trigger_keywords):
            if resource.department not in matched_departments:
                matched_departments.append(resource.department)

    return matched_departments


def recommend_department_routing(
    processed_features: dict[str, Any],
    detection_results: dict[str, Any],
) -> dict[str, Any]:
    """Recommend routing departments strictly from observable evidence and approved mapping."""
    outcome = detection_results.get("outcome_category", "neither")
    rule_triggered = bool(detection_results.get("rule_triggered", False))
    triggered_rules = list(detection_results.get("triggered_rules", []))
    anomaly_detected = bool(detection_results.get("anomaly_detected", False))
    support_request = bool(detection_results.get("support_request", False))
    support_context = processed_features.get("support_context")

    if outcome == "insufficient_data":
        return {
            "recommended_departments": [],
            "routing_reason": (
                "Input data is insufficient to determine an appropriate support department; "
                "manual staff review is required."
            ),
            "manual_review_required": True,
            "manual_reassignment_supported": True,
            "available_departments_count": len(APPROVED_ROUTING_DEPARTMENTS),
        }

    if not detection_results.get("review_required", False):
        return {
            "recommended_departments": [],
            "routing_reason": (
                "No significant engagement decline, anomaly, or voluntary support request "
                "was detected; no department routing is needed."
            ),
            "manual_review_required": False,
            "manual_reassignment_supported": True,
            "available_departments_count": len(APPROVED_ROUTING_DEPARTMENTS),
        }

    recommended: list[str] = []
    reasons: list[str] = []
    manual_review_required = True

    # Observable academic declines justify initial academic advising review
    academic_rules = {"attendance_decline", "assignment_decline", "marks_decline"}
    if rule_triggered and any(r in academic_rules for r in triggered_rules):
        advising_dept = DEPARTMENT_SUPPORT_MAPPING["academic_engagement"].department
        recommended.append(advising_dept)
        reasons.append(
            "Observable academic engagement declines ("
            + ", ".join(triggered_rules)
            + ") justify an initial review by Academic Advising & Mentoring. "
            "Underlying administrative, financial, IT, or personal factors cannot be "
            "determined from academic percentages alone, so manual staff review is required."
        )

    # Anomaly-only without rule triggers lacks specific causal evidence
    if not rule_triggered and anomaly_detected:
        reasons.append(
            "An unusual statistical engagement pattern was detected without crossing "
            "a specific decline rule threshold; manual review is required because "
            "metric patterns alone cannot identify the appropriate destination among the 12 departments."
        )

    # Voluntary support request handling
    if support_request:
        context_matches = _match_support_context(support_context)
        if context_matches:
            for dept in context_matches:
                if dept not in recommended:
                    recommended.append(dept)
            reasons.append(
                f"Voluntary support request matched approved support context to: "
                f"{', '.join(context_matches)}."
            )
            # When explicit approved context is provided alongside clear evidence,
            # human approval is still tracked in support, and routing has a grounded match.
            if not (not rule_triggered and anomaly_detected):
                manual_review_required = True
        else:
            reasons.append(
                "A voluntary support request was recorded without specific category details; "
                "manual review is required to confirm which university support office the student prefers."
            )
            manual_review_required = True

    if not reasons:
        reasons.append(
            "Available evidence is insufficient to confidently assign a routing department; "
            "manual review is required."
        )

    return {
        "recommended_departments": recommended,
        "routing_reason": " ".join(reasons),
        "manual_review_required": manual_review_required,
        "manual_reassignment_supported": True,
        "available_departments_count": len(APPROVED_ROUTING_DEPARTMENTS),
    }


def apply_manual_reassignment(
    routing_result: dict[str, Any],
    target_departments: list[str],
    staff_reason: str,
) -> dict[str, Any]:
    """Allow authorized staff to manually reassign routing to approved departments."""
    if not target_departments:
        raise ValueError("At least one target department must be provided for reassignment.")

    invalid = [d for d in target_departments if d not in APPROVED_ROUTING_DEPARTMENTS]
    if invalid:
        raise ValueError(
            f"Cannot reassign to unapproved departments: {invalid}. "
            f"Must be among the 12 approved university departments."
        )

    updated = dict(routing_result)
    updated["recommended_departments"] = list(dict.fromkeys(target_departments))
    updated["routing_reason"] = (
        f"Manually reassigned by authorized staff: {staff_reason.strip()}"
    )
    updated["manual_review_required"] = False
    return updated
