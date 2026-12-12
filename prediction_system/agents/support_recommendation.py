"""Agent 4: Support Recommendation Agent for StudentWell AI.

Responsibilities:
- Read detection evidence, engagement changes, and routing recommendations.
- Recommend relevant, evidence-based, non-judgmental academic support actions.
- Draft a supportive check-in message for human review.
- Require mandatory human approval (`approval_required=True`); never send messages automatically.
"""

from __future__ import annotations

from typing import Any

from config.department_mapping import DEPARTMENT_SUPPORT_MAPPING


def _describe_available_resources(recommended_departments: list[str]) -> list[str]:
    """Map recommended departments to approved university resource descriptions."""
    dept_to_desc = {
        res.department: f"{res.department}: {res.description}"
        for res in DEPARTMENT_SUPPORT_MAPPING.values()
    }
    return [dept_to_desc[d] for d in recommended_departments if d in dept_to_desc]


def generate_support_recommendation(
    processed_features: dict[str, Any],
    detection_results: dict[str, Any],
    routing_recommendation: dict[str, Any],
) -> dict[str, Any]:
    """Generate non-judgmental support recommendations and a draft check-in message."""
    outcome = detection_results.get("outcome_category", "neither")
    triggered_rules = detection_results.get("triggered_rules", [])
    anomaly_detected = bool(detection_results.get("anomaly_detected", False))
    support_request = bool(detection_results.get("support_request", False))
    review_required = bool(detection_results.get("review_required", False))
    recommended_departments = list(
        routing_recommendation.get("recommended_departments", [])
    )

    if outcome == "insufficient_data":
        action = (
            "Verify missing academic engagement records with the academic office before outreach."
        )
        if support_request:
            action += (
                " Because a voluntary support request is present, prioritize a brief staff check-in."
            )
        return {
            "recommended_action": action,
            "draft_message": (
                "Hello, our academic support team received your inquiry or noticed incomplete "
                "engagement records for this term. If you would like to connect with an advisor "
                "or share which campus resource would be most helpful, please reply at your convenience."
            ),
            "approval_required": True,
            "suggested_resources": [
                "Academic Advising & Mentoring: Study planning, coursework mentoring, and academic engagement check-ins."
            ],
        }

    if not review_required:
        return {
            "recommended_action": (
                "No intervention required at this time; continue routine academic monitoring."
            ),
            "draft_message": "",
            "approval_required": True,
            "suggested_resources": [],
        }

    suggested_resources = _describe_available_resources(recommended_departments)
    if support_request and not recommended_departments:
        suggested_resources = [
            f"{DEPARTMENT_SUPPORT_MAPPING['academic_engagement'].department}: "
            f"{DEPARTMENT_SUPPORT_MAPPING['academic_engagement'].description}",
            f"{DEPARTMENT_SUPPORT_MAPPING['voluntary_wellbeing_support'].department}: "
            f"{DEPARTMENT_SUPPORT_MAPPING['voluntary_wellbeing_support'].description}",
        ]

    # Build evidence-based recommended action and supportive, non-judgmental draft message
    if triggered_rules and support_request:
        recommended_action = (
            "Review observed engagement declines alongside the student's voluntary support request, "
            "confirm destination department(s), and approve a private check-in."
        )
        draft_message = (
            "Hello, thank you for reaching out with a support request. We also noticed some recent "
            "changes in your academic engagement metrics (attendance, assignments, or coursework marks) "
            "and wanted to offer a private, supportive conversation to connect you with helpful "
            "university resources. Let us know if you would like to schedule a brief check-in."
        )
    elif triggered_rules:
        recommended_action = (
            "Staff review recommended: consider approving a private, supportive academic "
            "advising check-in to discuss coursework and available campus resources."
        )
        draft_message = (
            "Hello, we noticed some recent changes in your academic engagement indicators and "
            "wanted to check in to see how your coursework is going. If helpful, Academic Advising "
            "& Mentoring is available to discuss study planning or connect you with university "
            "support resources—please let us know if you would like to schedule a conversation."
        )
    elif anomaly_detected:
        recommended_action = (
            "Staff review recommended: an unusual engagement pattern was flagged without a specific "
            "decline rule trigger. Review indicator history before deciding on outreach."
        )
        draft_message = (
            "Hello, our academic support team is checking in to make sure you have everything you "
            "need for your courses this term. If you would like to discuss your academic schedule "
            "or explore available university support services, please feel free to reach out."
        )
    else:
        # Voluntary support request without academic decline
        recommended_action = (
            "Follow up promptly on the student's voluntary support request and route to the "
            "appropriate university support office after brief staff review."
        )
        draft_message = (
            "Hello, thank you for submitting a support request. A university staff member will be "
            "glad to connect you with the support office that best fits what you need—please reply "
            "if there is a specific area or time that works best for a private conversation."
        )

    return {
        "recommended_action": recommended_action,
        "draft_message": draft_message,
        "approval_required": True,
        "suggested_resources": suggested_resources,
    }
