"""Agent 3: Explanation Agent for StudentWell AI.

Uses Groq via LangChain (`ChatGroq`) with Pydantic structured output validation
to generate clear, factual, non-diagnostic explanations of observable academic
engagement changes.

Privacy & Safety:
- Sends ONLY pseudonymous student_id and structured detection evidence.
- Never sends personal names, emails, or sensitive metadata.
- Never diagnoses mental health conditions or invents reasons for behavior.
- Always falls back to a deterministic Python explanation if Groq is
  unavailable, unconfigured, errors out, or returns malformed/unsafe output.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import ValidationError

from schemas.alert_schema import LLMExplanationOutput

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv()

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

# Safety guard against clinical/diagnostic phrasing
PROHIBITED_DIAGNOSTIC_TERMS: tuple[str, ...] = (
    "depression",
    "depressed",
    "anxiety",
    "anxious",
    "mental illness",
    "mental disorder",
    "psychiatric",
    "psychological condition",
    "diagnosed",
    "diagnosis",
    "suicidal",
    "self-harm",
    "bipolar",
    "ptsd",
)

SYSTEM_PROMPT = """You are an academic engagement reporting assistant for a university early warning system.
Your sole task is to summarize observable academic engagement changes objectively for authorized university staff.

STRICT RULES:
1. Mention exact previous and current percentage values for the indicators that changed.
2. NEVER diagnose mental health conditions or infer depression, anxiety, or psychological issues.
3. NEVER invent reasons (such as family, financial, medical, or personal causes) for engagement changes.
4. NEVER interpret anomaly scores as probabilities of wellbeing risk.
5. Use neutral, non-judgmental, factual language in 2 to 4 concise sentences.
6. Return ONLY valid JSON matching: {"explanation": "<text>"}."""


def _contains_prohibited_terms(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in PROHIBITED_DIAGNOSTIC_TERMS)


def build_deterministic_explanation(
    student_id: str,
    measurements: dict[str, dict[str, float | None]],
    detection_results: dict[str, Any],
) -> str:
    """Generate a deterministic, evidence-backed explanation without an LLM."""
    outcome = detection_results.get("outcome_category", "neither")
    triggered_rules = detection_results.get("triggered_rules", [])
    anomaly_detected = bool(detection_results.get("anomaly_detected", False))
    anomaly_score = detection_results.get("anomaly_score")
    support_request = bool(detection_results.get("support_request", False))

    if outcome == "insufficient_data":
        base = (
            f"Record {student_id} has incomplete academic engagement measurements, "
            "so full automated comparison could not be completed."
        )
        if support_request:
            base += " A voluntary student support request was also recorded and requires staff review."
        return base

    parts: list[str] = []
    indicator_labels = (
        ("attendance", "attendance_decline", "Attendance"),
        ("assignments", "assignment_decline", "Assignment completion"),
        ("marks", "marks_decline", "Marks"),
    )
    declines: list[str] = []
    for key, rule_name, label in indicator_labels:
        metric = measurements.get(key, {})
        prev_v = metric.get("previous")
        curr_v = metric.get("current")
        drop_v = metric.get("drop")
        if rule_name in triggered_rules and prev_v is not None and curr_v is not None:
            declines.append(
                f"{label} declined from {prev_v:.1f}% to {curr_v:.1f}% "
                f"(a {drop_v:.1f} percentage-point drop)"
            )

    if declines:
        parts.append("; ".join(declines) + ".")

    if anomaly_detected:
        score_text = (
            f" (Isolation Forest decision score: {anomaly_score:.4f})"
            if anomaly_score is not None
            else ""
        )
        if declines:
            parts.append(
                f"Additionally, the combined engagement pattern was flagged as statistically unusual{score_text}."
            )
        else:
            att = measurements.get("attendance", {})
            ass = measurements.get("assignments", {})
            mrk = measurements.get("marks", {})
            parts.append(
                f"No individual decline threshold was exceeded, but an unusual engagement pattern was detected{score_text} "
                f"(attendance {att.get('previous')}% -> {att.get('current')}%, "
                f"assignments {ass.get('previous')}% -> {ass.get('current')}%, "
                f"marks {mrk.get('previous')}% -> {mrk.get('current')}%)."
            )

    if support_request:
        if parts:
            parts.append("The student also submitted a voluntary support request.")
        else:
            parts.append(
                "No significant decline in attendance, assignments, or marks was observed, "
                "but the student submitted a voluntary support request."
            )

    if not parts:
        return (
            "No significant declines or unusual engagement patterns were observed across "
            "attendance, assignment completion, or marks."
        )

    parts.append("These observable indicators may warrant a supportive human check-in.")
    return " ".join(parts)


def _build_minimal_llm_payload(
    student_id: str,
    measurements: dict[str, dict[str, float | None]],
    detection_results: dict[str, Any],
) -> dict[str, Any]:
    """Build privacy-minimized structured evidence payload for Groq."""
    return {
        "pseudonymous_id": student_id,
        "measurements": {
            k: {
                "previous_pct": v.get("previous"),
                "current_pct": v.get("current"),
                "drop_percentage_points": v.get("drop"),
            }
            for k, v in measurements.items()
        },
        "triggered_rules": detection_results.get("triggered_rules", []),
        "anomaly_detected": detection_results.get("anomaly_detected", False),
        "anomaly_score": detection_results.get("anomaly_score"),
        "voluntary_support_request": detection_results.get("support_request", False),
        "outcome_category": detection_results.get("outcome_category"),
    }


def _parse_llm_response(raw_content: Any) -> LLMExplanationOutput:
    """Parse and Pydantic-validate LLM response content."""
    if isinstance(raw_content, LLMExplanationOutput):
        return raw_content
    if isinstance(raw_content, dict):
        return LLMExplanationOutput.model_validate(raw_content)
    if isinstance(raw_content, str):
        cleaned = raw_content.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(
                line for line in lines if not line.strip().startswith("```")
            ).strip()
        parsed = json.loads(cleaned)
        return LLMExplanationOutput.model_validate(parsed)
    raise ValueError(f"Unsupported LLM response type: {type(raw_content).__name__}")


def generate_explanation(
    processed_features: dict[str, Any],
    detection_results: dict[str, Any],
    use_llm: bool = True,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Generate a validated explanation using Groq LLM with deterministic fallback."""
    student_id = str(processed_features.get("student_id", "UNKNOWN_ID"))
    measurements = processed_features.get("measurements", {})
    review_required = bool(detection_results.get("review_required", False))

    if not review_required:
        text = build_deterministic_explanation(
            student_id=student_id,
            measurements=measurements,
            detection_results=detection_results,
        )
        return {
            "text": text,
            "generation_method": "not_required",
            "model_used": None,
        }

    fallback_text = build_deterministic_explanation(
        student_id=student_id,
        measurements=measurements,
        detection_results=detection_results,
    )

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL

    has_valid_key = bool(api_key) and api_key != "your_groq_api_key_here"
    if not use_llm or (llm_client is None and not has_valid_key):
        return {
            "text": fallback_text,
            "generation_method": "deterministic_fallback",
            "model_used": None,
        }

    try:
        client = llm_client or ChatGroq(
            api_key=api_key,
            model=model_name,
            temperature=0.1,
            max_tokens=300,
            timeout=15.0,
        )
        evidence_payload = _build_minimal_llm_payload(
            student_id=student_id,
            measurements=measurements,
            detection_results=detection_results,
        )
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Summarize the following observable engagement evidence:\n"
                    + json.dumps(evidence_payload, indent=2)
                )
            ),
        ]
        response = client.invoke(messages)
        content = getattr(response, "content", response)
        validated = _parse_llm_response(content)

        if _contains_prohibited_terms(validated.explanation):
            raise ValueError("LLM output contained prohibited diagnostic terminology.")

        return {
            "text": validated.explanation.strip(),
            "generation_method": "groq_llm",
            "model_used": model_name,
        }
    except (ValidationError, json.JSONDecodeError, ValueError, Exception):
        # Never halt the pipeline on LLM failure, timeout, or malformed response
        return {
            "text": fallback_text,
            "generation_method": "deterministic_fallback",
            "model_used": None,
        }
