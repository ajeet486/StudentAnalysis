"""LangGraph StateGraph orchestration for StudentWell AI.

Workflow:
    Input Student Data
        -> Data Analysis Agent
        -> [Conditional: Processing error | Insufficient data | Valid]
        -> Early Warning Agent
        -> [Conditional: No significant change | Review required]
        -> Explanation Agent (Groq LLM + deterministic fallback)
        -> Department Routing Recommendation (12-department approved mapping)
        -> Support Recommendation Agent (human-in-the-loop draft)
        -> Final Structured Alert (Pydantic-validated JSON dict)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.data_analysis import analyze_student_record
from agents.early_warning import run_early_warning
from agents.explanation import build_deterministic_explanation, generate_explanation
from agents.support_recommendation import generate_support_recommendation
from config.department_mapping import APPROVED_ROUTING_DEPARTMENTS
from config.thresholds import DEFAULT_THRESHOLDS, DetectionThresholds
from graph.state import StudentWellState
from models.isolation_forest import (
    DEFAULT_MODEL_PATH,
    EngagementIsolationForest,
    InsufficientReferenceDataError,
    get_or_train_model,
)
from routing.department_router import recommend_department_routing
from schemas.alert_schema import StudentWellAlert


def _resolve_default_model(
    thresholds: DetectionThresholds,
) -> EngagementIsolationForest | None:
    """Load persisted Isolation Forest model or train from default CSV if available."""
    try:
        return get_or_train_model(
            model_path=DEFAULT_MODEL_PATH,
            reference_csv_path=Path(__file__).resolve().parent.parent
            / "data"
            / "students.csv",
            thresholds=thresholds,
            retrain=False,
        )
    except (FileNotFoundError, InsufficientReferenceDataError):
        return None


def build_studentwell_graph(
    thresholds: DetectionThresholds = DEFAULT_THRESHOLDS,
    anomaly_model: EngagementIsolationForest | None = None,
    use_llm: bool = True,
    llm_client: Any | None = None,
):
    """Build and compile the LangGraph StateGraph for StudentWell AI."""

    def data_analysis_node(state: StudentWellState) -> dict[str, Any]:
        processed = analyze_student_record(state.get("student_data", {}))
        errors = list(state.get("errors", []))
        errors.extend(processed.get("validation_errors", []))

        quality = processed.get("data_quality_status", "error")
        if quality == "error":
            status = "Processing error"
        elif quality == "insufficient_data":
            status = "Insufficient data"
        else:
            status = "Data validated"

        return {
            "processed_features": processed,
            "errors": errors,
            "status": status,
        }

    def route_after_data_analysis(state: StudentWellState) -> str:
        quality = state.get("processed_features", {}).get("data_quality_status", "error")
        if quality in {"error", "insufficient_data"}:
            return "finalize_non_valid"
        return "early_warning"

    def early_warning_node(state: StudentWellState) -> dict[str, Any]:
        processed = state["processed_features"]
        detection = run_early_warning(
            processed_features=processed,
            thresholds=thresholds,
            anomaly_model=anomaly_model,
        )
        status = (
            "Pending human review"
            if detection.get("review_required", False)
            else "No significant change detected"
        )
        return {
            "detection_results": detection,
            "status": status,
        }

    def route_after_early_warning(state: StudentWellState) -> str:
        review_required = bool(
            state.get("detection_results", {}).get("review_required", False)
        )
        if review_required:
            return "explanation"
        return "finalize_no_change"

    def explanation_node(state: StudentWellState) -> dict[str, Any]:
        explanation = generate_explanation(
            processed_features=state["processed_features"],
            detection_results=state["detection_results"],
            use_llm=use_llm,
            llm_client=llm_client,
        )
        return {"explanation": explanation}

    def department_routing_node(state: StudentWellState) -> dict[str, Any]:
        routing = recommend_department_routing(
            processed_features=state["processed_features"],
            detection_results=state["detection_results"],
        )
        return {"routing_recommendation": routing}

    def support_recommendation_node(state: StudentWellState) -> dict[str, Any]:
        support = generate_support_recommendation(
            processed_features=state["processed_features"],
            detection_results=state["detection_results"],
            routing_recommendation=state["routing_recommendation"],
        )
        return {"support_recommendation": support}

    def finalize_non_valid_node(state: StudentWellState) -> dict[str, Any]:
        processed = state.get("processed_features", {})
        errors = list(state.get("errors", []))
        quality = processed.get("data_quality_status", "error")
        support_request = bool(processed.get("support_request", False))
        missing_fields = processed.get("missing_fields", [])

        detection = run_early_warning(
            processed_features=processed,
            thresholds=thresholds,
            anomaly_model=anomaly_model,
        )

        if quality == "insufficient_data":
            status = "Insufficient data"
            explanation_text = (
                f"Insufficient data: missing field(s) {', '.join(missing_fields)}. "
                + build_deterministic_explanation(
                    student_id=processed.get("student_id", "UNKNOWN_ID"),
                    measurements=processed.get("measurements", {}),
                    detection_results=detection,
                )
            )
            routing = recommend_department_routing(processed, detection)
            support = generate_support_recommendation(processed, detection, routing)
        else:
            status = "Processing error"
            explanation_text = (
                "Unable to process student record due to validation errors: "
                + "; ".join(errors or ["Unknown validation error."])
            )
            routing = {
                "recommended_departments": [],
                "routing_reason": "Input validation failed; manual data verification required.",
                "manual_review_required": True,
                "manual_reassignment_supported": True,
                "available_departments_count": len(APPROVED_ROUTING_DEPARTMENTS),
            }
            support = {
                "recommended_action": (
                    "Correct invalid input fields and re-run analysis."
                    + (" Prioritize follow-up for voluntary support request." if support_request else "")
                ),
                "draft_message": "",
                "approval_required": True,
                "suggested_resources": [],
            }

        explanation = {
            "text": explanation_text,
            "generation_method": "not_required",
            "model_used": None,
        }
        return {
            "detection_results": detection,
            "explanation": explanation,
            "routing_recommendation": routing,
            "support_recommendation": support,
            "status": status,
        }

    def finalize_no_change_node(state: StudentWellState) -> dict[str, Any]:
        processed = state["processed_features"]
        detection = state["detection_results"]
        explanation = generate_explanation(
            processed_features=processed,
            detection_results=detection,
            use_llm=False,
        )
        routing = recommend_department_routing(processed, detection)
        support = generate_support_recommendation(processed, detection, routing)
        return {
            "explanation": explanation,
            "routing_recommendation": routing,
            "support_recommendation": support,
            "status": "No significant change detected",
        }

    def finalize_alert_node(state: StudentWellState) -> dict[str, Any]:
        processed = state["processed_features"]
        alert = StudentWellAlert.model_validate(
            {
                "student_id": processed.get("student_id", "UNKNOWN_ID"),
                "academic_department": processed.get("academic_department"),
                "measurements": processed.get("measurements", {}),
                "detection": state["detection_results"],
                "explanation": state["explanation"],
                "routing": state["routing_recommendation"],
                "support": state["support_recommendation"],
                "status": state["status"],
                "errors": state.get("errors", []),
            }
        )
        return {"final_alert": alert.model_dump()}

    graph = StateGraph(StudentWellState)
    graph.add_node("data_analysis", data_analysis_node)
    graph.add_node("early_warning", early_warning_node)
    graph.add_node("explanation", explanation_node)
    graph.add_node("department_routing", department_routing_node)
    graph.add_node("support_recommendation", support_recommendation_node)
    graph.add_node("finalize_non_valid", finalize_non_valid_node)
    graph.add_node("finalize_no_change", finalize_no_change_node)
    graph.add_node("finalize_alert", finalize_alert_node)

    graph.add_edge(START, "data_analysis")
    graph.add_conditional_edges(
        "data_analysis",
        route_after_data_analysis,
        {
            "finalize_non_valid": "finalize_non_valid",
            "early_warning": "early_warning",
        },
    )
    graph.add_conditional_edges(
        "early_warning",
        route_after_early_warning,
        {
            "explanation": "explanation",
            "finalize_no_change": "finalize_no_change",
        },
    )
    graph.add_edge("explanation", "department_routing")
    graph.add_edge("department_routing", "support_recommendation")
    graph.add_edge("support_recommendation", "finalize_alert")
    graph.add_edge("finalize_non_valid", "finalize_alert")
    graph.add_edge("finalize_no_change", "finalize_alert")
    graph.add_edge("finalize_alert", END)

    return graph.compile()


def run_studentwell_workflow(
    student_data: dict[str, Any],
    *,
    thresholds: DetectionThresholds = DEFAULT_THRESHOLDS,
    anomaly_model: EngagementIsolationForest | None = None,
    use_llm: bool = True,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Execute the StudentWell AI pipeline for a single student record.

    This is the primary entrypoint intended for integration with a FastAPI backend.
    Returns a Pydantic-validated, JSON-serializable dictionary.
    """
    model = anomaly_model if anomaly_model is not None else _resolve_default_model(thresholds)
    compiled_graph = build_studentwell_graph(
        thresholds=thresholds,
        anomaly_model=model,
        use_llm=use_llm,
        llm_client=llm_client,
    )
    result_state = compiled_graph.invoke(
        {
            "student_data": student_data,
            "errors": [],
        }
        
    )
    
    return result_state["final_alert"]
