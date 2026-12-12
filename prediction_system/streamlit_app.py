"""Streamlit frontend for StudentWell AI – University Student Early Warning & Support System.

Provides authorized university staff with:
1. Single-student engagement evaluation (manual entry or quick presets).
2. Batch CSV upload & cohort screening.
3. Transparent rule + Isolation Forest detection breakdown.
4. 12-department routing review and manual staff reassignment.
5. Human-in-the-loop draft message review (never sent automatically).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config.department_mapping import APPROVED_ROUTING_DEPARTMENTS
from config.thresholds import DEFAULT_THRESHOLDS, DetectionThresholds
from data.generate_dataset import ACADEMIC_DEPARTMENTS
from graph.workflow import run_studentwell_workflow
from models.isolation_forest import (
    DEFAULT_MODEL_PATH,
    EngagementIsolationForest,
    get_or_train_model,
)
from routing.department_router import apply_manual_reassignment
from utils.validators import REQUIRED_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "students.csv"

PRESETS: dict[str, dict[str, Any]] = {
    "Multi-indicator decline": {
        "student_id": "STU_DEMO_01",
        "department": "Mechanical Engineering",
        "previous_attendance": 92.0,
        "current_attendance": 58.0,
        "previous_assignments": 88.0,
        "current_assignments": 45.0,
        "previous_marks": 82.0,
        "current_marks": 63.0,
        "support_request": False,
        "support_context": "",
    },
    "Voluntary support + LMS issue": {
        "student_id": "STU_DEMO_02",
        "department": "Computer Science",
        "previous_attendance": 88.0,
        "current_attendance": 86.0,
        "previous_assignments": 85.0,
        "current_assignments": 83.0,
        "previous_marks": 79.0,
        "current_marks": 78.0,
        "support_request": True,
        "support_context": "Unable to access LMS portal for assignment upload",
    },
    "Normal stable engagement": {
        "student_id": "STU_DEMO_03",
        "department": "Mathematics",
        "previous_attendance": 87.0,
        "current_attendance": 89.0,
        "previous_assignments": 84.0,
        "current_assignments": 85.0,
        "previous_marks": 80.0,
        "current_marks": 82.0,
        "support_request": False,
        "support_context": "",
    },
    "Unusual engagement pattern": {
        "student_id": "STU_DEMO_04",
        "department": "Physics",
        "previous_attendance": 36.0,
        "current_attendance": 35.0,
        "previous_assignments": 45.0,
        "current_assignments": 92.0,
        "previous_marks": 96.0,
        "current_marks": 97.0,
        "support_request": False,
        "support_context": "",
    },
}


st.set_page_config(
    page_title="StudentWell AI – Early Warning Dashboard",
    page_icon=":material/school:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Isolation Forest reference model...")
def load_reference_model() -> EngagementIsolationForest | None:
    """Load persisted Isolation Forest model or train from synthetic cohort CSV."""
    try:
        return get_or_train_model(
            model_path=DEFAULT_MODEL_PATH,
            reference_csv_path=SAMPLE_CSV_PATH,
            thresholds=DEFAULT_THRESHOLDS,
            retrain=False,
        )
    except Exception:
        return None


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "form_values": dict(PRESETS["Multi-indicator decline"]),
        "latest_alert": None,
        "approved_draft_id": None,
        "batch_results": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset_name: str) -> None:
    st.session_state["form_values"] = dict(PRESETS[preset_name])


def _render_status_banner(status: str) -> None:
    if status == "Pending human review":
        st.warning(
            "Observable engagement changes or a voluntary support request require authorized staff review.",
            title="Pending human review",
            icon=":material/rate_review:",
        )
    elif status == "No significant change detected":
        st.success(
            "No threshold declines, statistical anomalies, or support requests were detected.",
            title="No significant change detected",
            icon=":material/check_circle:",
        )
    elif status == "Insufficient data":
        st.info(
            "One or more academic engagement fields are missing; partial metrics are shown below.",
            title="Insufficient data",
            icon=":material/info:",
        )
    else:
        st.error(
            "Input validation failed. Review the error details below and correct the record.",
            title="Processing error",
            icon=":material/error:",
        )


def _render_alert_details(alert: dict[str, Any], key_prefix: str = "single") -> None:
    status = alert.get("status", "Processing error")
    _render_status_banner(status)

    if alert.get("errors"):
        st.error("; ".join(alert["errors"]), title="Validation errors")

    # KPI row
    measurements = alert.get("measurements", {})
    col_att, col_ass, col_mrk = st.columns(3)
    kpi_specs = (
        (col_att, "Attendance", measurements.get("attendance", {})),
        (col_ass, "Assignments", measurements.get("assignments", {})),
        (col_mrk, "Marks", measurements.get("marks", {})),
    )
    for col, label, metric in kpi_specs:
        curr = metric.get("current")
        prev = metric.get("previous")
        drop = metric.get("drop")
        value_str = f"{curr:.1f}%" if curr is not None else "Missing"
        if drop is not None and prev is not None:
            # Negative change means decline relative to previous
            delta_val = round(-drop, 1)
            delta_str = f"{delta_val:+.1f} pp (prev {prev:.1f}%)"
        else:
            delta_str = None
        col.metric(
            label=label,
            value=value_str,
            delta=delta_str,
            border=True,
            height="stretch",
        )

    # Explanation & Detection row
    left_col, right_col = st.columns(2)
    detection = alert.get("detection", {})
    explanation = alert.get("explanation", {})

    with left_col:
        with st.container(border=True):
            st.subheader("Detection evidence", anchor=False)
            st.markdown(
                f"- **Outcome category:** `{detection.get('outcome_category')}`\n"
                f"- **Rule triggered:** `{detection.get('rule_triggered')}`\n"
                f"- **Triggered rules:** {', '.join(detection.get('triggered_rules', [])) or 'None'}\n"
                f"- **Isolation Forest anomaly:** `{detection.get('anomaly_detected')}` "
                f"(score: `{detection.get('anomaly_score')}`)\n"
                f"- **Voluntary support request:** `{detection.get('support_request')}`"
            )
            rule_evidence = detection.get("rule_evidence", {})
            if rule_evidence:
                for rule_name, desc in rule_evidence.items():
                    st.caption(f"{rule_name}: {desc}")
            st.caption(detection.get("anomaly_note", ""))

    with right_col:
        with st.container(border=True):
            st.subheader("Explanation", anchor=False)
            st.write(explanation.get("text", ""))
            st.caption(
                f"Generation method: {explanation.get('generation_method')} "
                + (
                    f"| Model: {explanation.get('model_used')}"
                    if explanation.get("model_used")
                    else ""
                )
            )

    # Routing & Support row
    route_col, support_col = st.columns(2)
    routing = alert.get("routing", {})
    support = alert.get("support", {})

    with route_col:
        with st.container(border=True):
            st.subheader("12-department routing recommendation", anchor=False)
            rec_depts = routing.get("recommended_departments", [])
            st.markdown(
                f"- **Recommended department(s):** {', '.join(rec_depts) if rec_depts else 'None assigned yet'}\n"
                f"- **Manual review required:** `{routing.get('manual_review_required')}`"
            )
            st.write(routing.get("routing_reason", ""))

            st.divider()
            st.markdown("**Manual staff assignment / override**")
            selected_depts = st.multiselect(
                "Assign university support department(s)",
                options=list(APPROVED_ROUTING_DEPARTMENTS),
                default=rec_depts,
                key=f"{key_prefix}_reassign_depts",
            )
            staff_reason = st.text_input(
                "Staff routing note",
                placeholder="Reason for manual department assignment",
                key=f"{key_prefix}_reassign_reason",
            )
            if st.button(
                "Apply manual reassignment",
                icon=":material/alt_route:",
                key=f"{key_prefix}_reassign_btn",
                width="content",
            ):
                if not selected_depts:
                    st.warning("Select at least one approved department.")
                elif not staff_reason.strip():
                    st.warning("Enter a brief staff note before reassigning.")
                else:
                    updated_routing = apply_manual_reassignment(
                        routing,
                        selected_depts,
                        staff_reason,
                    )
                    alert["routing"] = updated_routing
                    st.success(
                        f"Reassigned to: {', '.join(updated_routing['recommended_departments'])}",
                        icon=":material/check:",
                    )

    with support_col:
        with st.container(border=True):
            st.subheader("Support recommendation (human approval)", anchor=False)
            st.markdown(f"**Recommended action:** {support.get('recommended_action', '')}")
            draft_msg = st.text_area(
                "Draft outreach message (never sent automatically)",
                value=support.get("draft_message", ""),
                height=130,
                key=f"{key_prefix}_draft_msg",
            )
            resources = support.get("suggested_resources", [])
            if resources:
                st.markdown("**Suggested resources:**")
                for res in resources:
                    st.caption(f"• {res}")

            if draft_msg.strip():
                if st.button(
                    "Approve draft for staff dispatch",
                    type="primary",
                    icon=":material/verified_user:",
                    key=f"{key_prefix}_approve_btn",
                    width="content",
                ):
                    st.session_state["approved_draft_id"] = alert.get("student_id")
                    st.success(
                        f"Draft approved by staff for {alert.get('student_id')} (ready for backend dispatch).",
                        icon=":material/check_circle:",
                    )

    # JSON export
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.download_button(
            label="Download alert JSON",
            data=json.dumps(alert, indent=2),
            file_name=f"{alert.get('student_id', 'student')}_alert.json",
            mime="application/json",
            icon=":material/download:",
            width="content",
            key=f"{key_prefix}_download",
        )


def main_ui() -> None:
    _init_session_state()
    model = load_reference_model()

    st.title("StudentWell AI – Early Warning & Support System")
    st.caption(
        "Observable academic engagement monitoring with explainable rules, Isolation Forest anomaly detection, and human-in-the-loop 12-department routing."
    )
    st.info(
        "This tool detects observable changes in attendance, assignments, and marks. "
        "It does NOT diagnose mental health conditions, infer psychological risk, or send student messages automatically.",
        title="Responsible AI & human oversight notice",
        icon=":material/policy:",
    )

    with st.sidebar:
        st.header("Detection settings", anchor=False)
        att_thresh = st.slider(
            "Attendance decline threshold (pp)",
            min_value=5.0,
            max_value=50.0,
            value=float(DEFAULT_THRESHOLDS.attendance_decline),
            step=1.0,
        )
        ass_thresh = st.slider(
            "Assignment decline threshold (pp)",
            min_value=5.0,
            max_value=50.0,
            value=float(DEFAULT_THRESHOLDS.assignment_decline),
            step=1.0,
        )
        mrk_thresh = st.slider(
            "Marks decline threshold (pp)",
            min_value=5.0,
            max_value=50.0,
            value=float(DEFAULT_THRESHOLDS.marks_decline),
            step=1.0,
        )
        use_llm = st.toggle(
            "Use Groq LLM explanation (when GROQ_API_KEY is set)",
            value=True,
        )
        if model is not None and model.is_fitted:
            st.caption(
                f"Isolation Forest active ({model.training_sample_count} reference records)."
            )
        else:
            st.warning("Isolation Forest model unavailable; running rule engine only.")

    thresholds = DetectionThresholds(
        attendance_decline=att_thresh,
        assignment_decline=ass_thresh,
        marks_decline=mrk_thresh,
    )

    mode = st.segmented_control(
        "Evaluation mode",
        options=["Single student", "Batch CSV upload"],
        default="Single student",
    )

    if mode == "Single student":
        st.markdown("**Quick demo presets**")
        with st.container(horizontal=True):
            for preset_name in PRESETS:
                st.button(
                    preset_name,
                    on_click=_apply_preset,
                    args=(preset_name,),
                    width="content",
                )

        fv = st.session_state["form_values"]
        with st.form("single_student_form"):
            c1, c2, c3 = st.columns(3)
            student_id = c1.text_input("Student ID (pseudonymous)", value=fv["student_id"])
            dept_options = list(ACADEMIC_DEPARTMENTS) + ["Other / Unspecified"]
            default_dept_idx = (
                dept_options.index(fv["department"])
                if fv["department"] in dept_options
                else 0
            )
            department = c2.selectbox(
                "Academic department (branch)",
                options=dept_options,
                index=default_dept_idx,
            )
            support_request = c3.checkbox(
                "Voluntary support request submitted",
                value=bool(fv["support_request"]),
            )

            m1, m2, m3 = st.columns(3)
            prev_att = m1.number_input(
                "Previous attendance (%)", 0.0, 100.0, float(fv["previous_attendance"]), 1.0
            )
            curr_att = m1.number_input(
                "Current attendance (%)", 0.0, 100.0, float(fv["current_attendance"]), 1.0
            )
            prev_ass = m2.number_input(
                "Previous assignments (%)", 0.0, 100.0, float(fv["previous_assignments"]), 1.0
            )
            curr_ass = m2.number_input(
                "Current assignments (%)", 0.0, 100.0, float(fv["current_assignments"]), 1.0
            )
            prev_mrk = m3.number_input(
                "Previous marks (%)", 0.0, 100.0, float(fv["previous_marks"]), 1.0
            )
            curr_mrk = m3.number_input(
                "Current marks (%)", 0.0, 100.0, float(fv["current_marks"]), 1.0
            )

            support_context = st.text_input(
                "Optional support request context (e.g. LMS login issue, scholarship, exam timetable, counselling)",
                value=fv.get("support_context", ""),
            )

            submitted = st.form_submit_button(
                "Evaluate student engagement",
                type="primary",
                icon=":material/analytics:",
            )

        if submitted:
            payload = {
                "student_id": student_id,
                "department": department,
                "previous_attendance": prev_att,
                "current_attendance": curr_att,
                "previous_assignments": prev_ass,
                "current_assignments": curr_ass,
                "previous_marks": prev_mrk,
                "current_marks": curr_mrk,
                "support_request": support_request,
                "support_context": support_context.strip() or None,
            }
            st.session_state["form_values"] = {**payload, "support_context": support_context}
            st.session_state["latest_alert"] = run_studentwell_workflow(
                payload,
                thresholds=thresholds,
                anomaly_model=model,
                use_llm=use_llm,
            )

        if st.session_state["latest_alert"] is not None:
            st.divider()
            _render_alert_details(st.session_state["latest_alert"], key_prefix="single")

    else:
        st.markdown(
            f"Upload a CSV containing the 9 required columns: `{', '.join(REQUIRED_COLUMNS)}`."
        )
        col_up, col_sample = st.columns([3, 1], vertical_alignment="bottom")
        uploaded_file = col_up.file_uploader(
            "Upload student CSV",
            type=["csv"],
        )
        load_sample = col_sample.button(
            "Run synthetic sample (20 rows)",
            icon=":material/dataset:",
            width="stretch",
        )

        df_input: pd.DataFrame | None = None
        if uploaded_file is not None:
            df_input = pd.read_csv(uploaded_file)
        elif load_sample and SAMPLE_CSV_PATH.exists():
            df_input = pd.read_csv(SAMPLE_CSV_PATH).head(20)

        if df_input is not None:
            missing_cols = [c for c in REQUIRED_COLUMNS if c not in df_input.columns]
            if missing_cols:
                st.error(
                    f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}",
                    title="Invalid CSV schema",
                )
            else:
                results = [
                    run_studentwell_workflow(
                        row.to_dict(),
                        thresholds=thresholds,
                        anomaly_model=model,
                        use_llm=use_llm,
                    )
                    for _, row in df_input.iterrows()
                ]
                st.session_state["batch_results"] = results

        batch_results: list[dict[str, Any]] = st.session_state.get("batch_results", [])
        if batch_results:
            summary_rows = []
            for r in batch_results:
                det = r.get("detection", {})
                rte = r.get("routing", {})
                summary_rows.append(
                    {
                        "student_id": r.get("student_id"),
                        "academic_department": r.get("academic_department"),
                        "status": r.get("status"),
                        "outcome": det.get("outcome_category"),
                        "triggered_rules": ", ".join(det.get("triggered_rules", [])),
                        "anomaly_detected": det.get("anomaly_detected"),
                        "support_request": det.get("support_request"),
                        "recommended_departments": ", ".join(
                            rte.get("recommended_departments", [])
                        ),
                        "manual_review_required": rte.get("manual_review_required"),
                    }
                )
            summary_df = pd.DataFrame(summary_rows)
            pending_cnt = int((summary_df["status"] == "Pending human review").sum())
            normal_cnt = int(
                (summary_df["status"] == "No significant change detected").sum()
            )
            issue_cnt = len(summary_df) - pending_cnt - normal_cnt

            k1, k2, k3 = st.columns(3)
            k1.metric("Students evaluated", len(summary_df), border=True, height="stretch")
            k2.metric("Pending human review", pending_cnt, border=True, height="stretch")
            k3.metric("Insufficient / error", issue_cnt, border=True, height="stretch")

            st.dataframe(
                summary_df,
                hide_index=True,
                alt="Batch early warning evaluation summary",
            )

            selected_id = st.selectbox(
                "Inspect student alert details",
                options=[r["student_id"] for r in batch_results],
            )
            chosen_alert = next(
                r for r in batch_results if r["student_id"] == selected_id
            )
            st.divider()
            _render_alert_details(chosen_alert, key_prefix=f"batch_{selected_id}")


main_ui()
