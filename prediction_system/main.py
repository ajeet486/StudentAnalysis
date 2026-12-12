"""Demonstration runner for StudentWell AI.

Trains/loads the Isolation Forest model on the synthetic reference cohort
(using an 80/20 split to avoid evaluating on training rows) and runs the
LangGraph pipeline on representative synthetic test cases.
"""


from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from agents.data_analysis import load_and_validate_dataset
from config.thresholds import DEFAULT_THRESHOLDS
from graph.workflow import run_studentwell_workflow
from models.isolation_forest import DEFAULT_MODEL_PATH, EngagementIsolationForest


def main() -> None:
    project_root = Path(__file__).resolve().parent
    csv_path = project_root / "data" / "students.csv"
    edge_path = project_root / "data" / "test_edge_cases.csv"

    df, summary = load_and_validate_dataset(csv_path)
    print("=== StudentWell AI Demonstration (Synthetic Cohort) ===")
    print(f"Loaded {summary['row_count']} records | Duplicates: {summary['has_duplicates']}")

    # Avoid data leakage: train Isolation Forest on 80% reference split, evaluate on held-out 20%
    train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42)
    model = EngagementIsolationForest(thresholds=DEFAULT_THRESHOLDS).fit(train_df)
    model.save(DEFAULT_MODEL_PATH)
    print(
        f"Trained Isolation Forest on {model.training_sample_count} reference records "
        f"-> saved to {DEFAULT_MODEL_PATH}"
    )

    # Pick representative held-out synthetic cases
    eval_work = eval_df.copy()
    eval_work["att_drop"] = eval_work["previous_attendance"] - eval_work["current_attendance"]
    eval_work["ass_drop"] = eval_work["previous_assignments"] - eval_work["current_assignments"]
    eval_work["mrk_drop"] = eval_work["previous_marks"] - eval_work["current_marks"]

    samples: list[tuple[str, dict]] = []

    normal = eval_work[
        (eval_work["att_drop"] < 10)
        & (eval_work["ass_drop"] < 10)
        & (eval_work["mrk_drop"] < 10)
        & (~eval_work["support_request"])
    ].head(1)
    if not normal.empty:
        samples.append(("Normal Engagement", normal.iloc[0].to_dict()))

    multi = eval_work[
        (eval_work["att_drop"] >= 20)
        & (eval_work["ass_drop"] >= 25)
        & (eval_work["mrk_drop"] >= 15)
    ].head(1)
    if not multi.empty:
        samples.append(("Multi-Indicator Decline", multi.iloc[0].to_dict()))

    voluntary = eval_work[
        (eval_work["att_drop"] < 10)
        & (eval_work["ass_drop"] < 10)
        & (eval_work["mrk_drop"] < 10)
        & (eval_work["support_request"])
    ].head(1)
    if not voluntary.empty:
        samples.append(("Voluntary Support Without Decline", voluntary.iloc[0].to_dict()))

    if edge_path.exists():
        edge_df = pd.read_csv(edge_path)
        samples.append(("Missing Attendance Edge Case", edge_df.iloc[0].to_dict()))
        samples.append(("Invalid Percentage Edge Case", edge_df.iloc[1].to_dict()))

    for label, record in samples:
        print(f"\n--- Sample Case: {label} ---")
        result = run_studentwell_workflow(record, anomaly_model=model)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
