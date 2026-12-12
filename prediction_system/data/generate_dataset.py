"""Reproducible synthetic dataset generator for StudentWell AI.

Generates:
1. data/students.csv (1,000 clean synthetic student records, fixed seed=42)
2. data/test_edge_cases.csv (separate edge-case records with missing/invalid values)

IMPORTANT:
- All records are 100% synthetic and pseudonymous.
- No mental health, depression, anxiety, or clinical labels are generated.
- `support_request` represents a voluntary student request for support, NOT a diagnosis.
- `department` represents the student's academic branch, NOT one of the 12 routing departments.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ACADEMIC_DEPARTMENTS: tuple[str, ...] = (
    "Computer Science",
    "Mechanical Engineering",
    "Electrical Engineering",
    "Civil Engineering",
    "Business Administration",
    "Biotechnology",
    "Mathematics",
    "Physics",
)

PATTERN_COUNTS: dict[str, int] = {
    "normal_stable": 680,
    "attendance_decline": 60,
    "assignment_decline": 50,
    "marks_decline": 50,
    "multi_indicator_decline": 60,
    "voluntary_support_stable": 50,
    "unusual_pattern": 50,
}


def _clip_pct(values: np.ndarray) -> np.ndarray:
    """Clip numeric array to [0.0, 100.0] and round to 2 decimal places."""
    return np.round(np.clip(values, 0.0, 100.0), 2)


def _baseline_triplets(
    rng: np.random.Generator,
    n: int,
    min_att: float = 50.0,
    min_ass: float = 45.0,
    min_mrk: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate correlated baseline previous engagement percentages."""
    prev_att = np.clip(rng.normal(84.0, 8.0, size=n), min_att, 100.0)
    prev_ass = np.clip(
        0.55 * prev_att + 0.45 * rng.normal(80.0, 9.0, size=n), min_ass, 100.0
    )
    prev_mrk = np.clip(
        0.40 * prev_att + 0.35 * prev_ass + 0.25 * rng.normal(74.0, 10.0, size=n),
        min_mrk,
        100.0,
    )
    return _clip_pct(prev_att), _clip_pct(prev_ass), _clip_pct(prev_mrk)


def generate_synthetic_students(seed: int = 42) -> pd.DataFrame:
    """Generate 1,000 reproducible synthetic student records across 7 patterns."""
    rng = np.random.default_rng(seed)
    chunks: list[pd.DataFrame] = []

    # 1. Normal and stable engagement (680)
    n = PATTERN_COUNTS["normal_stable"]
    pa, pas, pm = _baseline_triplets(rng, n)
    ca = _clip_pct(pa + rng.normal(0.0, 3.8, size=n))
    cas = _clip_pct(pas + rng.normal(0.0, 4.5, size=n))
    cm = _clip_pct(pm + rng.normal(0.0, 4.0, size=n))
    sr = np.zeros(n, dtype=bool)
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": pa,
                "current_attendance": ca,
                "previous_assignments": pas,
                "current_assignments": cas,
                "previous_marks": pm,
                "current_marks": cm,
                "support_request": sr,
            }
        )
    )

    # 2. Significant attendance decline (60)
    n = PATTERN_COUNTS["attendance_decline"]
    pa, pas, pm = _baseline_triplets(rng, n, min_att=68.0)
    ca = _clip_pct(pa - rng.uniform(22.0, 45.0, size=n))
    cas = _clip_pct(pas + rng.normal(-2.0, 4.0, size=n))
    cm = _clip_pct(pm + rng.normal(-2.0, 4.0, size=n))
    sr = rng.random(n) < 0.15
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": pa,
                "current_attendance": ca,
                "previous_assignments": pas,
                "current_assignments": cas,
                "previous_marks": pm,
                "current_marks": cm,
                "support_request": sr,
            }
        )
    )

    # 3. Significant assignment completion decline (50)
    n = PATTERN_COUNTS["assignment_decline"]
    pa, pas, pm = _baseline_triplets(rng, n, min_ass=68.0)
    ca = _clip_pct(pa + rng.normal(-1.5, 4.0, size=n))
    cas = _clip_pct(pas - rng.uniform(27.0, 50.0, size=n))
    cm = _clip_pct(pm + rng.normal(-2.0, 4.0, size=n))
    sr = rng.random(n) < 0.15
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": pa,
                "current_attendance": ca,
                "previous_assignments": pas,
                "current_assignments": cas,
                "previous_marks": pm,
                "current_marks": cm,
                "support_request": sr,
            }
        )
    )

    # 4. Significant marks decline (50)
    n = PATTERN_COUNTS["marks_decline"]
    pa, pas, pm = _baseline_triplets(rng, n, min_mrk=62.0)
    ca = _clip_pct(pa + rng.normal(-1.5, 4.0, size=n))
    cas = _clip_pct(pas + rng.normal(-2.0, 4.5, size=n))
    cm = _clip_pct(pm - rng.uniform(17.0, 35.0, size=n))
    sr = rng.random(n) < 0.15
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": pa,
                "current_attendance": ca,
                "previous_assignments": pas,
                "current_assignments": cas,
                "previous_marks": pm,
                "current_marks": cm,
                "support_request": sr,
            }
        )
    )

    # 5. Declines across multiple indicators (60)
    n = PATTERN_COUNTS["multi_indicator_decline"]
    pa, pas, pm = _baseline_triplets(rng, n, min_att=70.0, min_ass=70.0, min_mrk=65.0)
    ca = _clip_pct(pa - rng.uniform(22.0, 42.0, size=n))
    cas = _clip_pct(pas - rng.uniform(27.0, 48.0, size=n))
    cm = _clip_pct(pm - rng.uniform(17.0, 35.0, size=n))
    sr = rng.random(n) < 0.25
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": pa,
                "current_attendance": ca,
                "previous_assignments": pas,
                "current_assignments": cas,
                "previous_marks": pm,
                "current_marks": cm,
                "support_request": sr,
            }
        )
    )

    # 6. Voluntary support requests without academic declines (50)
    n = PATTERN_COUNTS["voluntary_support_stable"]
    pa, pas, pm = _baseline_triplets(rng, n)
    ca = _clip_pct(pa + rng.normal(0.5, 3.5, size=n))
    cas = _clip_pct(pas + rng.normal(0.5, 4.0, size=n))
    cm = _clip_pct(pm + rng.normal(0.5, 3.5, size=n))
    sr = np.ones(n, dtype=bool)
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": pa,
                "current_attendance": ca,
                "previous_assignments": pas,
                "current_assignments": cas,
                "previous_marks": pm,
                "current_marks": cm,
                "support_request": sr,
            }
        )
    )

    # 7. Unusual combinations of engagement indicators (50)
    # Mix of sharp positive/negative divergences that stand out structurally
    # without necessarily crossing every static decline rule.
    n = PATTERN_COUNTS["unusual_pattern"]
    half = n // 2
    # Half A: Low attendance baseline (~35-48) yet near-perfect marks (~92-99) and assignment jump
    pa_a = _clip_pct(rng.uniform(30.0, 46.0, size=half))
    ca_a = _clip_pct(pa_a + rng.uniform(-5.0, 5.0, size=half))
    pas_a = _clip_pct(rng.uniform(45.0, 60.0, size=half))
    cas_a = _clip_pct(pas_a + rng.uniform(30.0, 40.0, size=half))
    pm_a = _clip_pct(rng.uniform(86.0, 96.0, size=half))
    cm_a = _clip_pct(pm_a + rng.uniform(-3.0, 3.0, size=half))

    # Half B: Attendance jumps sharply (+20..30) while marks dip moderately (-10..-14, below 15 rule)
    # and assignments stay extremely low (~15-30)
    rem = n - half
    pa_b = _clip_pct(rng.uniform(55.0, 68.0, size=rem))
    ca_b = _clip_pct(pa_b + rng.uniform(22.0, 32.0, size=rem))
    pas_b = _clip_pct(rng.uniform(22.0, 36.0, size=rem))
    cas_b = _clip_pct(pas_b + rng.uniform(-8.0, 2.0, size=rem))
    pm_b = _clip_pct(rng.uniform(75.0, 88.0, size=rem))
    cm_b = _clip_pct(pm_b - rng.uniform(10.0, 14.0, size=rem))

    sr = rng.random(n) < 0.10
    chunks.append(
        pd.DataFrame(
            {
                "previous_attendance": np.concatenate([pa_a, pa_b]),
                "current_attendance": np.concatenate([ca_a, ca_b]),
                "previous_assignments": np.concatenate([pas_a, pas_b]),
                "current_assignments": np.concatenate([cas_a, cas_b]),
                "previous_marks": np.concatenate([pm_a, pm_b]),
                "current_marks": np.concatenate([cm_a, cm_b]),
                "support_request": sr,
            }
        )
    )

    combined = pd.concat(chunks, ignore_index=True)

    # Shuffle deterministically so engagement patterns are distributed across student IDs
    shuffled_idx = rng.permutation(len(combined))
    combined = combined.iloc[shuffled_idx].reset_index(drop=True)

    # Assign pseudonymous IDs and academic departments
    combined.insert(
        0,
        "student_id",
        [f"STU{i:04d}" for i in range(1, len(combined) + 1)],
    )
    combined.insert(
        1,
        "department",
        rng.choice(ACADEMIC_DEPARTMENTS, size=len(combined)),
    )

    return combined


def generate_edge_case_records() -> pd.DataFrame:
    """Create separate edge-case test records for missing and invalid values."""
    return pd.DataFrame(
        [
            {
                "student_id": "TEST_MISSING_ATT",
                "department": "Computer Science",
                "previous_attendance": 90.0,
                "current_attendance": np.nan,
                "previous_assignments": 85.0,
                "current_assignments": 82.0,
                "previous_marks": 78.0,
                "current_marks": 76.0,
                "support_request": False,
            },
            {
                "student_id": "TEST_INVALID_HIGH_PCT",
                "department": "Mathematics",
                "previous_attendance": 90.0,
                "current_attendance": 108.5,
                "previous_assignments": 85.0,
                "current_assignments": 82.0,
                "previous_marks": 78.0,
                "current_marks": 76.0,
                "support_request": False,
            },
            {
                "student_id": "TEST_INVALID_NEG_PCT",
                "department": "Physics",
                "previous_attendance": 88.0,
                "current_attendance": 85.0,
                "previous_assignments": -5.0,
                "current_assignments": 80.0,
                "previous_marks": 75.0,
                "current_marks": 72.0,
                "support_request": False,
            },
            {
                "student_id": "TEST_ALL_MISSING",
                "department": "Unknown Branch",
                "previous_attendance": np.nan,
                "current_attendance": np.nan,
                "previous_assignments": np.nan,
                "current_assignments": np.nan,
                "previous_marks": np.nan,
                "current_marks": np.nan,
                "support_request": False,
            },
        ]
    )


def validate_and_report(csv_path: Path, seed: int = 42) -> None:
    """Validate generated synthetic dataset and print the 9 required checks."""
    df = pd.read_csv(csv_path)
    pct_cols = [
        "previous_attendance",
        "current_attendance",
        "previous_assignments",
        "current_assignments",
        "previous_marks",
        "current_marks",
    ]

    print("=== SYNTHETIC DATASET VALIDATION REPORT (DEMONSTRATION DATA) ===")
    print(f"1. Dataset shape: {df.shape}")
    print(f"2. Column names: {list(df.columns)}")
    print("3. Data types:")
    print(df.dtypes.to_string())
    print("4. Missing value counts:")
    print(df.isna().sum().to_string())
    print(f"5. Unique academic departments ({df['department'].nunique()}):")
    print(df["department"].value_counts().to_string())
    print("6. support_request distribution:")
    print(df["support_request"].value_counts().to_string())
    print("7. Sample records (first 5):")
    print(df.head(5).to_string(index=False))

    # 8. Verify all percentage values are in [0, 100]
    out_of_range = {}
    for col in pct_cols:
        bad = df[(df[col] < 0.0) | (df[col] > 100.0) | (df[col].isna())]
        if not bad.empty:
            out_of_range[col] = len(bad)
    print(f"8. Percentage range check [0, 100]: {'PASS (0 violations)' if not out_of_range else f'FAIL: {out_of_range}'}")

    # 9. Verify reproducibility
    df_recheck = generate_synthetic_students(seed=seed)
    reproducible = df.equals(df_recheck)
    print(f"9. Reproducibility check (seed={seed}): {'PASS' if reproducible else 'FAIL'}")


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    students_path = data_dir / "students.csv"
    edge_cases_path = data_dir / "test_edge_cases.csv"

    students_df = generate_synthetic_students(seed=42)
    students_df.to_csv(students_path, index=False)

    edge_df = generate_edge_case_records()
    edge_df.to_csv(edge_cases_path, index=False)

    print(f"Generated {len(students_df)} synthetic records -> {students_path}")
    print(f"Generated {len(edge_df)} edge-case test records -> {edge_cases_path}\n")
    validate_and_report(students_path, seed=42)


if __name__ == "__main__":
    sys.exit(main())
