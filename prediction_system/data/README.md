# Synthetic Dataset Documentation

## Purpose
`students.csv` contains **1,000 synthetic student academic engagement records** created strictly for developing, testing, and demonstrating the **StudentWell AI** pipeline.

> **Important:** All results produced using this dataset are **demonstration results**, not real-world empirical validation. No real student records are used, and no mental health, depression, anxiety, or clinical wellbeing labels exist in this data.

## Generation Method
Generated deterministically via `data/generate_dataset.py` using NumPy (`np.random.default_rng(seed=42)`).

### Columns
- `student_id`: Pseudonymous identifier (`STU0001`–`STU1000`)
- `department`: Student's academic branch (8 university branches; distinct from the 12 support routing departments)
- `previous_attendance`, `current_attendance`: Percentages in `[0, 100]`
- `previous_assignments`, `current_assignments`: Percentages in `[0, 100]`
- `previous_marks`, `current_marks`: Percentages in `[0, 100]`
- `support_request`: Boolean indicating a voluntary student support request

### Synthetic Cohort Composition (1,000 records)
1. **Normal & stable engagement** (680): Minor fluctuations around baseline values.
2. **Significant attendance decline** (60): 22–45 percentage-point drop in attendance.
3. **Significant assignment decline** (50): 27–50 percentage-point drop in assignment completion.
4. **Significant marks decline** (50): 17–35 percentage-point drop in marks.
5. **Multi-indicator decline** (60): Declines across attendance, assignments, and marks.
6. **Voluntary support request without academic decline** (50): Stable metrics with `support_request=True`.
7. **Unusual engagement combinations** (50): Structurally unusual combinations (e.g., low attendance with very high marks, or sharp attendance rise alongside low assignment completion and moderate marks dip).

### Edge-Case Test File
`test_edge_cases.csv` stores 4 separate invalid/incomplete records (missing attendance, >100% percentage, negative percentage, and all-missing indicators) for validation testing without polluting `students.csv`.
