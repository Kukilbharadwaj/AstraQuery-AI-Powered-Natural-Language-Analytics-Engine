"""Result anomaly detection.

Validates SQL query results before they reach the Analysis Agent.
Detects empty results, suspiciously large result sets, all-NULL
columns, and other data quality issues.
"""

import pandas as pd


class ResultValidation:
    """Container for result validation findings."""

    __slots__ = ("is_valid", "severity", "warnings", "info_context")

    SEVERITY_OK = "OK"
    SEVERITY_INFO = "INFO"
    SEVERITY_WARNING = "WARNING"
    SEVERITY_ERROR = "ERROR"

    def __init__(self):
        self.is_valid = True
        self.severity = self.SEVERITY_OK
        self.warnings: list[str] = []
        self.info_context: str = ""

    def add_warning(self, message: str, severity: str = "WARNING") -> None:
        self.warnings.append(message)
        priority = {self.SEVERITY_OK: 0, self.SEVERITY_INFO: 1, self.SEVERITY_WARNING: 2, self.SEVERITY_ERROR: 3}
        if priority.get(severity, 0) > priority.get(self.severity, 0):
            self.severity = severity

    def to_context_string(self) -> str:
        """Return a human-readable context string for the Analysis Agent."""
        if not self.warnings:
            return "Result validation: all checks passed."
        lines = [f"Result validation ({self.severity}):"]
        for w in self.warnings:
            lines.append(f"  - {w}")
        return "\n".join(lines)


MAX_SAFE_ROW_COUNT = 10_000


def validate_query_results(
    df: pd.DataFrame | None,
    user_query: str,
    sql_query: str,
) -> ResultValidation:
    """Validate SQL query results before analysis.

    Returns a ``ResultValidation`` with collected warnings and overall
    severity.
    """
    validation = ResultValidation()

    # --- Empty / None results ---
    if df is None:
        validation.is_valid = False
        validation.add_warning("Query returned no results (None DataFrame).", ResultValidation.SEVERITY_ERROR)
        validation.info_context = "No data was returned for this query. The query may reference non-existent values or filters may be too restrictive."
        return validation

    if df.empty:
        validation.is_valid = False
        validation.add_warning("Query returned zero rows.", ResultValidation.SEVERITY_WARNING)
        validation.info_context = "The query executed successfully but returned zero matching rows. Try broadening the filters or checking column value ranges."
        return validation

    row_count = len(df)
    col_count = len(df.columns)

    # --- Excessive row count ---
    if row_count > MAX_SAFE_ROW_COUNT:
        validation.add_warning(
            f"Large result set ({row_count:,} rows). Analysis will use a sample.",
            ResultValidation.SEVERITY_WARNING,
        )

    # --- Single row / single column checks ---
    if row_count == 1 and col_count == 1:
        validation.add_warning(
            "Result is a single scalar value. Analysis context may be limited.",
            ResultValidation.SEVERITY_INFO,
        )

    # --- All-NULL columns ---
    all_null_cols = [col for col in df.columns if df[col].isna().all()]
    if all_null_cols:
        validation.add_warning(
            f"Columns with all NULL values: {', '.join(all_null_cols)}. These add no analytical value.",
            ResultValidation.SEVERITY_WARNING,
        )

    # --- High NULL percentage ---
    for col in df.columns:
        null_pct = df[col].isna().sum() / row_count * 100
        if 50 <= null_pct < 100:
            validation.add_warning(
                f"Column '{col}' has {null_pct:.0f}% NULL values.",
                ResultValidation.SEVERITY_INFO,
            )

    # --- Constant columns (all same value) ---
    for col in df.columns:
        non_null = df[col].dropna()
        if len(non_null) > 0 and non_null.nunique() == 1:
            validation.add_warning(
                f"Column '{col}' has only one unique value: {non_null.iloc[0]}.",
                ResultValidation.SEVERITY_INFO,
            )

    # --- Numeric outlier check (simple z-score) ---
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    for col in numeric_cols[:5]:  # Check first 5 numeric columns
        series = df[col].dropna()
        if len(series) < 4:
            continue
        mean = series.mean()
        std = series.std()
        if std > 0:
            z_scores = ((series - mean) / std).abs()
            extreme_count = int((z_scores > 4).sum())
            if extreme_count > 0:
                validation.add_warning(
                    f"Column '{col}' has {extreme_count} extreme outlier(s) (|z| > 4).",
                    ResultValidation.SEVERITY_INFO,
                )

    # --- Build summary context ---
    context_lines = []
    if validation.warnings:
        context_lines.append(validation.to_context_string())
    context_lines.append(f"Result dimensions: {row_count} rows × {col_count} columns.")
    if numeric_cols:
        context_lines.append(f"Numeric columns: {', '.join(numeric_cols[:10])}.")
    validation.info_context = "\n".join(context_lines)

    return validation
