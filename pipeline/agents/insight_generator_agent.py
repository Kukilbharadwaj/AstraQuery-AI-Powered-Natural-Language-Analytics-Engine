"""Insight Generator Agent.

Analyzes SQL query results and produces clear, data-grounded
analytical insights.  Enforces strict rules against outputting SQL
or fabricating data points.
"""

import re

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm, invoke_llm
from pipeline.config import LLM_ANALYSIS_TEMPERATURE, LLM_ANALYSIS_MAX_TOKENS
from pipeline.pipeline_logger import get_pipeline_logger

logger = get_pipeline_logger("insight_generator")


STRICT_ANALYSIS_OUTPUT_RULES = """ABSOLUTE OUTPUT RULES (violations are unacceptable):
1. NEVER output SQL queries, code blocks, or query suggestions.
2. NEVER suggest "you could run this query" or similar.
3. Use ONLY the provided query results and statistics — do NOT fabricate numbers.
4. If requested data is missing from results, state that clearly.
5. Output ONLY plain analytical text in structured sections.
6. Cite specific values with their column names (e.g., "average BMI = 27.3").
7. When comparing groups, state the difference and percentage change.
"""


def _contains_sql_like_text(text: str) -> bool:
    """Detect if text contains SQL-like statements."""
    if not text:
        return False
    sql_markers = [
        r"(?im)^\s*SELECT\b.*\bFROM\b",
        r"(?im)^\s*WITH\b.*\bAS\s*\(",
        r"(?im)^\s*INSERT\b",
        r"(?im)^\s*UPDATE\b",
        r"(?im)```sql",
    ]
    return any(re.search(pat, text) for pat in sql_markers)


def _strip_sql_like_lines(text: str) -> str:
    """Remove SQL statements and code blocks from LLM output."""
    if not text:
        return text

    # Remove code blocks entirely
    cleaned = re.sub(r"(?is)```.*?```", "", text)

    lines = cleaned.splitlines()
    out = []
    sql_line = re.compile(
        r"(?i)^\s*(SELECT|WITH|FROM|JOIN|WHERE|GROUP\s+BY|ORDER\s+BY|HAVING|UNION|LIMIT|INSERT|UPDATE|DELETE)\b"
    )
    suggestion_line = re.compile(
        r"(?i)(you\s+(?:can|could|might|should)\s+(?:run|try|use|execute|write).*(?:query|sql|select))"
    )

    for line in lines:
        if sql_line.search(line):
            continue
        if suggestion_line.search(line):
            continue
        out.append(line)

    return "\n".join(out).strip()


def _build_fallback_analysis(df: pd.DataFrame, user_query: str, domain: str) -> str:
    """Generate a deterministic analysis when LLM is unavailable or fails."""
    row_count = len(df)
    col_count = len(df.columns)
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    lines = [
        "**Data Summary**",
        f"",
        f"The query returned {row_count} row(s) across {col_count} column(s).",
        "",
    ]

    if numeric_cols:
        lines.append("**Numeric Column Analysis:**")
        for col in numeric_cols[:8]:
            series = df[col].dropna()
            if len(series) == 0:
                continue
            mean_val = series.mean()
            min_val = series.min()
            max_val = series.max()
            median_val = series.median()
            lines.append(
                f"- **{col}**: mean = {mean_val:.2f}, median = {median_val:.2f}, "
                f"range = [{min_val:.2f} — {max_val:.2f}]"
            )
        lines.append("")

    # Categorical value distributions
    cat_cols = [c for c in df.columns if c not in numeric_cols][:5]
    if cat_cols:
        lines.append("**Categorical Distributions:**")
        for col in cat_cols:
            vc = df[col].astype(str).value_counts(dropna=False).head(5)
            if not vc.empty:
                dist = ", ".join([f"{idx} ({cnt})" for idx, cnt in vc.items()])
                lines.append(f"- **{col}**: {dist}")
        lines.append("")

    if domain == "healthcare":
        lines.append("*Note: These are descriptive data observations only and not medical advice.*")
    elif domain == "finance":
        lines.append("*Note: These are data observations only. Consult financial advisors for decisions.*")

    lines.append("")
    lines.append("*For richer AI-powered insights, ensure GROQ_API_KEY is configured.*")

    return "\n".join(lines)


class InsightGeneratorAgent:
    def __init__(self):
        self.llm = new_llm(temperature=LLM_ANALYSIS_TEMPERATURE, max_tokens=LLM_ANALYSIS_MAX_TOKENS)

    def analyze(
        self,
        user_query: str,
        sql_query: str,
        df: pd.DataFrame,
        domain: str,
        analysis_prompt: str,
        validation_context: str = "",
    ) -> str:
        """Analyze query results and produce insights.

        Parameters
        ----------
        validation_context:
            Optional context from result_validator about data quality
            issues detected in the results.
        """
        # Handle empty/None results
        if df is None or df.empty:
            logger.info("No results to analyze (df is None or empty)")
            return (
                "**No Data Found**\n\n"
                "The query executed successfully but returned no matching rows. "
                "This could mean:\n"
                "- The filter criteria are too restrictive\n"
                "- The requested values don't exist in the dataset\n"
                "- Column value ranges differ from what was expected\n\n"
                "Try broadening your filters or asking about available data ranges."
            )

        logger.info("Analyzing %d rows, %d columns for query: '%s'", len(df), len(df.columns), user_query[:60])

        if self.llm is None:
            return _build_fallback_analysis(df, user_query, domain)

        # Build rich data context for the LLM
        # Filter out preprocessing-generated columns for cleaner analysis
        display_cols = [c for c in df.columns if "__" not in c]
        if not display_cols:
            display_cols = list(df.columns)  # Fallback if all cols have __
        df_display = df[display_cols]

        numeric_cols = df_display.select_dtypes(include=["number"]).columns.tolist()

        # For very large datasets, compute stats on a sample
        if len(df_display) > 50_000:
            stats_df = df_display.sample(n=50_000, random_state=42)
            logger.info("Sampling 50k rows for stats (total: %d)", len(df_display))
        else:
            stats_df = df_display

        # Statistics
        stats_text = ""
        if numeric_cols and len(stats_df) > 1:
            stats_text = stats_df[numeric_cols].describe().round(4).to_string()

        # Dataset summary header
        summary_header = (
            f"DATASET SUMMARY:\n"
            f"- Total rows returned: {len(df):,}\n"
            f"- Total columns: {len(display_cols)}\n"
            f"- Column names: {', '.join(display_cols)}\n"
            f"- Numeric columns: {', '.join(numeric_cols) if numeric_cols else 'none'}"
        )

        # Row preview — top 10 + bottom 5 for large, all for small
        if len(df_display) <= 20:
            result_preview = df_display.to_string(index=False)
            preview_note = f"Showing all {len(df_display)} rows."
        elif len(df_display) <= 100:
            result_preview = df_display.head(10).to_string(index=False)
            preview_note = f"Showing first 10 of {len(df_display)} total rows."
        else:
            top_rows = df_display.head(10).to_string(index=False)
            bottom_rows = df_display.tail(5).to_string(index=False)
            result_preview = (
                f"TOP 10 ROWS:\n{top_rows}\n\n"
                f"BOTTOM 5 ROWS:\n{bottom_rows}"
            )
            preview_note = f"Showing first 10 and last 5 of {len(df_display):,} total rows."

        # Value distributions for categorical columns
        cat_distributions = ""
        cat_cols = [c for c in display_cols if c not in numeric_cols][:5]
        if cat_cols:
            dist_lines = []
            for col in cat_cols:
                vc = df_display[col].astype(str).value_counts(dropna=False).head(5)
                if not vc.empty:
                    dist_lines.append(f"{col}: " + ", ".join([f"{k}={v}" for k, v in vc.items()]))
            cat_distributions = "\n".join(dist_lines)

        user_payload = f"""User question: {user_query}

SQL executed: {sql_query}

{summary_header}

{preview_note}
Result preview:
{result_preview}

{"Descriptive statistics:" + chr(10) + stats_text if stats_text else "No numeric statistics available."}

{"Categorical distributions:" + chr(10) + cat_distributions if cat_distributions else ""}

{("Data quality notes:" + chr(10) + validation_context) if validation_context else ""}

IMPORTANT: Analyze this data and provide insights. Do NOT output any SQL.
Use the statistics and summary to analyze the FULL dataset, not just the preview rows.
"""

        strict_system = f"{analysis_prompt}\n\n{STRICT_ANALYSIS_OUTPUT_RULES}"

        try:
            first_pass = invoke_llm(self.llm, [
                SystemMessage(content=strict_system),
                HumanMessage(content=user_payload),
            ])
        except Exception as exc:
            logger.error("Insight generation LLM call failed: %s", exc)
            return _build_fallback_analysis(df, user_query, domain)

        first_pass = _strip_sql_like_lines(first_pass)

        if first_pass.strip() and not _contains_sql_like_text(first_pass):
            logger.info("First-pass analysis accepted (%d chars)", len(first_pass))
            return first_pass

        # Second attempt with stronger anti-SQL instruction
        logger.warning("First-pass contained SQL-like text, retrying")
        try:
            rewrite_payload = (
                f"{user_payload}\n\n"
                "CRITICAL: Your previous response contained SQL code. "
                "Rewrite as PLAIN TEXT INSIGHTS ONLY. "
                "Do NOT include any SQL, queries, or code of any kind."
            )
            second_pass = invoke_llm(self.llm, [
                SystemMessage(content=strict_system),
                HumanMessage(content=rewrite_payload),
            ])
            second_pass = _strip_sql_like_lines(second_pass)

            if second_pass.strip() and not _contains_sql_like_text(second_pass):
                logger.info("Second-pass analysis accepted (%d chars)", len(second_pass))
                return second_pass
        except Exception as exc:
            logger.error("Second-pass insight generation failed: %s", exc)

        # Ultimate fallback
        logger.warning("Both LLM passes failed, using deterministic fallback")
        return _build_fallback_analysis(df, user_query, domain)
