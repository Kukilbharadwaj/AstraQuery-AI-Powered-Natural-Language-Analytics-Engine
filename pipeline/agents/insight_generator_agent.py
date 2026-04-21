import re

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm


STRICT_ANALYSIS_OUTPUT_RULES = """Output constraints:
1. Do NOT output SQL queries.
2. Do NOT suggest SQL snippets.
3. Use only the provided query results and statistics.
4. If requested fields are missing, state that briefly and still summarize what is available.
5. Keep response as plain analytical text only.
"""


def _contains_sql_like_text(text: str) -> bool:
    if not text:
        return False
    sql_markers = [
        r"(?im)^\s*select\b",
        r"(?im)^\s*with\b",
        r"(?im)^\s*from\b",
        r"(?im)^\s*join\b",
        r"(?im)^\s*group\s+by\b",
        r"(?im)^\s*order\s+by\b",
        r"(?im)^\s*where\b",
    ]
    return any(re.search(pat, text) for pat in sql_markers)


def _strip_sql_like_lines(text: str) -> str:
    if not text:
        return text
    cleaned = re.sub(r"(?is)```.*?```", "", text)
    lines = cleaned.splitlines()
    out = []
    sql_line = re.compile(r"(?i)^\s*(select|with|from|join|where|group\s+by|order\s+by|having|union|limit)\b")
    for line in lines:
        if sql_line.search(line):
            continue
        out.append(line)
    return "\n".join(out).strip()


def _fallback_analysis_from_df(df: pd.DataFrame, domain: str) -> str:
    row_count = len(df)
    col_count = len(df.columns)
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    lines = [
        f"Returned {row_count} row(s) across {col_count} column(s).",
    ]

    if numeric_cols:
        lines.append("Numeric summary:")
        for col in numeric_cols[:5]:
            mean_val = df[col].mean()
            min_val = df[col].min()
            max_val = df[col].max()
            lines.append(f"- {col}: mean={mean_val:.2f}, min={min_val:.2f}, max={max_val:.2f}")

    top_cat_cols = [c for c in df.columns if c not in numeric_cols][:3]
    for col in top_cat_cols:
        vc = df[col].astype(str).value_counts(dropna=False).head(3)
        if not vc.empty:
            lines.append(f"Top values for {col}: " + ", ".join([f"{idx} ({cnt})" for idx, cnt in vc.items()]))

    if domain == "healthcare":
        lines.append("These are descriptive data observations only and not medical advice.")

    return "\n".join(lines)


class InsightGeneratorAgent:
    def __init__(self):
        self.llm = new_llm(temperature=0.35, max_tokens=1000)

    def analyze(
        self,
        user_query: str,
        sql_query: str,
        df: pd.DataFrame,
        domain: str,
        analysis_prompt: str,
    ) -> str:
        if df is None or df.empty:
            return "No rows returned for this question. Try broadening filters or using a different metric."

        if self.llm is None:
            if domain == "finance":
                return "Financial summary generated from returned rows. Add GROQ_API_KEY for richer narrative insights."
            if domain == "healthcare":
                return "Healthcare summary generated from returned rows. Add GROQ_API_KEY for richer pattern insights."
            return "General statistical summary generated from returned rows. Add GROQ_API_KEY for richer analysis."

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        stats_text = ""
        if numeric_cols and len(df) > 1:
            stats_text = df[numeric_cols].describe().to_string()

        result_preview = df.head(10).to_string(index=False)
        user_payload = f"""
User question:
{user_query}

SQL executed:
{sql_query}

Rows returned: {len(df)}

Preview:
{result_preview}

Statistics:
{stats_text if stats_text else 'Not enough numeric data for descriptive statistics.'}
"""
        strict_system = f"{analysis_prompt}\n\n{STRICT_ANALYSIS_OUTPUT_RULES}"
        first_pass = self.llm.invoke([
            SystemMessage(content=strict_system),
            HumanMessage(content=user_payload),
        ]).content

        first_pass = _strip_sql_like_lines(first_pass)
        if not _contains_sql_like_text(first_pass) and first_pass.strip():
            return first_pass

        rewrite_prompt = (
            "Rewrite the analysis as plain insights only. "
            "Do not include SQL, query templates, or code-like text."
        )
        second_pass = self.llm.invoke([
            SystemMessage(content=strict_system),
            HumanMessage(content=f"{user_payload}\n\n{rewrite_prompt}"),
        ]).content
        second_pass = _strip_sql_like_lines(second_pass)

        if _contains_sql_like_text(second_pass) or not second_pass.strip():
            return _fallback_analysis_from_df(df=df, domain=domain)

        return second_pass
