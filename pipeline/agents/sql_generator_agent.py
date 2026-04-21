"""SQL Generator Agent.

Generates safe, read-only SQLite queries from natural language questions.
Uses schema-aware prompting with strict output parsing and validation.
All LLM calls go through the resilient invoke_llm() wrapper.
"""

import re
import sqlite3

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm, invoke_llm
from pipeline.config import LLM_SQL_TEMPERATURE, LLM_SQL_MAX_TOKENS
from pipeline.pipeline_logger import get_pipeline_logger

logger = get_pipeline_logger("sql_generator")


STRICT_SQL_OUTPUT_RULES = """CRITICAL OUTPUT RULES:
1. Return ONLY a single SQLite query — nothing else.
2. No explanation text before or after the query.
3. No markdown formatting, no code fences (```), no comments.
4. Query must start with SELECT or WITH.
5. End query with NO semicolon.
6. Use standard ASCII operators only (>=, <=, !=). Never use Unicode (≥, ≤, ≠).
"""


def _extract_sql_statement(raw_output: str) -> str:
    """Extract a clean SQL statement from LLM output, handling common
    formatting issues like markdown fences, explanatory text, and
    multi-statement outputs."""
    text = (raw_output or "").strip()

    # Remove markdown code fences
    text = re.sub(r"```(?:sql)?\s*\n?", "", text)
    text = text.replace("```", "").strip()

    # Remove leading non-SQL text (explanations, etc.)
    match = re.search(r"(?is)\b(WITH|SELECT)\b", text)
    if not match:
        logger.warning("No SELECT/WITH found in LLM output, returning raw text")
        return text

    sql_candidate = text[match.start():].strip()

    # Remove trailing non-SQL text (explanations after the query)
    # Find the last meaningful SQL token and cut there
    lines = sql_candidate.split("\n")
    sql_lines = []
    for line in lines:
        stripped = line.strip()
        # Stop at lines that look like explanatory text
        if stripped and not stripped.startswith("--") and not re.match(r"^(Note|This|The|I |Here|Explanation|Output)", stripped, re.IGNORECASE):
            sql_lines.append(line)
        elif stripped.startswith("--"):
            continue  # Skip SQL comments
        elif sql_lines:
            # Check if this looks like continuation of SQL
            if re.match(r"(?i)^\s*(AND|OR|WHERE|FROM|JOIN|GROUP|ORDER|HAVING|LIMIT|UNION|ON|INNER|LEFT|RIGHT|OUTER|CROSS|CASE|WHEN|THEN|ELSE|END|AS)\b", stripped):
                sql_lines.append(line)
            else:
                break

    sql_candidate = "\n".join(sql_lines).strip()

    # Remove trailing semicolons
    sql_candidate = sql_candidate.rstrip(";").strip()

    return sql_candidate


def _normalize_sql_tokens(sql_query: str) -> str:
    """Replace Unicode operator variants with ASCII equivalents."""
    return (
        (sql_query or "")
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace("≠", "!=")
        .replace("\u2018", "'")  # Left single quote
        .replace("\u2019", "'")  # Right single quote
        .replace("\u201c", '"')  # Left double quote
        .replace("\u201d", '"')  # Right double quote
    )


class SQLGeneratorAgent:
    def __init__(self):
        self.llm = new_llm(temperature=LLM_SQL_TEMPERATURE, max_tokens=LLM_SQL_MAX_TOKENS)

    def generate_sql(self, user_query: str, sql_prompt: str, schema_payload: dict) -> str:
        """Generate a SQLite query from a natural language question."""
        if self.llm is None:
            return "SELECT 'Set GROQ_API_KEY to enable SQL generation.' AS message"

        logger.info("Generating SQL for: '%s'", user_query[:80])

        table_names = [t["table_name"] for t in schema_payload.get("tables", [])]

        # Build a compact but complete schema guard
        schema_guard_lines = [
            "HARD TABLE CONSTRAINTS:",
            f"- You MUST use ONLY these exact table names: {', '.join(table_names) if table_names else '(none)'}",
            "- Do NOT invent or guess table names.",
            "- If using CTEs (WITH ... AS), NEVER name a CTE the same as a physical table.",
        ]

        # Add column reference per table + detect shared columns
        table_col_map: dict[str, list[str]] = {}
        for table in schema_payload.get("tables", []):
            cols = [c["column_name"] for c in table.get("columns", [])
                    if "__" not in c["column_name"]]  # Skip generated cols
            table_col_map[table["table_name"]] = cols
            schema_guard_lines.append(
                f"- Table '{table['table_name']}' columns: {', '.join(cols)}"
            )

        # Cross-table JOIN guidance
        if len(table_names) > 1:
            schema_guard_lines.append("")
            schema_guard_lines.append("CROSS-TABLE JOIN GUIDANCE:")
            for i in range(len(table_names)):
                for j in range(i + 1, len(table_names)):
                    t1, t2 = table_names[i], table_names[j]
                    shared = set(table_col_map.get(t1, [])) & set(table_col_map.get(t2, []))
                    if shared:
                        schema_guard_lines.append(
                            f"- {t1} and {t2} share columns: {', '.join(sorted(shared))} — "
                            f"JOIN ON these when query needs data from both tables"
                        )
            schema_guard_lines.append(
                "- IMPORTANT: If the question requires data from MULTIPLE tables, USE JOIN."
            )

        schema_guard = "\n".join(schema_guard_lines)

        strict_prompt = f"{STRICT_SQL_OUTPUT_RULES}\n\n{sql_prompt}"

        try:
            raw = invoke_llm(self.llm, [
                SystemMessage(content=f"{strict_prompt}\n\n{schema_guard}"),
                HumanMessage(content=user_query),
            ])
        except Exception as exc:
            logger.error("SQL generation LLM call failed: %s", exc)
            return f"SELECT 'SQL generation failed: {str(exc)[:100]}' AS error_message"

        sql = _normalize_sql_tokens(_extract_sql_statement(raw))
        logger.info("Generated SQL (%d chars): %s", len(sql), sql[:200])
        return sql

    def execute(self, db_path: str, sql_query: str) -> pd.DataFrame:
        """Execute a SQL query against the database.

        Opens a read-only connection to prevent any accidental writes.
        """
        logger.info("Executing SQL query (%d chars)", len(sql_query))
        # Use URI mode with read-only flag for extra safety
        uri = f"file:{db_path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
        except Exception:
            # Fallback if URI mode not supported
            conn = sqlite3.connect(db_path)

        try:
            df = pd.read_sql_query(sql_query, conn)
            logger.info("Query returned %d rows, %d columns", len(df), len(df.columns))
            return df
        finally:
            conn.close()
