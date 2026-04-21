import re
import sqlite3

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm


STRICT_SQL_OUTPUT_RULES = """Output constraints:
1. Return only a single SQLite query.
2. No explanation text.
3. No markdown, no code fences, no comments.
4. Query must start with SELECT or WITH.
"""


def _extract_sql_statement(raw_output: str) -> str:
    text = (raw_output or "").strip()
    text = text.replace("```sql", "").replace("```", "").strip()

    match = re.search(r"(?is)\b(with|select)\b", text)
    if not match:
        return text

    sql_candidate = text[match.start():].strip()
    semicolon_index = sql_candidate.find(";")
    if semicolon_index != -1:
        sql_candidate = sql_candidate[:semicolon_index]

    return sql_candidate.strip()


def _normalize_sql_tokens(sql_query: str) -> str:
    return (
        (sql_query or "")
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace("≠", "!=")
    )


class SQLGeneratorAgent:
    def __init__(self):
        self.llm = new_llm(temperature=0.1, max_tokens=700)

    def generate_sql(self, user_query: str, sql_prompt: str, schema_payload: dict) -> str:
        if self.llm is None:
            return "SELECT 'Set GROQ_API_KEY to enable SQL generation.' AS message"

        table_names = [t["table_name"] for t in schema_payload.get("tables", [])]
        schema_guard = "\n".join(
            [
                "Hard table constraints:",
                "- You MUST use only these exact table names:",
                ", ".join(table_names) if table_names else "(none)",
                "- Do NOT invent tables.",
                "- If using CTEs, NEVER name a CTE the same as a physical table name.",
                "- Use <= and >= (never Unicode variants).",
            ]
        )

        strict_prompt = f"{STRICT_SQL_OUTPUT_RULES}\n\n{sql_prompt}"
        raw = self.llm.invoke([
            SystemMessage(content=f"{strict_prompt}\n\n{schema_guard}"),
            HumanMessage(content=user_query),
        ]).content

        return _normalize_sql_tokens(_extract_sql_statement(raw))

    def execute(self, db_path: str, sql_query: str) -> pd.DataFrame:
        conn = sqlite3.connect(db_path)
        try:
            return pd.read_sql_query(sql_query, conn)
        finally:
            conn.close()
