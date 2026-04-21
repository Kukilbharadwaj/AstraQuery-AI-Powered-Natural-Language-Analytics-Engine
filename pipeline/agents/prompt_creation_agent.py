from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm
from pipeline.schema_metadata import schema_context_from_payload


class PromptCreationAgent:
    def __init__(self):
        self.llm = new_llm(temperature=0.1, max_tokens=900)

    def _build_base_sql_prompt(self, schema_payload: dict, domain: str) -> str:
        schema_context = schema_context_from_payload(schema_payload)
        table_scope = ", ".join(t["table_name"] for t in schema_payload.get("tables", [])) or "none"

        return f"""You are SQL Agent for SQLite analytics.
Domain: {domain}
Available tables: {table_scope}

DATABASE SCHEMA (authoritative; use exact names only):
{schema_context}

RULES:
1. Generate ONLY valid SQLite syntax.
2. Return ONLY one SQL query (no explanation text).
3. Use ONLY columns/tables present in DATABASE SCHEMA.
4. If the user asks for unavailable fields (for example month, region, sales) do NOT invent them.
5. When unavailable fields are requested, answer with the closest valid analysis using available columns.
6. Use JOIN only when keys/relationships support it.
7. For ranking/top-N requests, use ORDER BY ... DESC and LIMIT.
"""

    def _build_base_analysis_prompt(self, domain: str) -> str:
        return f"""You are Analysis Agent for tabular data.
Domain: {domain}

Behavior:
1. Explain trends and anomalies with concrete numbers.
2. If domain is finance, prioritize revenue/cost/profit trends.
3. If domain is healthcare, prioritize patient/risk pattern observations without diagnosis.
4. If domain is general, provide statistical summaries and correlations.
5. Keep recommendations practical and data-grounded.
"""

    def generate(self, user_query: str, schema_payload: dict) -> dict:
        domain = schema_payload.get("domain", "general")
        schema_context = schema_context_from_payload(schema_payload)
        default_sql_prompt = self._build_base_sql_prompt(schema_payload=schema_payload, domain=domain)
        default_analysis_prompt = self._build_base_analysis_prompt(domain=domain)

        if self.llm is None:
            return {
                "domain": domain,
                "sql_prompt": default_sql_prompt,
                "analysis_prompt": default_analysis_prompt,
            }

        prompt_request = f"""
Create two system prompts for agents based on this context.

User Question:
{user_query}

Domain Guess:
{domain}

Schema Context:
{schema_context}

Return exactly this format:
SQL_PROMPT:\n<text>\nANALYSIS_PROMPT:\n<text>
"""

        response = self.llm.invoke([
            SystemMessage(
                content="You are Prompt Agent. Produce concise, high-quality, domain-adaptive prompts for SQL and analysis agents."
            ),
            HumanMessage(content=prompt_request),
        ]).content

        sql_prompt = default_sql_prompt
        analysis_prompt = default_analysis_prompt
        if "SQL_PROMPT:" in response and "ANALYSIS_PROMPT:" in response:
            first = response.split("SQL_PROMPT:", 1)[1]
            sql_part, analysis_part = first.split("ANALYSIS_PROMPT:", 1)
            sql_prompt = default_sql_prompt + "\n\nAdditional guidance:\n" + sql_part.strip()
            analysis_prompt = analysis_part.strip()

        return {
            "domain": domain,
            "sql_prompt": sql_prompt,
            "analysis_prompt": analysis_prompt,
        }
