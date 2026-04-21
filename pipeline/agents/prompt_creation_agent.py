"""Prompt Creation Agent.

Generates precise, schema-grounded system prompts for the SQL Generator
and Insight Generator agents.  Uses LLM to create domain-adaptive
prompts when available, with high-quality deterministic fallbacks.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm, invoke_llm
from pipeline.config import LLM_PROMPT_TEMPERATURE, LLM_PROMPT_MAX_TOKENS
from pipeline.schema_metadata import schema_context_from_payload
from pipeline.pipeline_logger import get_pipeline_logger

logger = get_pipeline_logger("prompt_creation")


PROMPT_AGENT_SYSTEM = """You are an expert Prompt Engineer specializing in data analytics.

Your job is to create two highly accurate system prompts:
1. SQL_PROMPT — for a SQL Generator Agent that writes SQLite queries
2. ANALYSIS_PROMPT — for an Insight Generator Agent that analyzes query results

CRITICAL RULES:
- The SQL prompt MUST include the EXACT table names and column names from the schema
- The SQL prompt MUST specify SQLite syntax (not MySQL, PostgreSQL, etc.)
- The SQL prompt MUST instruct the agent to NEVER invent columns or tables
- The SQL prompt MUST instruct the agent to use proper GROUP BY with aggregates
- The ANALYSIS prompt MUST instruct the agent to use ONLY the provided data
- The ANALYSIS prompt MUST instruct the agent to cite specific numbers from results
- The ANALYSIS prompt MUST instruct the agent to NEVER generate SQL

You MUST respond in EXACTLY this format:

SQL_PROMPT:
<your sql agent system prompt here>

ANALYSIS_PROMPT:
<your analysis agent system prompt here>

Do NOT include any other text outside this format.
"""


class PromptCreationAgent:
    def __init__(self):
        self.llm = new_llm(temperature=LLM_PROMPT_TEMPERATURE, max_tokens=LLM_PROMPT_MAX_TOKENS)

    def _build_base_sql_prompt(self, schema_payload: dict, domain: str) -> str:
        schema_context = schema_context_from_payload(schema_payload)
        tables = schema_payload.get("tables", [])
        table_scope = ", ".join(t["table_name"] for t in tables) or "none"

        # Build column reference for each table
        table_details = []
        # Track columns per table for cross-table analysis
        table_columns: dict[str, set[str]] = {}
        for table in tables:
            cols = []
            col_names = set()
            for col in table.get("columns", []):
                nullable = "NULLABLE" if col.get("is_nullable") else "NOT NULL"
                sample = col.get("sample_values", "")
                cols.append(f"    - {col['column_name']} ({col['data_type']}, {nullable})"
                           + (f" — samples: {sample}" if sample else ""))
                col_names.add(col["column_name"])
            table_columns[table["table_name"]] = col_names
            table_details.append(
                f"  Table: {table['table_name']} ({table['row_count']} rows)\n"
                + "\n".join(cols)
            )

        # Detect shared columns across tables (potential JOIN keys)
        cross_table_text = ""
        if len(tables) > 1:
            cross_lines = []
            table_names = list(table_columns.keys())
            for i in range(len(table_names)):
                for j in range(i + 1, len(table_names)):
                    t1, t2 = table_names[i], table_names[j]
                    shared = table_columns[t1] & table_columns[t2]
                    # Filter out generated columns (__oh, __label, __zscore)
                    shared = {c for c in shared if "__" not in c}
                    if shared:
                        cross_lines.append(
                            f"  {t1} <-> {t2}: shared columns = {', '.join(sorted(shared))}"
                        )
            if cross_lines:
                cross_table_text = (
                    "\nCROSS-TABLE JOIN KEYS (columns that exist in multiple tables):\n"
                    + "\n".join(cross_lines)
                    + "\n  USE THESE for JOINs when the user's question needs data from multiple tables."
                )

            # If no shared columns found, mention it
            if not cross_lines:
                # Check relationships
                if not schema_payload.get("relationships"):
                    cross_table_text = (
                        "\nNOTE: These tables do NOT share any column names. "
                        "Query each table separately unless the user explicitly asks to combine them."
                    )

        relationships_text = ""
        if schema_payload.get("relationships"):
            rel_lines = []
            for rel in schema_payload["relationships"]:
                rel_lines.append(
                    f"  {rel['from_table']}.{rel['from_column']} → "
                    f"{rel['to_table']}.{rel['to_column']} (confidence={rel['confidence']})"
                )
            relationships_text = "\nDetected relationships:\n" + "\n".join(rel_lines)

        # Build multi-table instruction
        multi_table_instruction = ""
        if len(tables) > 1:
            # Build concrete JOIN example from actual shared columns
            join_examples = []
            table_names_list = list(table_columns.keys())
            for i in range(len(table_names_list)):
                for j in range(i + 1, len(table_names_list)):
                    t1, t2 = table_names_list[i], table_names_list[j]
                    shared = table_columns[t1] & table_columns[t2]
                    shared = {c for c in shared if "__" not in c}
                    if shared:
                        join_col = sorted(shared)[0]  # Primary join key
                        join_examples.append(
                            f"  Example: SELECT {t1}.*, {t2}.* FROM {t1} "
                            f"JOIN {t2} ON {t1}.{join_col} = {t2}.{join_col}"
                        )

            examples_text = "\n".join(join_examples) if join_examples else ""

            multi_table_instruction = f"""
MULTI-TABLE QUERY RULES (YOU HAVE {len(tables)} TABLES — THIS IS CRITICAL):
- When the user says "analyze both tables", "analyze all tables", "combine data", 
  "show everything", or any query involving both tables: YOU MUST USE JOIN.
- When the user's question involves columns from DIFFERENT tables, you MUST use JOIN.
- Use the CROSS-TABLE JOIN KEYS above to determine which columns to JOIN on.
- If the user asks about a column that exists in only ONE table, query that specific table.
- Always use explicit JOIN syntax with ON clause.
- For LEFT JOIN, use it when you want all rows from one table even if no match exists.
{examples_text}
"""

        return f"""You are a precise SQL Generator for SQLite databases.
Domain: {domain}
Available tables (use ONLY these exact names): {table_scope}
Number of tables: {len(tables)}

COMPLETE DATABASE SCHEMA (authoritative — use ONLY these columns):
{chr(10).join(table_details)}
{relationships_text}
{cross_table_text}
{multi_table_instruction}
STRICT RULES:
1. Generate ONLY valid SQLite syntax (not MySQL/PostgreSQL).
2. Return EXACTLY one SQL query — no explanation, no markdown, no code fences.
3. Use ONLY columns and tables listed in the schema above. NEVER invent columns.
4. If the user asks for a column that does not exist, use the closest available column and note the substitution in a SQL comment.
5. Always use GROUP BY when using aggregate functions (COUNT, SUM, AVG, MIN, MAX) with non-aggregated columns.
6. For ranking/top-N queries, use ORDER BY ... DESC/ASC and LIMIT.
7. When the question requires data from multiple tables, USE JOIN on shared columns.
8. For JOINs, always specify the join condition explicitly.
9. Use double-quoted identifiers for column names with spaces or special characters.
10. Query MUST start with SELECT or WITH.
11. NEVER use DELETE, DROP, ALTER, UPDATE, INSERT, or any write operation.
12. Use <= and >= (never Unicode variants like ≤ ≥).
13. If using CTEs (WITH ... AS), NEVER name a CTE the same as a physical table.
14. Prefer explicit column names over SELECT *.
"""

    def _build_base_analysis_prompt(self, domain: str) -> str:
        domain_guidance = ""
        if domain == "finance":
            domain_guidance = """
- Prioritize revenue, cost, profit, and margin trends
- Highlight financial risks and opportunities
- Compare metrics against typical benchmarks when possible
- Flag any unusual financial patterns (e.g., negative margins, extreme outliers)
"""
        elif domain == "healthcare":
            domain_guidance = """
- Focus on patient outcomes, risk factors, and health metric patterns
- Provide statistical observations WITHOUT medical diagnosis or advice
- Highlight correlations between lifestyle factors and health indicators
- Always add disclaimer: "These are data observations only, not medical advice."
"""
        else:
            domain_guidance = """
- Provide clear statistical summaries with specific numbers
- Identify key trends, correlations, and outliers
- Compare groups and categories when applicable
- Suggest areas for further investigation
"""

        return f"""You are a Data Analysis Expert providing insights from query results.
Domain: {domain}

YOUR TASK:
Analyze the provided SQL query results and generate clear, actionable insights.

STRICT RULES:
1. Use ONLY the data provided in the results. NEVER make up numbers.
2. Cite SPECIFIC values from the results (e.g., "BMI averaged 27.3" not "BMI was high").
3. NEVER output SQL queries, code, or query suggestions.
4. NEVER suggest the user run additional SQL queries.
5. Structure your response with clear sections: Key Findings, Detailed Analysis, Notable Patterns.
6. If the result has few rows, summarize all rows. If many rows, analyze the top patterns.
7. When comparing groups, use specific percentages and differences.
8. Flag any data quality issues you notice (e.g., all values being identical).

DOMAIN-SPECIFIC GUIDANCE:
{domain_guidance}

OUTPUT FORMAT:
- Start with a 1-2 sentence executive summary
- Follow with numbered key findings (cite numbers)
- End with notable patterns or recommendations
- Keep total response under 500 words
"""

    def generate(self, user_query: str, schema_payload: dict) -> dict:
        """Generate SQL and analysis prompts for downstream agents."""
        domain = schema_payload.get("domain", "general")
        schema_context = schema_context_from_payload(schema_payload)
        default_sql_prompt = self._build_base_sql_prompt(schema_payload=schema_payload, domain=domain)
        default_analysis_prompt = self._build_base_analysis_prompt(domain=domain)

        logger.info("Generating prompts for domain='%s', query='%s'", domain, user_query[:80])

        if self.llm is None:
            logger.info("No LLM available, using deterministic prompt templates")
            return {
                "domain": domain,
                "sql_prompt": default_sql_prompt,
                "analysis_prompt": default_analysis_prompt,
            }

        # Build context for LLM
        table_names = [t["table_name"] for t in schema_payload.get("tables", [])]
        prompt_request = f"""Create two system prompts for the following context.

User Question: {user_query}

Domain: {domain}

Available Tables: {', '.join(table_names)}

Schema Context:
{schema_context}

Return exactly this format:
SQL_PROMPT:
<text>
ANALYSIS_PROMPT:
<text>
"""

        try:
            response = invoke_llm(self.llm, [
                SystemMessage(content=PROMPT_AGENT_SYSTEM),
                HumanMessage(content=prompt_request),
            ])

            sql_prompt = default_sql_prompt
            analysis_prompt = default_analysis_prompt

            if "SQL_PROMPT:" in response and "ANALYSIS_PROMPT:" in response:
                first = response.split("SQL_PROMPT:", 1)[1]
                sql_part, analysis_part = first.split("ANALYSIS_PROMPT:", 1)

                # Merge AI-generated guidance with our strict base prompt
                ai_sql_guidance = sql_part.strip()
                if ai_sql_guidance:
                    sql_prompt = default_sql_prompt + "\n\nADDITIONAL DOMAIN-SPECIFIC GUIDANCE:\n" + ai_sql_guidance

                ai_analysis_guidance = analysis_part.strip()
                if ai_analysis_guidance:
                    analysis_prompt = default_analysis_prompt + "\n\nADDITIONAL GUIDANCE:\n" + ai_analysis_guidance

                logger.info("AI-enhanced prompts generated successfully")
            else:
                logger.warning("LLM response did not match expected format, using defaults")

            return {
                "domain": domain,
                "sql_prompt": sql_prompt,
                "analysis_prompt": analysis_prompt,
            }

        except Exception as exc:
            logger.warning("Prompt generation LLM call failed: %s, using defaults", exc)
            return {
                "domain": domain,
                "sql_prompt": default_sql_prompt,
                "analysis_prompt": default_analysis_prompt,
            }
