import io
import os
import sqlite3
from datetime import datetime

import pandas as pd

from pipeline.agents import (
    DataPreprocessingAgent,
    InsightGeneratorAgent,
    PromptCreationAgent,
    SQLGeneratorAgent,
)
from pipeline.config import DB_PATH, EXCLUDED_TABLES
from pipeline.schema_metadata import (
    detect_domain,
    dtype_label,
    ensure_metadata_tables,
    get_available_user_tables,
    get_schema_payload,
    infer_possible_primary_keys,
    infer_relationships,
)
from pipeline.sql_validation import (
    find_cte_table_collisions,
    is_safe_readonly_sql,
    validate_sql_tables,
)


def sanitize_table_name(file_name: str) -> str:
    base_name = os.path.splitext(file_name)[0].lower().strip()
    sanitized = __import__("re").sub(r"[^a-z0-9_]+", "_", base_name).strip("_")
    if not sanitized:
        sanitized = "uploaded_data"
    if not sanitized[0].isalpha():
        sanitized = f"t_{sanitized}"
    return sanitized


def ingest_and_register_files(uploaded_files, db_path: str = DB_PATH) -> dict:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    ensure_metadata_tables(conn)

    preprocessing_agent = DataPreprocessingAgent()

    ingested_tables = []
    preprocessing_reports = []
    errors = []

    for uploaded_file in uploaded_files:
        file_name = (uploaded_file.name or "").strip()
        extension = os.path.splitext(file_name)[1].lower().strip()
        mime_type = (getattr(uploaded_file, "type", "") or "").lower().strip()

        try:
            raw = uploaded_file.getvalue()
            is_csv = extension == ".csv" or "csv" in mime_type
            is_excel = extension in {".xlsx", ".xls", ".xlsm"} or any(
                token in mime_type
                for token in ["spreadsheetml", "ms-excel", "macroenabled"]
            )

            if is_csv:
                df = pd.read_csv(io.BytesIO(raw))
            elif is_excel:
                df = pd.read_excel(io.BytesIO(raw))
            else:
                errors.append(
                    f"Unsupported file format: {file_name} (ext='{extension}', mime='{mime_type}')"
                )
                continue

            if df.empty:
                errors.append(f"Empty file skipped: {file_name}")
                continue

            table_name = sanitize_table_name(file_name)
            audit = preprocessing_agent.run_initial_data_audit(df=df, table_name=table_name)
            cleaned_df, final_metadata, transformations = preprocessing_agent.run_data_preprocessing(df=df, audit=audit)

            cleaned_df.to_sql(table_name, conn, if_exists="replace", index=False)
            preprocessing_agent.persist_preprocessing_logs(
                conn=conn,
                table_name=table_name,
                audit=audit,
                final_metadata=final_metadata,
                transformations=transformations,
            )

            possible_pks = infer_possible_primary_keys(cleaned_df)
            uploaded_at = datetime.now().isoformat()

            conn.execute(
                """
                INSERT INTO table_metadata (
                    table_name, source_file, row_count, uploaded_at, possible_primary_keys, domain_hint
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(table_name) DO UPDATE SET
                    source_file=excluded.source_file,
                    row_count=excluded.row_count,
                    uploaded_at=excluded.uploaded_at,
                    possible_primary_keys=excluded.possible_primary_keys,
                    domain_hint=excluded.domain_hint
                """,
                (
                    table_name,
                    file_name,
                    len(cleaned_df),
                    uploaded_at,
                    ",".join(possible_pks),
                    "",
                ),
            )

            conn.execute("DELETE FROM column_metadata WHERE table_name = ?", (table_name,))
            for col in cleaned_df.columns:
                series = cleaned_df[col]
                sample_values = ", ".join(series.dropna().astype(str).head(5).tolist())
                conn.execute(
                    """
                    INSERT INTO column_metadata (
                        table_name, column_name, data_type, is_nullable,
                        unique_values, sample_values, is_possible_pk
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        table_name,
                        str(col),
                        dtype_label(series),
                        int(series.isnull().any()),
                        int(series.nunique(dropna=True)),
                        sample_values,
                        int(col in possible_pks),
                    ),
                )

            ingested_tables.append(table_name)
            preprocessing_reports.append(
                {
                    "table_name": table_name,
                    "audit": audit,
                    "summary": final_metadata.get("summary", {}),
                    "transformations": transformations,
                    "final_columns": list(final_metadata.get("column_metadata", {}).keys()),
                    "column_types": {
                        col: info.get("semantic_type")
                        for col, info in final_metadata.get("column_metadata", {}).items()
                    },
                }
            )
        except Exception as exc:
            errors.append(f"{file_name}: {exc}")

    conn.commit()

    user_tables = get_available_user_tables(EXCLUDED_TABLES, db_path, conn=conn)
    schema_payload = get_schema_payload(db_path, allowed_tables=user_tables, conn=conn)
    domain = detect_domain(schema_payload)

    conn.execute("UPDATE table_metadata SET domain_hint = ?", (domain,))
    relationships = infer_relationships(conn, user_tables)
    conn.close()

    return {
        "tables": ingested_tables,
        "errors": errors,
        "domain": domain,
        "relationships": relationships,
        "preprocessing_reports": preprocessing_reports,
    }


def build_prompt_pack_for_schema(
    db_path: str = DB_PATH,
    allowed_tables: list[str] | None = None,
) -> dict:
    schema_payload = get_schema_payload(db_path=db_path, allowed_tables=allowed_tables)
    agent = PromptCreationAgent()
    prompt_pack = agent.generate(
        user_query="Build stable SQL and analysis prompts for this uploaded schema.",
        schema_payload=schema_payload,
    )
    prompt_pack["schema_payload"] = schema_payload
    return prompt_pack


def get_four_agent_prompts(prompt_pack: dict, schema_payload: dict) -> dict:
    sql_prompt = prompt_pack.get("sql_prompt", "")
    analysis_prompt = prompt_pack.get("analysis_prompt", "")
    available_tables = ", ".join(t["table_name"] for t in schema_payload.get("tables", [])) or "none"

    prompt_creation_agent_prompt = (
        "You are Prompt Creation Agent. Generate domain-adaptive SQL and analysis prompts "
        "from schema metadata and inferred domain. Ensure prompts are concise, deterministic, and grounded "
        f"in uploaded tables only. Available tables: {available_tables}."
    )
    data_preprocessing_agent_prompt = (
        "You are Data Preprocessing Agent. Perform deterministic preprocessing before downstream tasks: "
        "audit missing values, detect column types, remove duplicates, impute missing values, encode categorical "
        "features, optionally handle outliers, and log all transformations without dropping columns unless necessary."
    )

    return {
        "SQL Generator Agent": sql_prompt,
        "Insight Generator Agent": analysis_prompt,
        "Prompt Creation Agent": prompt_creation_agent_prompt,
        "Data Preprocessing Agent": data_preprocessing_agent_prompt,
    }


def get_table_preview_after_preprocessing(
    table_name: str,
    db_path: str = DB_PATH,
    limit: int = 10,
) -> pd.DataFrame:
    safe_limit = max(1, min(int(limit), 200))
    conn = sqlite3.connect(db_path)
    try:
        query = f'SELECT * FROM "{table_name}" LIMIT {safe_limit}'
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def check_processed_table_in_sqlite(table_name: str, db_path: str = DB_PATH) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        exists_row = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?",
            (table_name,),
        ).fetchone()
        exists = bool(exists_row and exists_row[0] > 0)
        if not exists:
            return {"table_name": table_name, "stored": False, "row_count": 0}

        row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
        return {
            "table_name": table_name,
            "stored": True,
            "row_count": int(row_count),
        }
    finally:
        conn.close()


def query_health_data(
    user_query: str,
    db_path: str = DB_PATH,
    allowed_tables: list[str] | None = None,
    prompt_pack_override: dict | None = None,
):
    schema_payload = get_schema_payload(db_path=db_path, allowed_tables=allowed_tables)
    if not schema_payload.get("tables"):
        return {
            "user_query": user_query,
            "sql_query": "",
            "results_df": None,
            "insights": "",
            "error": "No uploaded tables available. Upload CSV/XLSX/XLSM files first.",
            "domain": "general",
            "sql_prompt": "",
            "analysis_prompt": "",
        }

    sql_agent = SQLGeneratorAgent()
    analysis_agent = InsightGeneratorAgent()

    prompt_pack = prompt_pack_override or {}
    if not prompt_pack:
        prompt_agent = PromptCreationAgent()
        prompt_pack = prompt_agent.generate(user_query=user_query, schema_payload=schema_payload)

    prompt_pack.setdefault("domain", schema_payload.get("domain", "general"))
    if not prompt_pack.get("sql_prompt") or not prompt_pack.get("analysis_prompt"):
        prompt_agent = PromptCreationAgent()
        prompt_pack = prompt_agent.generate(user_query=user_query, schema_payload=schema_payload)

    sql_query = sql_agent.generate_sql(
        user_query=user_query,
        sql_prompt=prompt_pack["sql_prompt"],
        schema_payload=schema_payload,
    )

    valid_tables, invalid_tables, available_tables = validate_sql_tables(sql_query, schema_payload)
    if not valid_tables and sql_agent.llm is not None:
        repair_prompt = (
            "Regenerate the SQL using only allowed tables. "
            f"Invalid referenced tables: {', '.join(sorted(invalid_tables))}. "
            f"Allowed tables: {', '.join(sorted(available_tables))}."
        )
        sql_query = sql_agent.generate_sql(
            user_query=f"{user_query}\n\n{repair_prompt}",
            sql_prompt=prompt_pack["sql_prompt"],
            schema_payload=schema_payload,
        )

    collisions = find_cte_table_collisions(sql_query, schema_payload)
    if collisions and sql_agent.llm is not None:
        collision_prompt = (
            "Regenerate SQL and rename CTEs so they do not match physical table names. "
            f"Colliding CTE names: {', '.join(sorted(collisions))}."
        )
        sql_query = sql_agent.generate_sql(
            user_query=f"{user_query}\n\n{collision_prompt}",
            sql_prompt=prompt_pack["sql_prompt"],
            schema_payload=schema_payload,
        )

    valid_tables, invalid_tables, available_tables = validate_sql_tables(sql_query, schema_payload)
    if not valid_tables:
        return {
            "user_query": user_query,
            "sql_query": sql_query,
            "results_df": None,
            "insights": "",
            "error": (
                "Generated SQL referenced unknown table(s): "
                f"{', '.join(sorted(invalid_tables))}. "
                "Please rephrase using uploaded tables only. "
                f"Available tables: {', '.join(sorted(available_tables))}"
            ),
            "domain": prompt_pack["domain"],
            "sql_prompt": prompt_pack["sql_prompt"],
            "analysis_prompt": prompt_pack["analysis_prompt"],
        }

    collisions = find_cte_table_collisions(sql_query, schema_payload)
    if collisions:
        return {
            "user_query": user_query,
            "sql_query": sql_query,
            "results_df": None,
            "insights": "",
            "error": (
                "Generated SQL used CTE name(s) identical to table name(s), causing circular reference risk: "
                f"{', '.join(sorted(collisions))}."
            ),
            "domain": prompt_pack["domain"],
            "sql_prompt": prompt_pack["sql_prompt"],
            "analysis_prompt": prompt_pack["analysis_prompt"],
        }

    if not is_safe_readonly_sql(sql_query):
        return {
            "user_query": user_query,
            "sql_query": sql_query,
            "results_df": None,
            "insights": "",
            "error": "Unsafe SQL detected. Only single-statement read-only SELECT/WITH queries are allowed.",
            "domain": prompt_pack["domain"],
            "sql_prompt": prompt_pack["sql_prompt"],
            "analysis_prompt": prompt_pack["analysis_prompt"],
        }

    try:
        results_df = sql_agent.execute(db_path=db_path, sql_query=sql_query)
    except Exception as exc:
        repaired_sql = ""
        if sql_agent.llm is not None:
            retry_user_query = (
                f"{user_query}\n\n"
                "Previous SQL failed. Generate a corrected SQLite query.\n"
                f"Failed SQL: {sql_query}\n"
                f"Execution error: {exc}\n"
                "Important: fix aggregate usage with proper GROUP BY when using COUNT/SUM/AVG/MIN/MAX with non-aggregated columns.\n"
                "Important: do NOT reuse physical table names as CTE names."
            )
            repaired_sql = sql_agent.generate_sql(
                user_query=retry_user_query,
                sql_prompt=prompt_pack["sql_prompt"],
                schema_payload=schema_payload,
            )

            valid_tables, invalid_tables, available_tables = validate_sql_tables(repaired_sql, schema_payload)
            if not valid_tables:
                return {
                    "user_query": user_query,
                    "sql_query": repaired_sql,
                    "results_df": None,
                    "insights": "",
                    "error": (
                        "Retry SQL referenced unknown table(s): "
                        f"{', '.join(sorted(invalid_tables))}. "
                        f"Available tables: {', '.join(sorted(available_tables))}"
                    ),
                    "domain": prompt_pack["domain"],
                    "sql_prompt": prompt_pack["sql_prompt"],
                    "analysis_prompt": prompt_pack["analysis_prompt"],
                }

            if not is_safe_readonly_sql(repaired_sql):
                return {
                    "user_query": user_query,
                    "sql_query": repaired_sql,
                    "results_df": None,
                    "insights": "",
                    "error": "Retry SQL was unsafe. Only single-statement read-only SELECT/WITH queries are allowed.",
                    "domain": prompt_pack["domain"],
                    "sql_prompt": prompt_pack["sql_prompt"],
                    "analysis_prompt": prompt_pack["analysis_prompt"],
                }

            try:
                results_df = sql_agent.execute(db_path=db_path, sql_query=repaired_sql)
                sql_query = repaired_sql
            except Exception as retry_exc:
                return {
                    "user_query": user_query,
                    "sql_query": repaired_sql,
                    "results_df": None,
                    "insights": "",
                    "error": f"SQL Execution Error: {retry_exc}",
                    "domain": prompt_pack["domain"],
                    "sql_prompt": prompt_pack["sql_prompt"],
                    "analysis_prompt": prompt_pack["analysis_prompt"],
                }
        else:
            return {
                "user_query": user_query,
                "sql_query": sql_query,
                "results_df": None,
                "insights": "",
                "error": f"SQL Execution Error: {exc}",
                "domain": prompt_pack["domain"],
                "sql_prompt": prompt_pack["sql_prompt"],
                "analysis_prompt": prompt_pack["analysis_prompt"],
            }

    insights = analysis_agent.analyze(
        user_query=user_query,
        sql_query=sql_query,
        df=results_df,
        domain=prompt_pack["domain"],
        analysis_prompt=prompt_pack["analysis_prompt"],
    )

    return {
        "user_query": user_query,
        "sql_query": sql_query,
        "results_df": results_df,
        "insights": insights,
        "error": "",
        "domain": prompt_pack["domain"],
        "sql_prompt": prompt_pack["sql_prompt"],
        "analysis_prompt": prompt_pack["analysis_prompt"],
        "schema_payload": schema_payload,
        "prompt_agent_ran": prompt_pack_override is None,
    }
