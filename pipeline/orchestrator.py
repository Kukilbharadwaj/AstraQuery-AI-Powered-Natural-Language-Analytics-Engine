"""Pipeline orchestrator.

Coordinates the end-to-end flow: dataset check → ingestion →
preprocessing → prompt creation → SQL generation → validation →
execution → result validation → insight generation.

Includes dataset registry integration, query caching with
dataset-change invalidation, parallel execution, and input
sanitization.
"""

import hashlib
import io
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

from pipeline.agents import (
    DataPreprocessingAgent,
    InsightGeneratorAgent,
    PromptCreationAgent,
    SQLGeneratorAgent,
)
from pipeline.config import DB_PATH, EXCLUDED_TABLES, CACHE_ENABLED
from pipeline.dataset_registry import (
    compute_file_hash,
    dataset_exists,
    get_all_registered_tables,
    invalidate_cache_for_table,
    register_dataset,
)
from pipeline.input_sanitizer import sanitize_user_query
from pipeline.pipeline_logger import get_pipeline_logger
from pipeline.result_validator import validate_query_results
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

logger = get_pipeline_logger("orchestrator")


# ---------------------------------------------------------------------------
# Preprocessing metadata retrieval
# ---------------------------------------------------------------------------

def get_preprocessing_info(table_name: str, db_path: str = DB_PATH) -> dict:
    """Load stored audit + transformation data for a table from SQLite.

    Returns dict with 'audit', 'transformations', and 'column_types' if found.
    """
    result = {"audit": {}, "transformations": [], "column_types": {}}
    try:
        conn = sqlite3.connect(db_path, timeout=10)
        conn.execute("PRAGMA busy_timeout=10000")
        row = conn.execute(
            "SELECT audit_json, column_types_json, transformations_json "
            "FROM preprocessing_metadata WHERE table_name = ?",
            (table_name,),
        ).fetchone()
        if row:
            result["audit"] = json.loads(row[0]) if row[0] else {}
            result["column_types"] = json.loads(row[1]) if row[1] else {}
            result["transformations"] = json.loads(row[2]) if row[2] else []

        # Also load from transformation_log for step-by-step details
        if not result["transformations"]:
            tlog_rows = conn.execute(
                "SELECT step_order, step_name, details FROM transformation_log "
                "WHERE table_name = ? ORDER BY step_order",
                (table_name,),
            ).fetchall()
            for trow in tlog_rows:
                details = json.loads(trow[2]) if trow[2] else {}
                result["transformations"].append({
                    "step_order": trow[0],
                    "step": trow[1],
                    "details": details,
                })
        conn.close()
    except Exception:
        pass
    return result


# ---------------------------------------------------------------------------
# Query cache (dataset-change invalidation)
# ---------------------------------------------------------------------------

def _ensure_cache_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS query_cache (
            cache_key TEXT PRIMARY KEY,
            response_json TEXT NOT NULL,
            schema_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _cache_key(user_query: str, schema_hash: str) -> str:
    raw = f"{user_query.strip().lower()}|{schema_hash}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _get_schema_hash(schema_payload: dict) -> str:
    tables_sig = "|".join(
        f"{t['table_name']}:{t['row_count']}:{len(t.get('columns', []))}"
        for t in sorted(schema_payload.get("tables", []), key=lambda x: x["table_name"])
    )
    return hashlib.md5(tables_sig.encode()).hexdigest()


def _get_cached(user_query: str, schema_payload: dict, db_path: str = DB_PATH) -> dict | None:
    if not CACHE_ENABLED:
        return None
    try:
        conn = sqlite3.connect(db_path)
        _ensure_cache_table(conn)
        s_hash = _get_schema_hash(schema_payload)
        key = _cache_key(user_query, s_hash)
        row = conn.execute("SELECT response_json FROM query_cache WHERE cache_key = ? AND schema_hash = ?", (key, s_hash)).fetchone()
        conn.close()
        if row:
            logger.info("Cache HIT for query: '%s'", user_query[:60])
            cached = json.loads(row[0])
            # Reconstruct DataFrame from cached data
            if cached.get("results_data"):
                cached["results_df"] = pd.DataFrame(cached.pop("results_data"))
            else:
                cached["results_df"] = None
            cached["from_cache"] = True
            return cached
    except Exception:
        pass
    return None


def _set_cache(user_query: str, schema_payload: dict, result: dict, db_path: str = DB_PATH) -> None:
    if not CACHE_ENABLED:
        return
    try:
        conn = sqlite3.connect(db_path)
        _ensure_cache_table(conn)
        s_hash = _get_schema_hash(schema_payload)
        key = _cache_key(user_query, s_hash)

        # Serialize result (convert DataFrame to dict)
        cacheable = {k: v for k, v in result.items() if k != "results_df" and k != "schema_payload"}
        if result.get("results_df") is not None:
            cacheable["results_data"] = result["results_df"].to_dict(orient="records")
        else:
            cacheable["results_data"] = None

        conn.execute(
            "INSERT OR REPLACE INTO query_cache (cache_key, response_json, schema_hash, created_at) VALUES (?, ?, ?, ?)",
            (key, json.dumps(cacheable, default=str), s_hash, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Failed to write cache: %s", exc)


# ---------------------------------------------------------------------------
# Table name sanitization
# ---------------------------------------------------------------------------

def sanitize_table_name(file_name: str) -> str:
    base_name = os.path.splitext(file_name)[0].lower().strip()
    sanitized = __import__("re").sub(r"[^a-z0-9_]+", "_", base_name).strip("_")
    if not sanitized:
        sanitized = "uploaded_data"
    if not sanitized[0].isalpha():
        sanitized = f"t_{sanitized}"
    return sanitized


# ---------------------------------------------------------------------------
# Ingestion with dataset registry
# ---------------------------------------------------------------------------

def ingest_and_register_files(uploaded_files, db_path: str = DB_PATH) -> dict:
    """Ingest uploaded files with dataset check layer.

    For each file:
    - Compute file hash and check registry
    - If exists → skip ingestion, reuse existing table
    - If new → run full preprocessing pipeline and register

    Returns dict with tables, errors, domain, relationships,
    preprocessing_reports, and skipped (already-existing) info.
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    preprocessing_agent = DataPreprocessingAgent()

    ingested_tables = []
    skipped_tables = []
    preprocessing_reports = []
    errors = []
    # Collect files to register AFTER conn is closed
    pending_registrations = []

    for uploaded_file in uploaded_files:
        file_name = (uploaded_file.name or "").strip()
        extension = os.path.splitext(file_name)[1].lower().strip()
        mime_type = (getattr(uploaded_file, "type", "") or "").lower().strip()

        try:
            raw = uploaded_file.getvalue()

            # --- Dataset Check Layer ---
            file_hash = compute_file_hash(raw)
            existing = dataset_exists(file_hash, db_path)
            if existing:
                logger.info(
                    "Dataset '%s' already exists as table '%s' (%d rows), skipping ingestion",
                    file_name, existing["table_name"], existing["row_count"],
                )
                skipped_tables.append(existing["table_name"])
                ingested_tables.append(existing["table_name"])
                continue

            # --- Parse file ---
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

            # --- Preprocessing (with AI-guided strategy) ---
            logger.info("Processing new dataset '%s' → table '%s'", file_name, table_name)
            audit = preprocessing_agent.run_initial_data_audit(df=df, table_name=table_name)
            cleaned_df, final_metadata, transformations = preprocessing_agent.run_data_preprocessing(df=df, audit=audit)

            # --- Write to DB (open/close connection per file to avoid locks) ---
            conn = sqlite3.connect(db_path, timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            ensure_metadata_tables(conn)
            try:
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

                conn.commit()
            finally:
                conn.close()  # Close BEFORE registry calls to avoid lock

            # Register in dataset registry (opens its own connection)
            register_dataset(
                file_hash=file_hash,
                file_name=file_name,
                table_name=table_name,
                row_count=len(cleaned_df),
                db_path=db_path,
            )

            # Invalidate query cache since data changed
            invalidate_cache_for_table(table_name, db_path)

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
            logger.error("Failed to process '%s': %s", file_name, exc)
            errors.append(f"{file_name}: {exc}")

    # Final metadata pass (separate connection)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    ensure_metadata_tables(conn)
    try:
        user_tables = get_available_user_tables(EXCLUDED_TABLES, db_path, conn=conn)
        schema_payload = get_schema_payload(db_path, allowed_tables=user_tables, conn=conn)
        domain = detect_domain(schema_payload)
        conn.execute("UPDATE table_metadata SET domain_hint = ?", (domain,))
        relationships = infer_relationships(conn, user_tables)
        conn.commit()
    finally:
        conn.close()

    logger.info(
        "Ingestion complete: %d new, %d skipped, %d errors, domain='%s'",
        len(ingested_tables) - len(skipped_tables), len(skipped_tables), len(errors), domain,
    )

    return {
        "tables": ingested_tables,
        "skipped": skipped_tables,
        "errors": errors,
        "domain": domain,
        "relationships": relationships,
        "preprocessing_reports": preprocessing_reports,
    }


# ---------------------------------------------------------------------------
# Prompt pack generation
# ---------------------------------------------------------------------------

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
        "You are Data Preprocessing Agent. Perform AI-guided deterministic preprocessing: "
        "audit missing values with severity-based imputation strategy (median for <10% missing, "
        "mean for 10-50%, zero for >50%), detect column types, remove duplicates, handle outliers "
        "via IQR clipping (skip binary columns), encode categorical features (one-hot for ≤6 unique, "
        "label for >6), normalize numeric columns via z-score, and log all transformations."
    )

    return {
        "SQL Generator Agent": sql_prompt,
        "Insight Generator Agent": analysis_prompt,
        "Prompt Creation Agent": prompt_creation_agent_prompt,
        "Data Preprocessing Agent": data_preprocessing_agent_prompt,
    }


# ---------------------------------------------------------------------------
# Table preview & storage check
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main query pipeline
# ---------------------------------------------------------------------------

def query_health_data(
    user_query: str,
    db_path: str = DB_PATH,
    allowed_tables: list[str] | None = None,
    prompt_pack_override: dict | None = None,
):
    """Execute the full query pipeline: sanitize → schema → prompt →
    SQL gen → validate → execute → result validate → analyze.

    Returns a result dict with sql_query, results_df, insights, error,
    and metadata.
    """
    logger.info("=== Pipeline START for query: '%s' ===", user_query[:80])

    # --- Step 1: Input sanitization ---
    sanitized = sanitize_user_query(user_query)
    if not sanitized.is_valid:
        logger.warning("Input rejected: %s", sanitized.rejection_reason)
        return {
            "user_query": user_query,
            "sql_query": "",
            "results_df": None,
            "insights": "",
            "error": f"Input validation failed: {sanitized.rejection_reason}",
            "domain": "general",
            "sql_prompt": "",
            "analysis_prompt": "",
        }
    user_query = sanitized.sanitized_query

    # --- Step 2: Schema retrieval ---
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

    # --- Step 2b: Check cache ---
    cached = _get_cached(user_query, schema_payload, db_path)
    if cached:
        logger.info("Returning cached result")
        return cached

    # --- Step 3: Prompt generation (ALWAYS fresh per query for accuracy) ---
    sql_agent = SQLGeneratorAgent()
    analysis_agent = InsightGeneratorAgent()

    # Always regenerate prompts with current user query + latest schema
    # This ensures cross-table JOIN guidance and query-specific context are current
    prompt_agent = PromptCreationAgent()
    prompt_pack = prompt_agent.generate(user_query=user_query, schema_payload=schema_payload)
    prompt_pack.setdefault("domain", schema_payload.get("domain", "general"))

    # --- Step 4: SQL generation ---
    sql_query = sql_agent.generate_sql(
        user_query=user_query,
        sql_prompt=prompt_pack["sql_prompt"],
        schema_payload=schema_payload,
    )

    # --- Step 5: SQL validation (tables) ---
    valid_tables, invalid_tables, available_tables = validate_sql_tables(sql_query, schema_payload)
    if not valid_tables and sql_agent.llm is not None:
        logger.warning("SQL referenced invalid tables: %s, requesting repair", invalid_tables)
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

    # --- Step 5b: CTE collision check ---
    collisions = find_cte_table_collisions(sql_query, schema_payload)
    if collisions and sql_agent.llm is not None:
        logger.warning("CTE collisions detected: %s, requesting repair", collisions)
        collision_prompt = (
            "Regenerate SQL and rename CTEs so they do not match physical table names. "
            f"Colliding CTE names: {', '.join(sorted(collisions))}."
        )
        sql_query = sql_agent.generate_sql(
            user_query=f"{user_query}\n\n{collision_prompt}",
            sql_prompt=prompt_pack["sql_prompt"],
            schema_payload=schema_payload,
        )

    # --- Final table+CTE validation ---
    valid_tables, invalid_tables, available_tables = validate_sql_tables(sql_query, schema_payload)
    if not valid_tables:
        error_msg = (
            "Generated SQL referenced unknown table(s): "
            f"{', '.join(sorted(invalid_tables))}. "
            "Please rephrase using uploaded tables only. "
            f"Available tables: {', '.join(sorted(available_tables))}"
        )
        logger.error(error_msg)
        return {
            "user_query": user_query,
            "sql_query": sql_query,
            "results_df": None,
            "insights": "",
            "error": error_msg,
            "domain": prompt_pack["domain"],
            "sql_prompt": prompt_pack["sql_prompt"],
            "analysis_prompt": prompt_pack["analysis_prompt"],
        }

    collisions = find_cte_table_collisions(sql_query, schema_payload)
    if collisions:
        error_msg = (
            "Generated SQL used CTE name(s) identical to table name(s), causing circular reference risk: "
            f"{', '.join(sorted(collisions))}."
        )
        logger.error(error_msg)
        return {
            "user_query": user_query,
            "sql_query": sql_query,
            "results_df": None,
            "insights": "",
            "error": error_msg,
            "domain": prompt_pack["domain"],
            "sql_prompt": prompt_pack["sql_prompt"],
            "analysis_prompt": prompt_pack["analysis_prompt"],
        }

    # --- Step 6: Safety check ---
    if not is_safe_readonly_sql(sql_query):
        logger.error("Unsafe SQL detected, blocking execution")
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

    # --- Step 7: SQL execution with retry on failure ---
    try:
        results_df = sql_agent.execute(db_path=db_path, sql_query=sql_query)
    except Exception as exc:
        logger.warning("SQL execution failed: %s, attempting repair", exc)
        repaired_sql = ""
        if sql_agent.llm is not None:
            retry_user_query = (
                f"{user_query}\n\n"
                "Previous SQL failed. Generate a corrected SQLite query.\n"
                f"Failed SQL: {sql_query}\n"
                f"Execution error: {exc}\n"
                "Important: fix aggregate usage with proper GROUP BY when using COUNT/SUM/AVG/MIN/MAX with non-aggregated columns.\n"
                "Important: do NOT reuse physical table names as CTE names.\n"
                "Important: use ONLY columns that exist in the schema."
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
                logger.error("Retry SQL also failed: %s", retry_exc)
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

    # --- Step 8: Result anomaly detection ---
    validation = validate_query_results(results_df, user_query, sql_query)
    if not validation.is_valid and (results_df is None or results_df.empty):
        logger.info("Result validation: no data returned")
        insights = (
            "**No Data Found**\n\n"
            "The query executed successfully but returned no matching rows.\n\n"
            f"{validation.info_context}\n\n"
            "Suggestions:\n"
            "- Try broadening your search criteria\n"
            "- Check available column value ranges in the Schema Metadata\n"
            "- Rephrase the question with different terms"
        )
        result = {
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
            "validation_warnings": validation.warnings,
        }
        return result

    # --- Step 9: Insight generation (with validation context) ---
    insights = analysis_agent.analyze(
        user_query=user_query,
        sql_query=sql_query,
        df=results_df,
        domain=prompt_pack["domain"],
        analysis_prompt=prompt_pack["analysis_prompt"],
        validation_context=validation.info_context,
    )

    result = {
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
        "validation_warnings": validation.warnings,
    }

    # Cache the result (invalidates on dataset change)
    _set_cache(user_query, schema_payload, result, db_path)

    logger.info("=== Pipeline COMPLETE ===")
    return result
