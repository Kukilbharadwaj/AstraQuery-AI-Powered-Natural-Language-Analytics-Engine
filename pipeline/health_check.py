"""Pipeline health check.

Validates DB connectivity, schema presence, LLM availability, and
required metadata tables before accepting queries.
"""

import os
import sqlite3

from pipeline.config import DB_PATH, EXCLUDED_TABLES


def check_pipeline_health(db_path: str = DB_PATH) -> dict:
    """Run all health checks and return a structured report.

    Returns
    -------
    dict
        ``{"healthy": bool, "checks": [...], "summary": str}``
    """
    checks = []

    # 1. DB file exists and is readable
    db_exists = os.path.isfile(db_path)
    checks.append({
        "check": "database_file",
        "passed": db_exists,
        "detail": f"DB at {db_path}" if db_exists else f"DB file not found: {db_path}",
    })

    if not db_exists:
        return {
            "healthy": False,
            "checks": checks,
            "summary": "Database file does not exist. Upload data first.",
        }

    # 2. DB is connectable
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("SELECT 1")
        checks.append({"check": "database_connection", "passed": True, "detail": "OK"})
    except Exception as exc:
        checks.append({"check": "database_connection", "passed": False, "detail": str(exc)})
        return {
            "healthy": False,
            "checks": checks,
            "summary": f"Cannot connect to database: {exc}",
        }

    # 3. Metadata tables exist
    required_meta = {"table_metadata", "column_metadata", "relationship_metadata", "preprocessing_metadata", "transformation_log"}
    existing_tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    missing_meta = required_meta - existing_tables
    checks.append({
        "check": "metadata_tables",
        "passed": len(missing_meta) == 0,
        "detail": f"Missing: {', '.join(sorted(missing_meta))}" if missing_meta else "All metadata tables present",
    })

    # 4. User data tables exist
    user_tables = [t for t in existing_tables if t not in EXCLUDED_TABLES and t not in required_meta and t != "dataset_registry" and t != "query_cache" and t != "pipeline_logs" and t != "sqlite_sequence"]
    has_data = len(user_tables) > 0
    checks.append({
        "check": "user_data_tables",
        "passed": has_data,
        "detail": f"Tables: {', '.join(sorted(user_tables))}" if has_data else "No user data tables found — upload data first",
    })

    # 5. LLM availability
    groq_key = os.environ.get("GROQ_API_KEY", "")
    has_key = bool(groq_key and len(groq_key) > 10)
    checks.append({
        "check": "llm_api_key",
        "passed": has_key,
        "detail": "GROQ_API_KEY is set" if has_key else "GROQ_API_KEY is missing — fallback mode active",
    })

    conn.close()

    all_passed = all(c["passed"] for c in checks)
    critical_passed = all(c["passed"] for c in checks if c["check"] in {"database_file", "database_connection"})

    if all_passed:
        summary = f"Pipeline healthy. {len(user_tables)} data table(s) available."
    elif critical_passed:
        warnings = [c["detail"] for c in checks if not c["passed"]]
        summary = f"Pipeline functional with warnings: {'; '.join(warnings)}"
    else:
        failures = [c["detail"] for c in checks if not c["passed"]]
        summary = f"Pipeline unhealthy: {'; '.join(failures)}"

    return {
        "healthy": all_passed,
        "functional": critical_passed,
        "checks": checks,
        "summary": summary,
        "user_tables": sorted(user_tables) if has_data else [],
    }
