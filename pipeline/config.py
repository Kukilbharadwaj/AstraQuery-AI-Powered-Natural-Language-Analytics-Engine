"""Centralized configuration for the pipeline.

All tunable constants live here.  Environment variables override
defaults where indicated.
"""

import os


def _resolve_db_path() -> str:
    project_root = os.path.dirname(os.path.dirname(__file__))
    preferred_dir = os.path.join(project_root, "Data")
    fallback_dir = os.path.join(project_root, "data")

    if os.path.isdir(preferred_dir):
        data_dir = preferred_dir
    else:
        data_dir = fallback_dir

    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, "dynamic_data.db")


DB_PATH = _resolve_db_path()

EXCLUDED_TABLES = {
    "sqlite_sequence",
    "app_logs",
    "table_metadata",
    "column_metadata",
    "relationship_metadata",
    "preprocessing_metadata",
    "transformation_log",
    "dataset_registry",
    "query_cache",
    "pipeline_logs",
}

# --- LLM settings ---
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.1-8b-instant")
LLM_SQL_TEMPERATURE = 0.05
LLM_SQL_MAX_TOKENS = 800
LLM_ANALYSIS_TEMPERATURE = 0.3
LLM_ANALYSIS_MAX_TOKENS = 1200
LLM_PROMPT_TEMPERATURE = 0.1
LLM_PROMPT_MAX_TOKENS = 1000

# --- Resilience ---
LLM_RETRY_COUNT = int(os.environ.get("LLM_RETRY_COUNT", "3"))
LLM_RETRY_BACKOFF = float(os.environ.get("LLM_RETRY_BACKOFF", "2.0"))
LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "45.0"))
SQL_EXECUTION_TIMEOUT = float(os.environ.get("SQL_EXECUTION_TIMEOUT", "30.0"))

# --- Input limits ---
MAX_QUERY_LENGTH = 2000
MIN_QUERY_LENGTH = 3

# --- Result validation ---
MAX_SAFE_ROW_COUNT = 10_000

# --- Query cache ---
CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "true").lower() == "true"
