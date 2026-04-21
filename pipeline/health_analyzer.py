"""Compatibility facade for the modular pipeline structure.

This module preserves existing imports while routing functionality to
smaller, focused modules.
"""

from pipeline.config import DB_PATH, EXCLUDED_TABLES
from pipeline.orchestrator import (
    build_prompt_pack_for_schema,
    check_processed_table_in_sqlite,
    get_four_agent_prompts,
    get_preprocessing_info,
    get_table_preview_after_preprocessing,
    ingest_and_register_files,
    query_health_data,
    sanitize_table_name,
)
from pipeline.schema_metadata import (
    detect_domain,
    ensure_metadata_tables,
    get_available_user_tables as _get_available_user_tables,
    get_schema_payload as _get_schema_payload,
    schema_context_from_payload,
)
from pipeline.dataset_registry import get_all_registered_tables
from pipeline.health_check import check_pipeline_health
from pipeline.input_sanitizer import sanitize_user_query


def get_available_user_tables(db_path: str = DB_PATH, conn=None) -> list[str]:
    return _get_available_user_tables(EXCLUDED_TABLES, db_path=db_path, conn=conn)


def get_schema_payload(
    db_path: str = DB_PATH,
    allowed_tables: list[str] | None = None,
    conn=None,
) -> dict:
    return _get_schema_payload(db_path=db_path, allowed_tables=allowed_tables, conn=conn)

__all__ = [
    "DB_PATH",
    "EXCLUDED_TABLES",
    "sanitize_table_name",
    "ensure_metadata_tables",
    "detect_domain",
    "ingest_and_register_files",
    "get_available_user_tables",
    "get_schema_payload",
    "schema_context_from_payload",
    "build_prompt_pack_for_schema",
    "get_four_agent_prompts",
    "get_table_preview_after_preprocessing",
    "check_processed_table_in_sqlite",
    "query_health_data",
    "get_all_registered_tables",
    "get_preprocessing_info",
    "check_pipeline_health",
    "sanitize_user_query",
]
