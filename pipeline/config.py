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
}
