"""Dataset registry for persistent dataset fingerprinting.

Tracks file hashes in SQLite to avoid re-ingesting datasets that
already exist in the database.  Supports the 'Dataset Check Layer'
and 'Q&A Direct Flow' branches in the architecture.
"""

import hashlib
import sqlite3
from datetime import datetime

from pipeline.config import DB_PATH


def _ensure_registry_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dataset_registry (
            file_hash TEXT PRIMARY KEY,
            file_name TEXT NOT NULL,
            table_name TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            registered_at TEXT NOT NULL,
            last_queried_at TEXT
        )
        """
    )
    conn.commit()


def compute_file_hash(raw_bytes: bytes) -> str:
    """Return a SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def dataset_exists(file_hash: str, db_path: str = DB_PATH) -> dict | None:
    """Check if a dataset with the given hash is already registered.

    Returns the registry row as a dict, or ``None`` if not found.
    """
    conn = sqlite3.connect(db_path)
    _ensure_registry_table(conn)
    try:
        row = conn.execute(
            "SELECT file_hash, file_name, table_name, row_count, registered_at "
            "FROM dataset_registry WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()
        if row is None:
            return None

        # Verify the table still exists in SQLite
        table_exists = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?",
            (row[2],),
        ).fetchone()[0]
        if not table_exists:
            conn.execute("DELETE FROM dataset_registry WHERE file_hash = ?", (file_hash,))
            conn.commit()
            return None

        # Update last_queried_at
        conn.execute(
            "UPDATE dataset_registry SET last_queried_at = ? WHERE file_hash = ?",
            (datetime.now().isoformat(), file_hash),
        )
        conn.commit()
        return {
            "file_hash": row[0],
            "file_name": row[1],
            "table_name": row[2],
            "row_count": row[3],
            "registered_at": row[4],
        }
    finally:
        conn.close()


def register_dataset(
    file_hash: str,
    file_name: str,
    table_name: str,
    row_count: int,
    db_path: str = DB_PATH,
) -> None:
    """Register a newly ingested dataset."""
    conn = sqlite3.connect(db_path)
    _ensure_registry_table(conn)
    try:
        conn.execute(
            """
            INSERT INTO dataset_registry (file_hash, file_name, table_name, row_count, registered_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(file_hash) DO UPDATE SET
                file_name=excluded.file_name,
                table_name=excluded.table_name,
                row_count=excluded.row_count,
                registered_at=excluded.registered_at
            """,
            (file_hash, file_name, table_name, row_count, datetime.now().isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def sync_registry_with_db(db_path: str = DB_PATH) -> int:
    """Auto-discover existing user tables in SQLite that are NOT in the
    registry and register them.

    This handles tables created before the registry existed (e.g. from
    prior sessions).  Returns the number of newly registered tables.
    """
    from pipeline.config import EXCLUDED_TABLES

    conn = sqlite3.connect(db_path)
    _ensure_registry_table(conn)
    try:
        # All tables in the DB
        all_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        # Tables already in registry
        registered_tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM dataset_registry"
            ).fetchall()
        }

        # Internal/meta tables to skip
        skip = EXCLUDED_TABLES | {
            "dataset_registry", "query_cache", "pipeline_logs",
            "sqlite_sequence", "app_logs",
        }

        new_count = 0
        for table_name in sorted(all_tables):
            if table_name in skip or table_name in registered_tables:
                continue

            # Count rows
            try:
                row_count = conn.execute(
                    f'SELECT COUNT(*) FROM "{table_name}"'
                ).fetchone()[0]
            except Exception:
                continue

            # Look up source file from table_metadata if available
            source_row = conn.execute(
                "SELECT source_file FROM table_metadata WHERE table_name = ?",
                (table_name,),
            ).fetchone()
            source_file = source_row[0] if source_row else f"{table_name} (auto-detected)"

            # Generate a synthetic hash from the table name (since we don't
            # have the original file bytes)
            synthetic_hash = hashlib.sha256(
                f"auto:{table_name}:{row_count}".encode()
            ).hexdigest()

            conn.execute(
                """
                INSERT OR IGNORE INTO dataset_registry
                    (file_hash, file_name, table_name, row_count, registered_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (synthetic_hash, source_file, table_name, row_count,
                 datetime.now().isoformat()),
            )
            new_count += 1

        conn.commit()
        return new_count
    finally:
        conn.close()


def get_all_registered_tables(db_path: str = DB_PATH) -> list[dict]:
    """Return all registered datasets whose tables still exist in the DB.

    Automatically syncs the registry first so that pre-existing tables
    (created before the registry was introduced) are included.
    """
    # Auto-discover any unregistered tables
    sync_registry_with_db(db_path)

    conn = sqlite3.connect(db_path)
    _ensure_registry_table(conn)
    try:
        rows = conn.execute(
            "SELECT file_hash, file_name, table_name, row_count, registered_at "
            "FROM dataset_registry ORDER BY registered_at DESC"
        ).fetchall()

        result = []
        for row in rows:
            table_exists = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?",
                (row[2],),
            ).fetchone()[0]
            if table_exists:
                result.append({
                    "file_hash": row[0],
                    "file_name": row[1],
                    "table_name": row[2],
                    "row_count": row[3],
                    "registered_at": row[4],
                })
            else:
                conn.execute("DELETE FROM dataset_registry WHERE file_hash = ?", (row[0],))
        conn.commit()
        return result
    finally:
        conn.close()


def invalidate_cache_for_table(table_name: str, db_path: str = DB_PATH) -> None:
    """Remove query cache entries when a table's data changes."""
    conn = sqlite3.connect(db_path)
    try:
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
        # Invalidate all cache entries (conservative approach on data change)
        conn.execute("DELETE FROM query_cache")
        conn.commit()
    finally:
        conn.close()
