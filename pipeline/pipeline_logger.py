"""Structured pipeline logger.

Provides a consistent logging setup for all pipeline components.
Each pipeline run gets a unique ``run_id`` for traceability.
Logs are written to both console and a SQLite table.
"""

import logging
import sqlite3
import uuid
from datetime import datetime

from pipeline.config import DB_PATH


def _ensure_log_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            level TEXT NOT NULL,
            agent TEXT NOT NULL,
            message TEXT NOT NULL,
            details TEXT
        )
        """
    )
    conn.commit()


class SQLiteLogHandler(logging.Handler):
    """Logging handler that writes log records to SQLite."""

    def __init__(self, db_path: str = DB_PATH):
        super().__init__()
        self.db_path = db_path
        self._run_id = str(uuid.uuid4())[:12]

    def emit(self, record: logging.LogRecord) -> None:
        try:
            conn = sqlite3.connect(self.db_path)
            _ensure_log_table(conn)
            conn.execute(
                """
                INSERT INTO pipeline_logs (run_id, timestamp, level, agent, message, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    self._run_id,
                    datetime.now().isoformat(),
                    record.levelname,
                    getattr(record, "agent", record.name),
                    record.getMessage(),
                    getattr(record, "details", None),
                ),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass  # Never let logging crash the pipeline


def get_pipeline_logger(agent_name: str) -> logging.Logger:
    """Return a logger configured for a specific pipeline agent.

    Call once per agent module at import time.
    """
    logger = logging.getLogger(f"pipeline.{agent_name}")
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)

        # Console handler
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-7s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        console.setFormatter(fmt)
        logger.addHandler(console)

        # SQLite handler
        sqlite_handler = SQLiteLogHandler()
        sqlite_handler.setLevel(logging.DEBUG)
        logger.addHandler(sqlite_handler)

    return logger
