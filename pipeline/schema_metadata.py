import json
import re
import sqlite3
from datetime import datetime

import pandas as pd


def ensure_metadata_tables(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS table_metadata (
            table_name TEXT PRIMARY KEY,
            source_file TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            uploaded_at TEXT NOT NULL,
            possible_primary_keys TEXT,
            domain_hint TEXT
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS column_metadata (
            table_name TEXT NOT NULL,
            column_name TEXT NOT NULL,
            data_type TEXT,
            is_nullable INTEGER NOT NULL,
            unique_values INTEGER,
            sample_values TEXT,
            is_possible_pk INTEGER NOT NULL,
            PRIMARY KEY (table_name, column_name)
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS relationship_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            from_table TEXT NOT NULL,
            from_column TEXT NOT NULL,
            to_table TEXT NOT NULL,
            to_column TEXT NOT NULL,
            confidence REAL NOT NULL,
            detected_at TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS preprocessing_metadata (
            table_name TEXT PRIMARY KEY,
            audit_json TEXT NOT NULL,
            column_types_json TEXT NOT NULL,
            transformations_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS transformation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT NOT NULL,
            step_order INTEGER NOT NULL,
            step_name TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def dtype_label(series: pd.Series) -> str:
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "DATETIME"
    return "TEXT"


def infer_possible_primary_keys(df: pd.DataFrame) -> list[str]:
    candidates = []
    for col in df.columns:
        non_null = df[col].notna().all()
        unique = df[col].nunique(dropna=True) == len(df)
        id_name = col.lower() in {"id", "uuid"} or col.lower().endswith("_id")
        if non_null and unique and (id_name or df[col].dtype in ["int64", "Int64", "object"]):
            candidates.append(col)
    return candidates


def detect_domain(schema_payload: dict) -> str:
    finance_words = {
        "revenue",
        "income",
        "expense",
        "profit",
        "balance",
        "ledger",
        "invoice",
        "cost",
        "tax",
        "asset",
        "liability",
        "currency",
        "budget",
    }
    healthcare_words = {
        "patient",
        "diagnosis",
        "medication",
        "blood",
        "bmi",
        "hemoglobin",
        "clinic",
        "doctor",
        "hospital",
        "disease",
        "symptom",
        "treatment",
    }

    tokens = []
    for table in schema_payload.get("tables", []):
        tokens.extend(re.split(r"[_\W]+", table.get("table_name", "").lower()))
        for col in table.get("columns", []):
            tokens.extend(re.split(r"[_\W]+", col.get("column_name", "").lower()))

    finance_hits = sum(1 for token in tokens if token in finance_words)
    healthcare_hits = sum(1 for token in tokens if token in healthcare_words)

    if finance_hits > healthcare_hits and finance_hits >= 2:
        return "finance"
    if healthcare_hits > finance_hits and healthcare_hits >= 2:
        return "healthcare"
    return "general"


def infer_relationships(conn: sqlite3.Connection, user_tables: list[str]) -> list[dict]:
    relationships = []

    table_columns = {}
    for table in user_tables:
        cols = pd.read_sql_query(f'PRAGMA table_info("{table}")', conn)
        table_columns[table] = cols["name"].tolist()

    pk_map = {
        row[0]: [c.strip() for c in (row[1] or "").split(",") if c.strip()]
        for row in conn.execute("SELECT table_name, possible_primary_keys FROM table_metadata").fetchall()
    }

    now = datetime.now().isoformat()
    for left in user_tables:
        for right in user_tables:
            if left == right:
                continue
            right_keys = set(pk_map.get(right, []))
            if not right_keys:
                continue

            for left_col in table_columns.get(left, []):
                col_norm = left_col.lower()
                if not col_norm.endswith("_id") and left_col not in right_keys:
                    continue

                for right_key in right_keys:
                    left_distinct = conn.execute(
                        f'SELECT COUNT(DISTINCT "{left_col}") FROM "{left}" WHERE "{left_col}" IS NOT NULL'
                    ).fetchone()[0]
                    if left_distinct == 0:
                        continue

                    match_count = conn.execute(
                        f'''
                        SELECT COUNT(DISTINCT l."{left_col}")
                        FROM "{left}" l
                        INNER JOIN "{right}" r
                            ON l."{left_col}" = r."{right_key}"
                        WHERE l."{left_col}" IS NOT NULL
                        '''
                    ).fetchone()[0]

                    confidence = match_count / left_distinct if left_distinct else 0
                    if confidence >= 0.6:
                        relationships.append(
                            {
                                "from_table": left,
                                "from_column": left_col,
                                "to_table": right,
                                "to_column": right_key,
                                "confidence": round(confidence, 3),
                                "detected_at": now,
                            }
                        )

    conn.execute("DELETE FROM relationship_metadata")
    for rel in relationships:
        conn.execute(
            """
            INSERT INTO relationship_metadata (
                from_table, from_column, to_table, to_column, confidence, detected_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                rel["from_table"],
                rel["from_column"],
                rel["to_table"],
                rel["to_column"],
                rel["confidence"],
                rel["detected_at"],
            ),
        )

    conn.commit()
    return relationships


def get_available_user_tables(excluded_tables: set[str], db_path: str, conn: sqlite3.Connection | None = None) -> list[str]:
    owns_connection = conn is None
    if owns_connection:
        conn = sqlite3.connect(db_path)

    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        return [r[0] for r in rows if r[0] not in excluded_tables]
    finally:
        if owns_connection:
            conn.close()


def get_schema_payload(
    db_path: str,
    allowed_tables: list[str] | None = None,
    conn: sqlite3.Connection | None = None,
) -> dict:
    owns_connection = conn is None
    if owns_connection:
        conn = sqlite3.connect(db_path)
    ensure_metadata_tables(conn)

    try:
        table_rows = conn.execute(
            """
            SELECT table_name, source_file, row_count, uploaded_at, possible_primary_keys, domain_hint
            FROM table_metadata
            ORDER BY table_name
            """
        ).fetchall()

        table_map = {}
        for row in table_rows:
            table_name = row[0]
            if allowed_tables and table_name not in allowed_tables:
                continue
            table_map[table_name] = {
                "table_name": table_name,
                "source_file": row[1],
                "row_count": row[2],
                "uploaded_at": row[3],
                "possible_primary_keys": [
                    k.strip() for k in (row[4] or "").split(",") if k.strip()
                ],
                "domain_hint": row[5] or "",
                "columns": [],
            }

        col_rows = conn.execute(
            """
            SELECT table_name, column_name, data_type, is_nullable, unique_values, sample_values, is_possible_pk
            FROM column_metadata
            ORDER BY table_name, column_name
            """
        ).fetchall()
        for row in col_rows:
            table_name = row[0]
            if table_name not in table_map:
                continue
            table_map[table_name]["columns"].append(
                {
                    "column_name": row[1],
                    "data_type": row[2],
                    "is_nullable": bool(row[3]),
                    "unique_values": row[4],
                    "sample_values": row[5],
                    "is_possible_pk": bool(row[6]),
                }
            )

        rel_rows = conn.execute(
            """
            SELECT from_table, from_column, to_table, to_column, confidence
            FROM relationship_metadata
            ORDER BY confidence DESC
            """
        ).fetchall()

        relationships = []
        for row in rel_rows:
            if allowed_tables and (row[0] not in allowed_tables or row[2] not in allowed_tables):
                continue
            relationships.append(
                {
                    "from_table": row[0],
                    "from_column": row[1],
                    "to_table": row[2],
                    "to_column": row[3],
                    "confidence": row[4],
                }
            )

        preprocess_rows = conn.execute(
            """
            SELECT table_name, audit_json, column_types_json, transformations_json, updated_at
            FROM preprocessing_metadata
            ORDER BY table_name
            """
        ).fetchall()

        for row in preprocess_rows:
            table_name = row[0]
            if table_name not in table_map:
                continue

            try:
                audit_json = json.loads(row[1] or "{}")
            except json.JSONDecodeError:
                audit_json = {}

            try:
                column_types_json = json.loads(row[2] or "{}")
            except json.JSONDecodeError:
                column_types_json = {}

            try:
                transformations_json = json.loads(row[3] or "[]")
            except json.JSONDecodeError:
                transformations_json = []

            table_map[table_name]["audit"] = audit_json
            table_map[table_name]["column_types"] = column_types_json
            table_map[table_name]["transformations"] = transformations_json
            table_map[table_name]["preprocessing_updated_at"] = row[4]

        payload = {
            "tables": list(table_map.values()),
            "relationships": relationships,
        }
        payload["domain"] = detect_domain(payload)
        return payload
    finally:
        if owns_connection:
            conn.close()


def schema_context_from_payload(schema_payload: dict) -> str:
    if not schema_payload.get("tables"):
        return "No user data tables found in database."

    lines = []
    for table in schema_payload["tables"]:
        lines.append(f"Table: {table['table_name']} (rows={table['row_count']})")
        if table["possible_primary_keys"]:
            lines.append("Possible primary keys: " + ", ".join(table["possible_primary_keys"]))

        col_bits = []
        for col in table["columns"]:
            nullable = "NULLABLE" if col["is_nullable"] else "NOT NULL"
            col_bits.append(f"{col['column_name']} ({col['data_type']}, {nullable})")
        lines.append("Columns: " + ", ".join(col_bits))

        column_types = table.get("column_types") or {}
        if column_types:
            type_counts = {"categorical": 0, "numerical": 0, "datetime": 0}
            for _name, semantic_type in column_types.items():
                if semantic_type in type_counts:
                    type_counts[semantic_type] += 1
            lines.append(
                "Column types (preprocessed): "
                f"categorical={type_counts['categorical']}, "
                f"numerical={type_counts['numerical']}, "
                f"datetime={type_counts['datetime']}"
            )

        transformations = table.get("transformations") or []
        if transformations:
            step_names = [item.get("step", "unknown") for item in transformations[:8]]
            lines.append("Transformations applied: " + ", ".join(step_names))
        lines.append("")

    if schema_payload.get("relationships"):
        lines.append("Detected relationships:")
        for rel in schema_payload["relationships"]:
            lines.append(
                f"- {rel['from_table']}.{rel['from_column']} -> "
                f"{rel['to_table']}.{rel['to_column']} (confidence={rel['confidence']})"
            )

    return "\n".join(lines).strip()
