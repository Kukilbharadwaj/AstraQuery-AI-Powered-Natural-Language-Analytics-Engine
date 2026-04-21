import io
import json
import os
import re
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq


load_dotenv()


EXCLUDED_TABLES = {
    "sqlite_sequence",
    "app_logs",
    "table_metadata",
    "column_metadata",
    "relationship_metadata",
    "preprocessing_metadata",
    "transformation_log",
}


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


def sanitize_table_name(file_name: str) -> str:
    base_name = os.path.splitext(file_name)[0].lower().strip()
    sanitized = re.sub(r"[^a-z0-9_]+", "_", base_name).strip("_")
    if not sanitized:
        sanitized = "uploaded_data"
    if not sanitized[0].isalpha():
        sanitized = f"t_{sanitized}"
    return sanitized


def _ensure_metadata_tables(conn: sqlite3.Connection) -> None:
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


def _to_serializable(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _safe_json_dumps(data: dict | list) -> str:
    return json.dumps(data, default=_to_serializable, ensure_ascii=True, sort_keys=True)


def _column_semantic_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def run_initial_data_audit(df: pd.DataFrame, table_name: str) -> dict:
    total_rows = len(df)
    missing_report = []
    dtype_map = {}
    column_types = {"categorical": [], "numerical": [], "datetime": []}
    anomalies = {"constant_columns": [], "high_cardinality_columns": []}

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        unique_count = int(series.nunique(dropna=True))

        missing_report.append(
            {
                "column": str(col),
                "missing_count": missing_count,
                "missing_percentage": missing_pct,
            }
        )

        dtype_map[str(col)] = str(series.dtype)
        semantic_type = _column_semantic_type(series)
        column_types[semantic_type].append(str(col))

        if unique_count <= 1:
            anomalies["constant_columns"].append(str(col))

        if semantic_type == "categorical":
            threshold = max(50, int(total_rows * 0.6))
            if unique_count >= threshold:
                anomalies["high_cardinality_columns"].append(str(col))

    return {
        "table_name": table_name,
        "row_count": total_rows,
        "column_count": int(len(df.columns)),
        "missing_values": missing_report,
        "column_types": column_types,
        "dtypes": dtype_map,
        "duplicate_rows": int(df.duplicated().sum()),
        "anomalies": anomalies,
    }


def run_data_preprocessing(df: pd.DataFrame, audit: dict) -> tuple[pd.DataFrame, dict, list[dict]]:
    cleaned_df = df.copy()
    transformations = []
    step_order = 1

    duplicate_count = int(cleaned_df.duplicated().sum())
    if duplicate_count > 0:
        cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
        transformations.append(
            {
                "step_order": step_order,
                "step": "remove_duplicates",
                "details": {"rows_removed": duplicate_count},
            }
        )
        step_order += 1

    for item in audit.get("missing_values", []):
        col = item["column"]
        if col not in cleaned_df.columns:
            continue

        series = cleaned_df[col]
        missing_count = int(series.isna().sum())
        if missing_count == 0:
            continue

        if pd.api.types.is_numeric_dtype(series):
            fill_value = float(series.median()) if not series.dropna().empty else 0.0
            cleaned_df[col] = series.fillna(fill_value)
            strategy = "median_imputation"
        else:
            mode_series = series.mode(dropna=True)
            fill_value = mode_series.iloc[0] if not mode_series.empty else "UNKNOWN"
            cleaned_df[col] = series.fillna(fill_value)
            strategy = "mode_imputation"

        transformations.append(
            {
                "step_order": step_order,
                "step": "handle_missing_values",
                "details": {
                    "column": col,
                    "strategy": strategy,
                    "imputed_count": missing_count,
                    "fill_value": _to_serializable(fill_value),
                },
            }
        )
        step_order += 1

    for col in cleaned_df.columns.tolist():
        series = cleaned_df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue

        non_null = series.dropna()
        if len(non_null) < 8 or non_null.nunique() <= 1:
            continue

        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        clipped = non_null.clip(lower, upper)
        outlier_count = int((non_null != clipped).sum())
        if outlier_count == 0:
            continue

        cleaned_df[col] = series.clip(lower, upper)
        transformations.append(
            {
                "step_order": step_order,
                "step": "handle_outliers",
                "details": {
                    "column": col,
                    "method": "iqr_clip",
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "affected_rows": outlier_count,
                },
            }
        )
        step_order += 1

    for col in audit.get("column_types", {}).get("categorical", []):
        if col not in cleaned_df.columns:
            continue

        series = cleaned_df[col].astype(str)
        unique_values = sorted(series.dropna().unique().tolist())
        unique_count = len(unique_values)

        if unique_count <= 6:
            dummies = pd.get_dummies(series, prefix=f"{col}__oh", dtype=int)
            if not dummies.empty:
                cleaned_df = pd.concat([cleaned_df, dummies], axis=1)
                transformations.append(
                    {
                        "step_order": step_order,
                        "step": "encode_categorical_one_hot",
                        "details": {
                            "column": col,
                            "created_columns": dummies.columns.tolist(),
                            "unique_count": unique_count,
                        },
                    }
                )
                step_order += 1
        else:
            mapping = {val: idx for idx, val in enumerate(unique_values)}
            encoded_col = f"{col}__label"
            cleaned_df[encoded_col] = series.map(mapping).astype("Int64")
            transformations.append(
                {
                    "step_order": step_order,
                    "step": "encode_categorical_label",
                    "details": {
                        "column": col,
                        "target_column": encoded_col,
                        "unique_count": unique_count,
                        "mapping_sample": dict(list(mapping.items())[:20]),
                    },
                }
            )
            step_order += 1

    original_numerical_cols = [
        col for col in audit.get("column_types", {}).get("numerical", []) if col in cleaned_df.columns
    ]
    for col in original_numerical_cols:
        series = cleaned_df[col]
        if series.nunique(dropna=True) <= 1:
            continue

        mean_val = float(series.mean())
        std_val = float(series.std(ddof=0))
        if std_val == 0:
            continue

        z_col = f"{col}__zscore"
        cleaned_df[z_col] = ((series - mean_val) / std_val).round(6)
        transformations.append(
            {
                "step_order": step_order,
                "step": "normalize_numeric_zscore",
                "details": {
                    "column": col,
                    "target_column": z_col,
                    "mean": mean_val,
                    "std": std_val,
                },
            }
        )
        step_order += 1

    final_column_metadata = {}
    for col in cleaned_df.columns:
        final_column_metadata[str(col)] = {
            "dtype": str(cleaned_df[col].dtype),
            "semantic_type": _column_semantic_type(cleaned_df[col]),
        }

    summary = {
        "initial_rows": int(audit.get("row_count", len(df))),
        "final_rows": int(len(cleaned_df)),
        "initial_columns": int(audit.get("column_count", len(df.columns))),
        "final_columns": int(len(cleaned_df.columns)),
        "transformations_count": int(len(transformations)),
    }

    return cleaned_df, {"column_metadata": final_column_metadata, "summary": summary}, transformations


def _persist_preprocessing_logs(
    conn: sqlite3.Connection,
    table_name: str,
    audit: dict,
    final_metadata: dict,
    transformations: list[dict],
) -> None:
    now = datetime.now().isoformat()
    conn.execute("DELETE FROM transformation_log WHERE table_name = ?", (table_name,))

    for item in transformations:
        conn.execute(
            """
            INSERT INTO transformation_log (table_name, step_order, step_name, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                table_name,
                int(item.get("step_order", 0)),
                str(item.get("step", "unknown_step")),
                _safe_json_dumps(item.get("details", {})),
                now,
            ),
        )

    semantic_types = {
        col: details.get("semantic_type", "categorical")
        for col, details in final_metadata.get("column_metadata", {}).items()
    }
    conn.execute(
        """
        INSERT INTO preprocessing_metadata (
            table_name, audit_json, column_types_json, transformations_json, updated_at
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(table_name) DO UPDATE SET
            audit_json=excluded.audit_json,
            column_types_json=excluded.column_types_json,
            transformations_json=excluded.transformations_json,
            updated_at=excluded.updated_at
        """,
        (
            table_name,
            _safe_json_dumps(audit),
            _safe_json_dumps(semantic_types),
            _safe_json_dumps(transformations),
            now,
        ),
    )


def _dtype_label(series: pd.Series) -> str:
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "DATETIME"
    return "TEXT"


def _infer_possible_primary_keys(df: pd.DataFrame) -> list[str]:
    candidates = []
    for col in df.columns:
        non_null = df[col].notna().all()
        unique = df[col].nunique(dropna=True) == len(df)
        id_name = col.lower() in {"id", "uuid"} or col.lower().endswith("_id")
        if non_null and unique and (id_name or df[col].dtype in ["int64", "Int64", "object"]):
            candidates.append(col)
    return candidates


def _detect_domain(schema_payload: dict) -> str:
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


def _infer_relationships(conn: sqlite3.Connection, user_tables: list[str]) -> list[dict]:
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


def ingest_and_register_files(uploaded_files, db_path: str = DB_PATH) -> dict:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    _ensure_metadata_tables(conn)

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
            audit = run_initial_data_audit(df=df, table_name=table_name)
            cleaned_df, final_metadata, transformations = run_data_preprocessing(df=df, audit=audit)

            # Persist deterministic, cleaned dataset for all downstream operations.
            cleaned_df.to_sql(table_name, conn, if_exists="replace", index=False)
            _persist_preprocessing_logs(
                conn=conn,
                table_name=table_name,
                audit=audit,
                final_metadata=final_metadata,
                transformations=transformations,
            )

            possible_pks = _infer_possible_primary_keys(cleaned_df)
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
                        _dtype_label(series),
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

    user_tables = get_available_user_tables(db_path, conn=conn)
    schema_payload = get_schema_payload(db_path, allowed_tables=user_tables, conn=conn)
    domain = _detect_domain(schema_payload)

    conn.execute("UPDATE table_metadata SET domain_hint = ?", (domain,))
    relationships = _infer_relationships(conn, user_tables)
    conn.close()

    return {
        "tables": ingested_tables,
        "errors": errors,
        "domain": domain,
        "relationships": relationships,
        "preprocessing_reports": preprocessing_reports,
    }


def get_available_user_tables(db_path: str = DB_PATH, conn: sqlite3.Connection | None = None) -> list[str]:
    owns_connection = conn is None
    if owns_connection:
        conn = sqlite3.connect(db_path)

    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        return [r[0] for r in rows if r[0] not in EXCLUDED_TABLES]
    finally:
        if owns_connection:
            conn.close()


def get_schema_payload(
    db_path: str = DB_PATH,
    allowed_tables: list[str] | None = None,
    conn: sqlite3.Connection | None = None,
) -> dict:
    owns_connection = conn is None
    if owns_connection:
        conn = sqlite3.connect(db_path)
    _ensure_metadata_tables(conn)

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
        payload["domain"] = _detect_domain(payload)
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


def _new_llm(temperature: float, max_tokens: int):
    if "GROQ_API_KEY" not in os.environ:
        return None
    return ChatGroq(model="llama-3.1-8b-instant", temperature=temperature, max_tokens=max_tokens)


class PromptAgent:
    def __init__(self):
        self.llm = _new_llm(temperature=0.1, max_tokens=900)

    def _build_base_sql_prompt(self, schema_payload: dict, domain: str) -> str:
        schema_context = schema_context_from_payload(schema_payload)
        table_scope = ", ".join(t["table_name"] for t in schema_payload.get("tables", [])) or "none"

        return f"""You are SQL Agent for SQLite analytics.
Domain: {domain}
Available tables: {table_scope}

DATABASE SCHEMA (authoritative; use exact names only):
{schema_context}

RULES:
1. Generate ONLY valid SQLite syntax.
2. Return ONLY one SQL query (no explanation text).
3. Use ONLY columns/tables present in DATABASE SCHEMA.
4. If the user asks for unavailable fields (for example month, region, sales) do NOT invent them.
5. When unavailable fields are requested, answer with the closest valid analysis using available columns.
6. Use JOIN only when keys/relationships support it.
7. For ranking/top-N requests, use ORDER BY ... DESC and LIMIT.
"""

    def _build_base_analysis_prompt(self, domain: str) -> str:
        return f"""You are Analysis Agent for tabular data.
Domain: {domain}

Behavior:
1. Explain trends and anomalies with concrete numbers.
2. If domain is finance, prioritize revenue/cost/profit trends.
3. If domain is healthcare, prioritize patient/risk pattern observations without diagnosis.
4. If domain is general, provide statistical summaries and correlations.
5. Keep recommendations practical and data-grounded.
"""

    def generate(self, user_query: str, schema_payload: dict) -> dict:
        domain = schema_payload.get("domain", "general")
        schema_context = schema_context_from_payload(schema_payload)
        default_sql_prompt = self._build_base_sql_prompt(schema_payload=schema_payload, domain=domain)
        default_analysis_prompt = self._build_base_analysis_prompt(domain=domain)

        if self.llm is None:
            return {
                "domain": domain,
                "sql_prompt": default_sql_prompt,
                "analysis_prompt": default_analysis_prompt,
            }

        prompt_request = f"""
Create two system prompts for agents based on this context.

User Question:
{user_query}

Domain Guess:
{domain}

Schema Context:
{schema_context}

Return exactly this format:
SQL_PROMPT:\n<text>\nANALYSIS_PROMPT:\n<text>
"""

        response = self.llm.invoke([
            SystemMessage(
                content="You are Prompt Agent. Produce concise, high-quality, domain-adaptive prompts for SQL and analysis agents."
            ),
            HumanMessage(content=prompt_request),
        ]).content

        sql_prompt = default_sql_prompt
        analysis_prompt = default_analysis_prompt
        if "SQL_PROMPT:" in response and "ANALYSIS_PROMPT:" in response:
            first = response.split("SQL_PROMPT:", 1)[1]
            sql_part, analysis_part = first.split("ANALYSIS_PROMPT:", 1)
            # Keep immutable schema/rules block and append model guidance.
            sql_prompt = default_sql_prompt + "\n\nAdditional guidance:\n" + sql_part.strip()
            analysis_prompt = analysis_part.strip()

        return {
            "domain": domain,
            "sql_prompt": sql_prompt,
            "analysis_prompt": analysis_prompt,
        }


def build_prompt_pack_for_schema(
    db_path: str = DB_PATH,
    allowed_tables: list[str] | None = None,
) -> dict:
    """Run Prompt Agent once for the current uploaded schema and return stable prompts."""
    schema_payload = get_schema_payload(db_path=db_path, allowed_tables=allowed_tables)
    agent = PromptAgent()
    prompt_pack = agent.generate(
        user_query="Build stable SQL and analysis prompts for this uploaded schema.",
        schema_payload=schema_payload,
    )
    prompt_pack["schema_payload"] = schema_payload
    return prompt_pack


FORBIDDEN_KEYWORDS = [
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
]


STRICT_SQL_OUTPUT_RULES = """Output constraints:
1. Return only a single SQLite query.
2. No explanation text.
3. No markdown, no code fences, no comments.
4. Query must start with SELECT or WITH.
"""

STRICT_ANALYSIS_OUTPUT_RULES = """Output constraints:
1. Do NOT output SQL queries.
2. Do NOT suggest SQL snippets.
3. Use only the provided query results and statistics.
4. If requested fields are missing, state that briefly and still summarize what is available.
5. Keep response as plain analytical text only.
"""


def get_four_agent_prompts(prompt_pack: dict, schema_payload: dict) -> dict:
    """Expose all pipeline prompts/messages in a UI-friendly structure."""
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


def _extract_sql_statement(raw_output: str) -> str:
    """Extract first SQL statement from model output and drop surrounding prose."""
    text = (raw_output or "").strip()
    text = text.replace("```sql", "").replace("```", "").strip()

    match = re.search(r"(?is)\b(with|select)\b", text)
    if not match:
        return text

    sql_candidate = text[match.start():].strip()
    semicolon_index = sql_candidate.find(";")
    if semicolon_index != -1:
        sql_candidate = sql_candidate[:semicolon_index]

    return sql_candidate.strip()


def _normalize_sql_tokens(sql_query: str) -> str:
    """Normalize common non-SQL unicode operators into SQLite-friendly tokens."""
    return (
        (sql_query or "")
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace("≠", "!=")
    )


def _contains_sql_like_text(text: str) -> bool:
    if not text:
        return False
    sql_markers = [
        r"(?im)^\s*select\b",
        r"(?im)^\s*with\b",
        r"(?im)^\s*from\b",
        r"(?im)^\s*join\b",
        r"(?im)^\s*group\s+by\b",
        r"(?im)^\s*order\s+by\b",
        r"(?im)^\s*where\b",
    ]
    return any(re.search(pat, text) for pat in sql_markers)


def _strip_sql_like_lines(text: str) -> str:
    if not text:
        return text
    cleaned = re.sub(r"(?is)```.*?```", "", text)
    lines = cleaned.splitlines()
    out = []
    sql_line = re.compile(r"(?i)^\s*(select|with|from|join|where|group\s+by|order\s+by|having|union|limit)\b")
    for line in lines:
        if sql_line.search(line):
            continue
        out.append(line)
    return "\n".join(out).strip()


def _fallback_analysis_from_df(df: pd.DataFrame, domain: str) -> str:
    row_count = len(df)
    col_count = len(df.columns)
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    lines = [
        f"Returned {row_count} row(s) across {col_count} column(s).",
    ]

    if numeric_cols:
        lines.append("Numeric summary:")
        for col in numeric_cols[:5]:
            mean_val = df[col].mean()
            min_val = df[col].min()
            max_val = df[col].max()
            lines.append(f"- {col}: mean={mean_val:.2f}, min={min_val:.2f}, max={max_val:.2f}")

    top_cat_cols = [c for c in df.columns if c not in numeric_cols][:3]
    for col in top_cat_cols:
        vc = df[col].astype(str).value_counts(dropna=False).head(3)
        if not vc.empty:
            lines.append(f"Top values for {col}: " + ", ".join([f"{idx} ({cnt})" for idx, cnt in vc.items()]))

    if domain == "healthcare":
        lines.append("These are descriptive data observations only and not medical advice.")

    return "\n".join(lines)


def _extract_referenced_tables(sql_query: str) -> set[str]:
    """Best-effort extraction of table names mentioned in FROM/JOIN clauses."""
    refs: set[str] = set()
    query = sql_query or ""
    pattern = re.compile(r"(?is)\b(?:from|join)\s+([\"\[]?[a-zA-Z_][\w$]*[\"\]]?)")
    for match in pattern.finditer(query):
        token = match.group(1)
        tail = query[match.end():]
        next_non_space = ""
        for ch in tail:
            if not ch.isspace():
                next_non_space = ch
                break

        # Ignore function calls such as "FROM strftime(...)" inside expressions.
        if next_non_space == "(":
            continue

        cleaned = token.strip().strip('"').strip("[").strip("]")
        if cleaned:
            refs.add(cleaned)
    return refs


def _extract_cte_names(sql_query: str) -> set[str]:
    """Extract CTE names from WITH clause definitions (best effort)."""
    text = sql_query or ""
    cte_pattern = re.compile(r"(?is)(?:\bwith\b|,)\s*([a-zA-Z_][\w$]*)\s+as\s*\(")
    return {name.strip() for name in cte_pattern.findall(text) if name.strip()}


def _validate_sql_tables(sql_query: str, schema_payload: dict) -> tuple[bool, set[str], set[str]]:
    available = {t["table_name"] for t in schema_payload.get("tables", [])}
    available_lower = {t.lower() for t in available}
    referenced = _extract_referenced_tables(sql_query)
    cte_names = _extract_cte_names(sql_query)
    cte_lower = {c.lower() for c in cte_names}

    invalid = {
        t
        for t in referenced
        if t.lower() not in available_lower and t.lower() not in cte_lower
    }
    return len(invalid) == 0, invalid, available


def _find_cte_table_collisions(sql_query: str, schema_payload: dict) -> set[str]:
    """Detect CTE names that collide with physical table names (SQLite circular reference risk)."""
    available = {t["table_name"] for t in schema_payload.get("tables", [])}
    available_lower = {t.lower() for t in available}
    cte_names = _extract_cte_names(sql_query)
    collisions = {cte for cte in cte_names if cte.lower() in available_lower}
    return collisions


def is_safe_readonly_sql(sql_query: str) -> bool:
    cleaned = sql_query.strip().strip(";")
    upper = cleaned.upper()
    if ";" in cleaned:
        return False
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return False
    if any(keyword in upper for keyword in FORBIDDEN_KEYWORDS):
        return False
    return True


class SQLAgent:
    def __init__(self):
        self.llm = _new_llm(temperature=0.1, max_tokens=700)

    def generate_sql(self, user_query: str, sql_prompt: str, schema_payload: dict) -> str:
        if self.llm is None:
            return "SELECT 'Set GROQ_API_KEY to enable SQL generation.' AS message"

        table_names = [t["table_name"] for t in schema_payload.get("tables", [])]
        schema_guard = "\n".join(
            [
                "Hard table constraints:",
                "- You MUST use only these exact table names:",
                ", ".join(table_names) if table_names else "(none)",
                "- Do NOT invent tables.",
                "- If using CTEs, NEVER name a CTE the same as a physical table name.",
                "- Use <= and >= (never Unicode variants).",
            ]
        )

        strict_prompt = f"{STRICT_SQL_OUTPUT_RULES}\n\n{sql_prompt}"
        raw = self.llm.invoke([
            SystemMessage(content=f"{strict_prompt}\n\n{schema_guard}"),
            HumanMessage(content=user_query),
        ]).content

        return _normalize_sql_tokens(_extract_sql_statement(raw))

    def execute(self, db_path: str, sql_query: str) -> pd.DataFrame:
        conn = sqlite3.connect(db_path)
        try:
            return pd.read_sql_query(sql_query, conn)
        finally:
            conn.close()


class AnalysisAgent:
    def __init__(self):
        self.llm = _new_llm(temperature=0.35, max_tokens=1000)

    def analyze(
        self,
        user_query: str,
        sql_query: str,
        df: pd.DataFrame,
        domain: str,
        analysis_prompt: str,
    ) -> str:
        if df is None or df.empty:
            return "No rows returned for this question. Try broadening filters or using a different metric."

        if self.llm is None:
            if domain == "finance":
                return "Financial summary generated from returned rows. Add GROQ_API_KEY for richer narrative insights."
            if domain == "healthcare":
                return "Healthcare summary generated from returned rows. Add GROQ_API_KEY for richer pattern insights."
            return "General statistical summary generated from returned rows. Add GROQ_API_KEY for richer analysis."

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        stats_text = ""
        if numeric_cols and len(df) > 1:
            stats_text = df[numeric_cols].describe().to_string()

        result_preview = df.head(10).to_string(index=False)
        user_payload = f"""
User question:
{user_query}

SQL executed:
{sql_query}

Rows returned: {len(df)}

Preview:
{result_preview}

Statistics:
{stats_text if stats_text else 'Not enough numeric data for descriptive statistics.'}
"""
        strict_system = f"{analysis_prompt}\n\n{STRICT_ANALYSIS_OUTPUT_RULES}"
        first_pass = self.llm.invoke([
            SystemMessage(content=strict_system),
            HumanMessage(content=user_payload),
        ]).content

        first_pass = _strip_sql_like_lines(first_pass)
        if not _contains_sql_like_text(first_pass) and first_pass.strip():
            return first_pass

        rewrite_prompt = (
            "Rewrite the analysis as plain insights only. "
            "Do not include SQL, query templates, or code-like text."
        )
        second_pass = self.llm.invoke([
            SystemMessage(content=strict_system),
            HumanMessage(content=f"{user_payload}\n\n{rewrite_prompt}"),
        ]).content
        second_pass = _strip_sql_like_lines(second_pass)

        if _contains_sql_like_text(second_pass) or not second_pass.strip():
            return _fallback_analysis_from_df(df=df, domain=domain)

        return second_pass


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

    sql_agent = SQLAgent()
    analysis_agent = AnalysisAgent()

    prompt_pack = prompt_pack_override or {}
    if not prompt_pack:
        prompt_agent = PromptAgent()
        prompt_pack = prompt_agent.generate(user_query=user_query, schema_payload=schema_payload)

    prompt_pack.setdefault("domain", schema_payload.get("domain", "general"))
    if not prompt_pack.get("sql_prompt") or not prompt_pack.get("analysis_prompt"):
        prompt_agent = PromptAgent()
        prompt_pack = prompt_agent.generate(user_query=user_query, schema_payload=schema_payload)

    sql_query = sql_agent.generate_sql(
        user_query=user_query,
        sql_prompt=prompt_pack["sql_prompt"],
        schema_payload=schema_payload,
    )

    valid_tables, invalid_tables, available_tables = _validate_sql_tables(sql_query, schema_payload)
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

    collisions = _find_cte_table_collisions(sql_query, schema_payload)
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

    valid_tables, invalid_tables, available_tables = _validate_sql_tables(sql_query, schema_payload)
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

    collisions = _find_cte_table_collisions(sql_query, schema_payload)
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

            valid_tables, invalid_tables, available_tables = _validate_sql_tables(repaired_sql, schema_payload)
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
    