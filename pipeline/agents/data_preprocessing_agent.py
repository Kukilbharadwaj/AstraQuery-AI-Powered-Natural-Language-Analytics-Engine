"""Data Preprocessing Agent.

Performs deterministic, AI-guided preprocessing on uploaded datasets:
- Initial data audit (missing values, duplicates, anomalies, column types)
- Cleaning pipeline (imputation, dedup, outlier handling, encoding, normalization)
- Transformation logging for full reproducibility

All steps are logged and persisted to SQLite for downstream agents.
"""

import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from pipeline.llm_client import new_llm, invoke_llm
from pipeline.config import LLM_PROMPT_TEMPERATURE, LLM_PROMPT_MAX_TOKENS
from pipeline.pipeline_logger import get_pipeline_logger

logger = get_pipeline_logger("data_preprocessing")


PREPROCESSING_SYSTEM_PROMPT = """You are an expert Data Preprocessing Advisor for tabular datasets.

Your role is to analyze the data audit report and recommend the BEST preprocessing strategy.

You must respond in EXACTLY this format (no extra text):

MISSING_STRATEGY:
- column_name: strategy (median|mean|mode|zero|drop_row|unknown)

OUTLIER_STRATEGY:
- column_name: method (iqr_clip|zscore_clip|none)

ENCODING_STRATEGY:
- column_name: method (one_hot|label|none)

NORMALIZATION_STRATEGY:
- column_name: method (zscore|minmax|none)

COLUMNS_TO_DROP:
- column_name (only constant columns or columns with >95% missing)

IMPORTANT RULES:
1. For continuous numeric columns with <10% missing: recommend 'median'
2. For continuous numeric columns with 10-50% missing: recommend 'mean'
3. For numeric columns with >50% missing: recommend 'drop_row'
4. CRITICAL: If a numeric column acts like a boolean or category (e.g. min=0 and max=1, or name implies category like Sex/Status): recommend 'mode' or 'zero'. Do NOT recommend mean/median for binary/categorical numeric columns!
5. For categorical text columns: recommend 'mode' (fallback: 'unknown')
6. For ID/primary key columns: never encode, never normalize
7. For categorical with <=6 unique values: one_hot encoding
8. For categorical with >6 unique values: label encoding
9. For high-cardinality text columns (>50% unique): no encoding
10. For numeric columns: zscore normalization
11. Only drop columns that are constant (1 unique value) or >95% missing
"""


class DataPreprocessingAgent:
    def __init__(self):
        self.llm = new_llm(temperature=LLM_PROMPT_TEMPERATURE, max_tokens=LLM_PROMPT_MAX_TOKENS)

    def _to_serializable(self, value):
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return value.item()
        if isinstance(value, (pd.Timestamp, datetime)):
            return value.isoformat()
        if pd.isna(value):
            return None
        return value

    def _safe_json_dumps(self, data: dict | list) -> str:
        return json.dumps(data, default=self._to_serializable, ensure_ascii=True, sort_keys=True)

    def _column_semantic_type(self, series: pd.Series) -> str:
        if pd.api.types.is_numeric_dtype(series):
            return "numerical"
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        return "categorical"

    def run_initial_data_audit(self, df: pd.DataFrame, table_name: str) -> dict:
        """Perform comprehensive data quality audit."""
        logger.info("Starting data audit for table '%s' (%d rows, %d cols)", table_name, len(df), len(df.columns))

        total_rows = len(df)
        missing_report = []
        dtype_map = {}
        column_types = {"categorical": [], "numerical": [], "datetime": []}
        anomalies = {"constant_columns": [], "high_cardinality_columns": [], "high_missing_columns": []}

        for col in df.columns:
            series = df[col]
            missing_count = int(series.isna().sum())
            missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
            unique_count = int(series.nunique(dropna=True))

            missing_report.append({
                "column": str(col),
                "missing_count": missing_count,
                "missing_percentage": missing_pct,
            })

            dtype_map[str(col)] = str(series.dtype)
            semantic_type = self._column_semantic_type(series)
            column_types[semantic_type].append(str(col))

            if unique_count <= 1:
                anomalies["constant_columns"].append(str(col))

            if missing_pct > 50:
                anomalies["high_missing_columns"].append(str(col))

            if semantic_type == "categorical":
                threshold = max(50, int(total_rows * 0.6))
                if unique_count >= threshold:
                    anomalies["high_cardinality_columns"].append(str(col))

        # Statistical summary for numeric columns
        numeric_summary = {}
        for col in column_types["numerical"]:
            series = df[col].dropna()
            if len(series) > 0:
                numeric_summary[col] = {
                    "mean": round(float(series.mean()), 4),
                    "median": round(float(series.median()), 4),
                    "std": round(float(series.std()), 4),
                    "min": round(float(series.min()), 4),
                    "max": round(float(series.max()), 4),
                    "skewness": round(float(series.skew()), 4) if len(series) > 2 else 0.0,
                }

        audit = {
            "table_name": table_name,
            "row_count": total_rows,
            "column_count": int(len(df.columns)),
            "missing_values": missing_report,
            "column_types": column_types,
            "dtypes": dtype_map,
            "duplicate_rows": int(df.duplicated().sum()),
            "anomalies": anomalies,
            "numeric_summary": numeric_summary,
        }

        logger.info(
            "Audit complete: %d duplicates, %d constant cols, %d high-missing cols",
            audit["duplicate_rows"],
            len(anomalies["constant_columns"]),
            len(anomalies["high_missing_columns"]),
        )
        return audit

    def _get_ai_preprocessing_advice(self, audit: dict) -> dict | None:
        """Ask LLM for optimal preprocessing strategy based on audit."""
        if self.llm is None:
            logger.info("No LLM available, using deterministic defaults")
            return None

        audit_summary = []
        audit_summary.append(f"Table: {audit['table_name']}")
        audit_summary.append(f"Rows: {audit['row_count']}, Columns: {audit['column_count']}")
        audit_summary.append(f"Duplicates: {audit['duplicate_rows']}")
        audit_summary.append(f"\nColumn types:")
        for ctype, cols in audit["column_types"].items():
            if cols:
                audit_summary.append(f"  {ctype}: {', '.join(cols[:15])}")

        audit_summary.append(f"\nMissing values:")
        for item in audit["missing_values"]:
            if item["missing_count"] > 0:
                audit_summary.append(f"  {item['column']}: {item['missing_percentage']}% missing ({item['missing_count']} rows)")

        audit_summary.append(f"\nAnomalies:")
        for anomaly_type, cols in audit["anomalies"].items():
            if cols:
                audit_summary.append(f"  {anomaly_type}: {', '.join(cols)}")

        if audit.get("numeric_summary"):
            audit_summary.append(f"\nNumeric column stats:")
            for col, stats in list(audit["numeric_summary"].items())[:10]:
                audit_summary.append(
                    f"  {col}: mean={stats['mean']}, std={stats['std']}, "
                    f"min={stats['min']}, max={stats['max']}, skew={stats['skewness']}"
                )

        try:
            response = invoke_llm(self.llm, [
                SystemMessage(content=PREPROCESSING_SYSTEM_PROMPT),
                HumanMessage(content="\n".join(audit_summary)),
            ])
            logger.info("AI preprocessing advice received (%d chars)", len(response))
            return {"raw_advice": response}
        except Exception as exc:
            logger.warning("AI preprocessing advice failed: %s, using defaults", exc)
            return None

    def run_data_preprocessing(self, df: pd.DataFrame, audit: dict) -> tuple[pd.DataFrame, dict, list[dict]]:
        """Execute full preprocessing pipeline with AI-guided strategy."""
        logger.info("Starting preprocessing for '%s'", audit.get("table_name", "unknown"))

        cleaned_df = df.copy()
        transformations = []
        step_order = 1

        # Get AI advice (optional enhancement)
        ai_advice = self._get_ai_preprocessing_advice(audit)
        if ai_advice:
            logger.info("Using AI-guided preprocessing strategy")

        # --- Step 1: Remove duplicates ---
        duplicate_count = int(cleaned_df.duplicated().sum())
        if duplicate_count > 0:
            cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
            transformations.append({
                "step_order": step_order,
                "step": "remove_duplicates",
                "details": {"rows_removed": duplicate_count},
            })
            logger.info("Removed %d duplicate rows", duplicate_count)
            step_order += 1

        # Parse AI advice for MISSING_STRATEGY
        missing_strategies = {}
        if ai_advice and "raw_advice" in ai_advice:
            lines = ai_advice["raw_advice"].split("\n")
            in_missing = False
            for line in lines:
                line = line.strip()
                if not line: continue
                if line.endswith(":"):
                    if "MISSING_STRATEGY" in line:
                        in_missing = True
                    else:
                        in_missing = False
                elif in_missing and line.startswith("-"):
                    parts = line.strip("- ").split(":")
                    if len(parts) >= 2:
                        cname = parts[0].strip()
                        strat = parts[1].strip().lower()
                        missing_strategies[cname] = strat

        # --- Step 2: Handle missing values (column-by-column) ---
        for item in audit.get("missing_values", []):
            col = item["column"]
            if col not in cleaned_df.columns:
                continue

            series = cleaned_df[col]
            missing_count = int(series.isna().sum())
            if missing_count == 0:
                continue

            missing_pct = item.get("missing_percentage", 0)
            
            # AI Strategy Override, fallback to heuristic
            ai_strat = missing_strategies.get(col, "")
            
            if pd.api.types.is_numeric_dtype(series):
                if "mode" in ai_strat:
                    mode_series = series.mode(dropna=True)
                    fill_value = float(mode_series.iloc[0]) if not mode_series.empty else 0.0
                    strategy = "mode_imputation (ai_guided)"
                elif "zero" in ai_strat:
                    fill_value = 0.0
                    strategy = "zero_fill (ai_guided)"
                elif "mean" in ai_strat:
                    fill_value = float(series.mean()) if not series.dropna().empty else 0.0
                    strategy = "mean_imputation (ai_guided)"
                elif "median" in ai_strat:
                    fill_value = float(series.median()) if not series.dropna().empty else 0.0
                    strategy = "median_imputation (ai_guided)"
                else: 
                    # Fallback Heuristic
                    if missing_pct < 10:
                        fill_value = float(series.median()) if not series.dropna().empty else 0.0
                        strategy = "median_imputation"
                    elif missing_pct <= 50:
                        fill_value = float(series.mean()) if not series.dropna().empty else 0.0
                        strategy = "mean_imputation"
                    else:
                        fill_value = 0.0
                        strategy = "zero_fill_high_missing"
                cleaned_df[col] = series.fillna(fill_value)
            else:
                if "unknown" in ai_strat:
                    fill_value = "UNKNOWN"
                    strategy = "unknown_imputation (ai_guided)"
                else:
                    mode_series = series.mode(dropna=True)
                    fill_value = mode_series.iloc[0] if not mode_series.empty else "UNKNOWN"
                    strategy = "mode_imputation (ai_guided)" if "mode" in ai_strat else "mode_imputation"
                cleaned_df[col] = series.fillna(fill_value)

            transformations.append({
                "step_order": step_order,
                "step": "handle_missing_values",
                "details": {
                    "column": col,
                    "strategy": strategy,
                    "imputed_count": missing_count,
                    "missing_percentage": missing_pct,
                    "fill_value": self._to_serializable(fill_value),
                },
            })
            step_order += 1

        # --- Step 3: Handle outliers (IQR clipping on numeric columns) ---
        for col in cleaned_df.columns.tolist():
            series = cleaned_df[col]
            if not pd.api.types.is_numeric_dtype(series):
                continue

            non_null = series.dropna()
            if len(non_null) < 8 or non_null.nunique() <= 1:
                continue

            # Skip binary/boolean-like columns
            if set(non_null.unique()).issubset({0, 1, 0.0, 1.0}):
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
            transformations.append({
                "step_order": step_order,
                "step": "handle_outliers",
                "details": {
                    "column": col,
                    "method": "iqr_clip",
                    "lower_bound": round(lower, 4),
                    "upper_bound": round(upper, 4),
                    "affected_rows": outlier_count,
                },
            })
            step_order += 1

        # --- Step 4: Encode categorical columns ---
        high_cardinality = set(audit.get("anomalies", {}).get("high_cardinality_columns", []))
        for col in audit.get("column_types", {}).get("categorical", []):
            if col not in cleaned_df.columns:
                continue

            # Skip high-cardinality text columns (likely names/IDs/descriptions)
            if col in high_cardinality:
                logger.info("Skipping encoding for high-cardinality column '%s'", col)
                continue

            series = cleaned_df[col].astype(str)
            unique_values = sorted(series.dropna().unique().tolist())
            unique_count = len(unique_values)

            if unique_count <= 1:
                continue

            if unique_count <= 6:
                dummies = pd.get_dummies(series, prefix=f"{col}__oh", dtype=int)
                if not dummies.empty:
                    cleaned_df = pd.concat([cleaned_df, dummies], axis=1)
                    transformations.append({
                        "step_order": step_order,
                        "step": "encode_categorical_one_hot",
                        "details": {
                            "column": col,
                            "created_columns": dummies.columns.tolist(),
                            "unique_count": unique_count,
                        },
                    })
                    step_order += 1
            else:
                mapping = {val: idx for idx, val in enumerate(unique_values)}
                encoded_col = f"{col}__label"
                cleaned_df[encoded_col] = series.map(mapping).astype("Int64")
                transformations.append({
                    "step_order": step_order,
                    "step": "encode_categorical_label",
                    "details": {
                        "column": col,
                        "target_column": encoded_col,
                        "unique_count": unique_count,
                        "mapping_sample": dict(list(mapping.items())[:20]),
                    },
                })
                step_order += 1

        # --- Step 5: Normalize numeric columns (z-score) ---
        original_numerical_cols = [
            col for col in audit.get("column_types", {}).get("numerical", [])
            if col in cleaned_df.columns
        ]
        for col in original_numerical_cols:
            series = cleaned_df[col]
            if series.nunique(dropna=True) <= 1:
                continue

            # Skip binary columns
            if set(series.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
                continue

            mean_val = float(series.mean())
            std_val = float(series.std(ddof=0))
            if std_val == 0:
                continue

            z_col = f"{col}__zscore"
            cleaned_df[z_col] = ((series - mean_val) / std_val).round(6)
            transformations.append({
                "step_order": step_order,
                "step": "normalize_numeric_zscore",
                "details": {
                    "column": col,
                    "target_column": z_col,
                    "mean": round(mean_val, 4),
                    "std": round(std_val, 4),
                },
            })
            step_order += 1

        # --- Build final metadata ---
        final_column_metadata = {}
        for col in cleaned_df.columns:
            final_column_metadata[str(col)] = {
                "dtype": str(cleaned_df[col].dtype),
                "semantic_type": self._column_semantic_type(cleaned_df[col]),
            }

        summary = {
            "initial_rows": int(audit.get("row_count", len(df))),
            "final_rows": int(len(cleaned_df)),
            "initial_columns": int(audit.get("column_count", len(df.columns))),
            "final_columns": int(len(cleaned_df.columns)),
            "transformations_count": int(len(transformations)),
            "ai_guided": ai_advice is not None,
        }

        logger.info(
            "Preprocessing complete: %d→%d rows, %d→%d cols, %d transformations",
            summary["initial_rows"], summary["final_rows"],
            summary["initial_columns"], summary["final_columns"],
            summary["transformations_count"],
        )

        return cleaned_df, {"column_metadata": final_column_metadata, "summary": summary}, transformations

    def persist_preprocessing_logs(
        self,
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
                    self._safe_json_dumps(item.get("details", {})),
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
                self._safe_json_dumps(audit),
                self._safe_json_dumps(semantic_types),
                self._safe_json_dumps(transformations),
                now,
            ),
        )
        logger.info("Preprocessing logs persisted for '%s'", table_name)
