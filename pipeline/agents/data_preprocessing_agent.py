import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd


class DataPreprocessingAgent:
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
            semantic_type = self._column_semantic_type(series)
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

    def run_data_preprocessing(self, df: pd.DataFrame, audit: dict) -> tuple[pd.DataFrame, dict, list[dict]]:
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
                        "fill_value": self._to_serializable(fill_value),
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
                "semantic_type": self._column_semantic_type(cleaned_df[col]),
            }

        summary = {
            "initial_rows": int(audit.get("row_count", len(df))),
            "final_rows": int(len(cleaned_df)),
            "initial_columns": int(audit.get("column_count", len(df.columns))),
            "final_columns": int(len(cleaned_df.columns)),
            "transformations_count": int(len(transformations)),
        }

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
