import sys, os
sys.path.insert(0, "e:/AI_Agent/Finance_data_analysis")
from pipeline.config import DB_PATH
import sqlite3

conn = sqlite3.connect(DB_PATH)

# Get all user tables
tables = [r[0] for r in conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall() if r[0] not in ('sqlite_sequence','app_logs','table_metadata','column_metadata',
    'relationship_metadata','preprocessing_metadata','transformation_log',
    'dataset_registry','query_cache','pipeline_logs')]

print(f"User tables: {tables}\n")

# Show columns per table
table_cols = {}
for t in tables:
    cols_info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
    col_names = [c[1] for c in cols_info]
    # Filter out generated columns
    original_cols = [c for c in col_names if '__' not in c]
    table_cols[t] = set(original_cols)
    print(f"Table: {t} ({len(col_names)} total cols, {len(original_cols)} original)")
    for c in cols_info:
        tag = " [GENERATED]" if "__" in c[1] else ""
        print(f"  {c[1]} ({c[2]}){tag}")
    print()

# Cross-table analysis
if len(tables) > 1:
    print("=== CROSS-TABLE ANALYSIS ===")
    for i in range(len(tables)):
        for j in range(i+1, len(tables)):
            t1, t2 = tables[i], tables[j]
            shared = table_cols[t1] & table_cols[t2]
            print(f"\n{t1} <-> {t2}:")
            print(f"  Shared columns: {sorted(shared) if shared else 'NONE'}")
            print(f"  Only in {t1}: {sorted(table_cols[t1] - table_cols[t2])}")
            print(f"  Only in {t2}: {sorted(table_cols[t2] - table_cols[t1])}")

conn.close()
