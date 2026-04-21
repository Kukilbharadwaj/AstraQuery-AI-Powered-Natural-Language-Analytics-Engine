import sys, os
sys.path.insert(0, "e:/AI_Agent/Finance_data_analysis")
from pipeline.dataset_registry import get_all_registered_tables, sync_registry_with_db
from pipeline.config import DB_PATH
print("DB_PATH:", DB_PATH)
print("DB exists:", os.path.isfile(DB_PATH))

try:
    count = sync_registry_with_db()
    print("Synced tables:", count)
except Exception as e:
    print("Sync FAILED:", type(e).__name__, e)

try:
    tables = get_all_registered_tables()
    print("Registered:", len(tables))
    for t in tables:
        print(" ", t)
except Exception as e:
    print("Get tables FAILED:", type(e).__name__, e)
