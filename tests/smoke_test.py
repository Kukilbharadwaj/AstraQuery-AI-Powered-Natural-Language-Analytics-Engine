"""Quick smoke test for all pipeline imports."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

print("Testing imports...")

try:
    from pipeline.config import DB_PATH, EXCLUDED_TABLES, LLM_MODEL
    print(f"  config: OK (model={LLM_MODEL})")
except Exception as e:
    print(f"  config: FAIL - {e}")

try:
    from pipeline.input_sanitizer import sanitize_user_query
    r = sanitize_user_query("test query")
    print(f"  input_sanitizer: OK (valid={r.is_valid})")
except Exception as e:
    print(f"  input_sanitizer: FAIL - {e}")

try:
    from pipeline.resilience import retry_with_backoff, with_timeout, CircuitBreaker
    print("  resilience: OK")
except Exception as e:
    print(f"  resilience: FAIL - {e}")

try:
    from pipeline.llm_client import new_llm, invoke_llm
    llm = new_llm(0.1, 100)
    print(f"  llm_client: OK (llm={'available' if llm else 'None'})")
except Exception as e:
    print(f"  llm_client: FAIL - {e}")

try:
    from pipeline.dataset_registry import get_all_registered_tables, compute_file_hash
    tables = get_all_registered_tables()
    print(f"  dataset_registry: OK ({len(tables)} registered)")
except Exception as e:
    print(f"  dataset_registry: FAIL - {e}")

try:
    from pipeline.result_validator import validate_query_results
    import pandas as pd
    v = validate_query_results(pd.DataFrame({"a": [1, 2]}), "test", "SELECT 1")
    print(f"  result_validator: OK (severity={v.severity})")
except Exception as e:
    print(f"  result_validator: FAIL - {e}")

try:
    from pipeline.pipeline_logger import get_pipeline_logger
    log = get_pipeline_logger("test")
    print("  pipeline_logger: OK")
except Exception as e:
    print(f"  pipeline_logger: FAIL - {e}")

try:
    from pipeline.health_check import check_pipeline_health
    h = check_pipeline_health()
    print(f"  health_check: OK ({h['summary'][:60]})")
except Exception as e:
    print(f"  health_check: FAIL - {e}")

try:
    from pipeline.sql_validation import is_safe_readonly_sql
    assert is_safe_readonly_sql("SELECT * FROM t") == True
    assert is_safe_readonly_sql("DROP TABLE t") == False
    assert is_safe_readonly_sql("SELECT load_extension('x')") == False
    print("  sql_validation: OK (all safety checks pass)")
except Exception as e:
    print(f"  sql_validation: FAIL - {e}")

try:
    from pipeline.agents import DataPreprocessingAgent, SQLGeneratorAgent, InsightGeneratorAgent, PromptCreationAgent
    print("  agents: OK (all 4 imported)")
except Exception as e:
    print(f"  agents: FAIL - {e}")

try:
    from pipeline.orchestrator import query_health_data, ingest_and_register_files
    print("  orchestrator: OK")
except Exception as e:
    print(f"  orchestrator: FAIL - {e}")

try:
    from pipeline.health_analyzer import (
        query_health_data, build_prompt_pack_for_schema, check_pipeline_health,
        get_all_registered_tables, sanitize_user_query
    )
    print("  health_analyzer (facade): OK")
except Exception as e:
    print(f"  health_analyzer: FAIL - {e}")

print("\n[OK] All import tests complete!")
