import streamlit as st
import pandas as pd
import sys
import os
import sqlite3
import hashlib
from datetime import datetime
import uuid
import glob

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.health_analyzer import (
    DB_PATH,
    build_prompt_pack_for_schema,
    check_pipeline_health,
    check_processed_table_in_sqlite,
    get_all_registered_tables,
    get_four_agent_prompts,
    get_preprocessing_info,
    get_schema_payload,
    get_table_preview_after_preprocessing,
    ingest_and_register_files,
    query_health_data,
)

# ---------------------------------------------------------------------------
# Logging table
# ---------------------------------------------------------------------------

def init_logging_table(db_path):
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS app_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_query TEXT,
                generated_sql TEXT,
                result_count INTEGER,
                error_message TEXT,
                execution_time_ms REAL,
                session_id TEXT
            )
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_timestamp ON app_logs(timestamp)
        ''')
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: Could not initialize logging table: {e}")


def log_query(db_path, user_query, generated_sql, result_count, error_message, execution_time_ms, session_id):
    """Log query details to database"""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO app_logs
            (timestamp, user_query, generated_sql, result_count, error_message, execution_time_ms, session_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            user_query,
            generated_sql,
            result_count,
            error_message,
            execution_time_ms,
            session_id
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: Could not log query: {e}")


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AstraQuery",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stTextArea textarea {
        font-size: 1.05rem;
    }
    .result-container {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin-top: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
    }
    /* Expander styling */
    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
    }
    div[data-testid="stExpander"]:hover {
        border-color: #1f77b4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    div[data-testid="stExpander"] summary {
        background-color: #f0f2f6;
        color: #0e1117 !important;
        font-weight: 500;
        padding: 0.75rem 1rem;
        border-radius: 8px;
    }
    div[data-testid="stExpander"] summary:hover {
        background-color: #e6e9ef;
        color: #1f77b4 !important;
    }
    div[data-testid="stExpander"] div[role="region"] {
        background-color: #ffffff;
        color: #0e1117;
        padding: 1rem;
    }
    div[data-testid="stExpander"] p,
    div[data-testid="stExpander"] span,
    div[data-testid="stExpander"] li {
        color: #0e1117 !important;
    }
    div[data-testid="stExpander"] code {
        background-color: #f0f2f6 !important;
        color: #d73a49 !important;
    }
    div[data-testid="stExpander"] pre {
        background-color: #f6f8fa !important;
    }
    div[data-testid="stExpander"] [data-testid="stDataFrame"],
    div[data-testid="stExpander"] table {
        background-color: white;
    }
    div[data-testid="stExpander"] table th {
        background-color: #f0f2f6 !important;
        color: #0e1117 !important;
        font-weight: 600;
    }
    div[data-testid="stExpander"] table td {
        color: #0e1117 !important;
    }
    .health-ok { color: #28a745; font-weight: 600; }
    .health-warn { color: #ffc107; font-weight: 600; }
    .health-bad { color: #dc3545; font-weight: 600; }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Initialize
# ---------------------------------------------------------------------------

@st.cache_resource
def global_app_init():
    data_dir = os.path.dirname(DB_PATH)
    for db_file in glob.glob(os.path.join(data_dir, "dynamic_data_*.db*")):
        try:
            os.remove(db_file)
        except Exception:
            pass
    return True

global_app_init()

class SessionDBCleanup:
    def __init__(self, db_path):
        self.db_path = db_path
    def __del__(self):
        try:
            if os.path.exists(self.db_path): os.remove(self.db_path)
            if os.path.exists(self.db_path + "-shm"): os.remove(self.db_path + "-shm")
            if os.path.exists(self.db_path + "-wal"): os.remove(self.db_path + "-wal")
        except Exception:
            pass

if 'session_db_path' not in st.session_state:
    sess_uuid = str(uuid.uuid4())
    data_dir = os.path.dirname(DB_PATH)
    session_db = os.path.join(data_dir, f"dynamic_data_{sess_uuid}.db")
    st.session_state.session_db_path = session_db
    st.session_state._cleanup_hook = SessionDBCleanup(session_db)

ACTIVE_DB_PATH = st.session_state.session_db_path

import gc
gc.collect()

# Single-user aggressive cleanup: Delete any DB file that is NOT the active one
data_dir = os.path.dirname(DB_PATH)
for db_file in glob.glob(os.path.join(data_dir, "dynamic_data_*.db*")):
    if not db_file.startswith(ACTIVE_DB_PATH):
        try:
            os.remove(db_file)
        except Exception:
            pass

init_logging_table(ACTIVE_DB_PATH)

if 'history' not in st.session_state:
    st.session_state.history = []
if 'session_id' not in st.session_state:
    st.session_state.session_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
if 'uploaded_table_name' not in st.session_state:
    st.session_state.uploaded_table_name = []
if 'uploaded_file_signature' not in st.session_state:
    st.session_state.uploaded_file_signature = None
if 'latest_schema_payload' not in st.session_state:
    st.session_state.latest_schema_payload = None
if 'latest_domain' not in st.session_state:
    st.session_state.latest_domain = "general"
if 'prompt_pack' not in st.session_state:
    st.session_state.prompt_pack = None
if 'four_agent_prompts' not in st.session_state:
    st.session_state.four_agent_prompts = {}
if 'mode' not in st.session_state:
    st.session_state.mode = "upload"
if 'is_default_dataset' not in st.session_state:
    st.session_state.is_default_dataset = False
# --- Auto-load existing tables on startup ---
# If no tables are loaded yet but the DB has user tables, auto-load them
if not st.session_state.uploaded_table_name:
    try:
        registered = get_all_registered_tables()
        if registered:
            table_names = [ds["table_name"] for ds in registered]
            schema_payload = get_schema_payload(ACTIVE_DB_PATH, allowed_tables=table_names)
            st.session_state.uploaded_table_name = table_names
            st.session_state.latest_schema_payload = schema_payload
            st.session_state.latest_domain = schema_payload.get("domain", "general")
            st.session_state.prompt_pack = build_prompt_pack_for_schema(
                db_path=ACTIVE_DB_PATH,
                allowed_tables=table_names,
            )
            st.session_state.four_agent_prompts = get_four_agent_prompts(
                prompt_pack=st.session_state.prompt_pack,
                schema_payload=schema_payload,
            )
    except Exception:
        pass  # If auto-load fails, user can still upload manually

# ---------------------------------------------------------------------------
# Sidebar: Pipeline Health + Data Mode Selection
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🔧 Pipeline Control")

    if st.button("🗑️ Clear Session DB (Reset)", help="Deletes the current session DB and resets the UI.", use_container_width=True):
        # Explicitly delete the localized session file
        try:
            if os.path.exists(ACTIVE_DB_PATH): os.remove(ACTIVE_DB_PATH)
            if os.path.exists(ACTIVE_DB_PATH + "-shm"): os.remove(ACTIVE_DB_PATH + "-shm")
            if os.path.exists(ACTIVE_DB_PATH + "-wal"): os.remove(ACTIVE_DB_PATH + "-wal")
        except Exception:
            pass
        
        st.session_state.clear()
        st.rerun()



# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.markdown('<h1 class="main-header">AstraQuery</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload CSV/XLSX/XLSM files, generate schema-aware SQL, and receive domain-adaptive insights</p>', unsafe_allow_html=True)
st.warning("⚠️ This analysis is AI-generated and may not be fully accurate. Please verify results before use.")
st.info("""
**⚠️ Disclaimer: This application uses a temporary, session-based database.**  
All uploaded or generated data is stored only for the duration of your session and is automatically deleted after the session ends or is reset.  
No data is permanently stored or shared across users.
""")

# ---------------------------------------------------------------------------
# Upload section (only in upload mode)
# ---------------------------------------------------------------------------

if st.session_state.mode == "upload":
    with st.container():
        st.markdown("### 📤 Upload Data Files")
        uploaded_files = st.file_uploader(
            "Choose up to 3 CSV/XLSX/XLSM files (Max 5MB each)",
            type=["csv", "xlsx", "xlsm"],
            accept_multiple_files=True,
            help="Upload up to 3 files (max 5MB each). Each file is stored as a separate SQLite table with metadata."
        )

        files_to_process = uploaded_files
        if uploaded_files:
            st.session_state.is_default_dataset = False

        if st.button("📥 Load Default Sample Dataset", help="Load predefined sample datasets if you don't have your own data."):
            import glob
            raw_dir = os.path.join(os.path.dirname(__file__), '..', 'Data', 'raw')
            default_files = glob.glob(os.path.join(raw_dir, '*.*'))
            
            if not default_files:
                st.error("No default datasets found in Data/raw/")
            else:
                class MockUploadedFile:
                    def __init__(self, path):
                        self.name = os.path.basename(path)
                        with open(path, "rb") as f:
                            self._data = f.read()
                        self.type = "application/vnd.ms-excel.sheet.macroEnabled.12" if path.endswith(".xlsm") else "text/csv"
                        self.size = len(self._data)
                    def getvalue(self):
                        return self._data
                
                files_to_process = [MockUploadedFile(p) for p in default_files]
                st.session_state.is_default_dataset = True

        if files_to_process:
            if len(files_to_process) > 3:
                st.error("⚠️ Maximum 3 files can be uploaded at once. Please remove some files.")
                st.stop()
                
            invalid_size_files = [f.name for f in files_to_process if getattr(f, 'size', len(f.getvalue())) > 5 * 1024 * 1024]
            if invalid_size_files:
                st.error(f"⚠️ The following files exceed the 5MB size limit: {', '.join(invalid_size_files)}. Please upload smaller files.")
                st.stop()

            signature_source = "".join(
                f"{f.name}:{hashlib.md5(f.getvalue()).hexdigest()}" for f in files_to_process
            )
            file_signature = hashlib.md5(signature_source.encode("utf-8")).hexdigest()
            if st.session_state.uploaded_file_signature != file_signature:
                try:
                    with st.spinner("Processing files... (AI-guided preprocessing)"):
                        result = ingest_and_register_files(files_to_process, db_path=ACTIVE_DB_PATH)
                    st.session_state.uploaded_table_name = result["tables"]
                    st.session_state.uploaded_file_signature = file_signature
                    schema_payload = get_schema_payload(ACTIVE_DB_PATH)
                    st.session_state.latest_schema_payload = schema_payload
                    st.session_state.latest_domain = result.get("domain", "general")

                    with st.spinner("Generating agent prompts..."):
                        st.session_state.prompt_pack = build_prompt_pack_for_schema(
                            db_path=ACTIVE_DB_PATH,
                            allowed_tables=st.session_state.uploaded_table_name,
                        )
                        st.session_state.four_agent_prompts = get_four_agent_prompts(
                            prompt_pack=st.session_state.prompt_pack,
                            schema_payload=schema_payload,
                        )

                    if result["tables"]:
                        new_tables = [t for t in result["tables"] if t not in result.get("skipped", [])]
                        skipped = result.get("skipped", [])
                        if new_tables:
                            st.success(f"✅ New tables ingested: {', '.join(new_tables)}")
                        if skipped:
                            st.info(f"♻️ Already registered (skipped re-ingestion): {', '.join(skipped)}")

                    if result["errors"]:
                        for error_text in result["errors"]:
                            st.warning(error_text)

                    if result.get("relationships"):
                        st.info(
                            f"🔗 Detected {len(result['relationships'])} possible inter-table relationship(s)."
                        )
                except Exception as e:
                    st.session_state.uploaded_table_name = []
                    st.error(f"Could not process uploaded files: {str(e)}")

# ---------------------------------------------------------------------------
# Active tables info + schema explorer
# ---------------------------------------------------------------------------

if st.session_state.uploaded_table_name:
    st.info(
        "📊 Active tables: " + ", ".join(st.session_state.uploaded_table_name)
        + f" | Domain: **{st.session_state.latest_domain}**"
    )

    if st.session_state.latest_schema_payload:
        with st.expander("📋 Schema Metadata", expanded=False):
            for table in st.session_state.latest_schema_payload.get("tables", []):
                st.markdown(f"**Table:** `{table['table_name']}` | **Rows:** {table['row_count']}")
                cols_df = pd.DataFrame(table.get("columns", []))
                if not cols_df.empty:
                    # Filter out generated columns for cleaner display
                    display_cols = cols_df[~cols_df["column_name"].str.contains("__", na=False)]
                    if not display_cols.empty:
                        st.dataframe(display_cols, use_container_width=True, hide_index=True)

                storage_status = check_processed_table_in_sqlite(table["table_name"], db_path=ACTIVE_DB_PATH)
                if storage_status.get("stored"):
                    st.success(
                        f"✅ Stored in SQLite — {storage_status.get('row_count', 0)} rows"
                    )
                else:
                    st.error("❌ Not found in SQLite")

                # --- Load preprocessing info from SQLite (works for ALL tables) ---
                prep_info = get_preprocessing_info(table["table_name"])
                audit = prep_info.get("audit") or table.get("audit") or {}
                transforms = prep_info.get("transformations") or table.get("transformations") or []
                col_types = prep_info.get("column_types") or table.get("column_types") or {}

                # Show Before/After summary
                if audit:
                    st.markdown("---")
                    st.markdown("**📊 Data Preprocessing Report**")

                    before_col, after_col = st.columns(2)
                    with before_col:
                        st.markdown("**BEFORE (Raw Data)**")
                        st.caption(
                            f"Rows: {audit.get('row_count', '?')} | "
                            f"Columns: {audit.get('column_count', '?')} | "
                            f"Duplicates: {audit.get('duplicate_rows', 0)}"
                        )

                    with after_col:
                        st.markdown("**AFTER (Cleaned Data)**")
                        st.caption(
                            f"Rows: {storage_status.get('row_count', '?')} | "
                            f"Transformations applied: {len(transforms)}"
                        )

                    # Unified Missing Values Report
                    missing_items = audit.get("missing_values", [])
                    cols_with_missing = [m for m in missing_items if m.get("missing_count", 0) > 0]
                    
                    if cols_with_missing:
                        st.markdown("**🛠️ Missing Values Imputation Report**")
                        
                        missing_fixes = {
                            t.get("details", {}).get("column", ""): t.get("details", {})
                            for t in transforms if t.get("step") == "handle_missing_values"
                        }
                        
                        report_rows = []
                        for m in cols_with_missing:
                            col_name = m.get("column", "")
                            fix = missing_fixes.get(col_name, {})
                            
                            report_rows.append({
                                "Column": col_name,
                                "Missing (Before)": m.get("missing_count", 0),
                                "Missing (After)": 0 if fix else m.get("missing_count", 0),
                                "Strategy Used": fix.get("strategy", "Not Fixed"),
                                "Fill Value": str(fix.get("fill_value", "N/A")),
                            })
                            
                        st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
                    else:
                        st.success("✅ No missing values in raw data. No imputation needed.")

                # Show all transformations
                if transforms:
                    st.markdown("**🔄 All Preprocessing Steps**")
                    transform_df = pd.DataFrame([
                        {
                            "step": t.get("step_order", ""),
                            "action": t.get("step", ""),
                            "details": str(t.get("details", {})),
                        }
                        for t in transforms
                    ])
                    st.dataframe(transform_df, use_container_width=True, hide_index=True)

                # Preview cleaned data
                preview_df = get_table_preview_after_preprocessing(
                    table_name=table["table_name"],
                    db_path=ACTIVE_DB_PATH,
                    limit=10,
                )
                if not preview_df.empty:
                    # Filter generated columns
                    display_preview = preview_df[[c for c in preview_df.columns if "__" not in c]]
                    if not display_preview.empty:
                        st.markdown("**Preview (cleaned data — 0 missing values)**")
                        st.dataframe(display_preview, use_container_width=True, hide_index=True)

                if col_types:
                    type_counts = {"categorical": 0, "numerical": 0, "datetime": 0}
                    for _col, ctype in col_types.items():
                        if ctype in type_counts:
                            type_counts[ctype] += 1
                    st.caption(
                        f"Column types: categorical={type_counts['categorical']}, "
                        f"numerical={type_counts['numerical']}, "
                        f"datetime={type_counts['datetime']}"
                    )

            rels = st.session_state.latest_schema_payload.get("relationships", [])
            if rels:
                st.markdown("**🔗 Detected Relationships**")
                st.dataframe(pd.DataFrame(rels), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Query section
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown("### 🔍 Ask a question about your data")
st.info("🛡️ Safe query environment: only read-only SELECT/WITH queries are allowed")

if st.session_state.is_default_dataset:
    with st.expander("💡 Example Questions", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            - What is the age of the patient who has the highest physical activity?
            - Which patient has the highest BMI among those with the lowest physical activity?
            - What is the average Level_of_Stress for patients who have above-average physical activity?
            """)
        with col2:
            st.markdown("""
            - How many patients with Chronic_kidney_disease have low physical activity?
            - What is the average Level_of_Hemoglobin of patients grouped by physical activity levels?
            - Which gender (Sex) has higher average physical activity and what is their average age?
            """)

query_count = len(st.session_state.history)
query_limit = 5
queries_remaining = query_limit - query_count

if queries_remaining > 0:
    st.success(f"💬 You have {queries_remaining} queries remaining in this session.")
    user_query = st.text_area(
        "Enter your question:",
        placeholder="e.g., What is the average value grouped by category?",
        height=100,
        label_visibility="collapsed"
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        analyze_button = st.button("🚀 Analyze", use_container_width=True, type="primary")
else:
    st.error("🛑 You have reached the maximum limit of 5 queries for this session. Please click '🗑️ Clear Session DB' in the sidebar to start a new session.")
    user_query = ""
    analyze_button = False

# ---------------------------------------------------------------------------
# Process query
# ---------------------------------------------------------------------------

if analyze_button and user_query.strip():
    if not st.session_state.uploaded_table_name:
        st.warning("⚠️ Please upload data or load existing tables first.")
        st.stop()

    with st.spinner("🔄 Analyzing your query (sanitize → prompt → SQL → validate → execute → analyze)..."):
        start_time = datetime.now()
        result = None
        error_msg = None

        try:
            result = query_health_data(
                user_query,
                ACTIVE_DB_PATH,
                allowed_tables=st.session_state.uploaded_table_name,
                prompt_pack_override=st.session_state.prompt_pack,
            )

            if result.get('error'):
                error_msg = result['error']
                st.error(f"⚠️ {result['error']}")
                if 'Unsafe SQL' in result['error']:
                    st.warning("🛡️ Security notice: only read-only SQL is allowed.")
                elif 'Input validation' in result['error']:
                    st.warning("🛡️ Your input was blocked for safety reasons.")

            # --- Display results ---
            st.markdown("---")
            st.markdown("### 📊 Results")
            st.warning("⚠️ AI-generated analysis — verify before operational use.")

            domain = result.get("domain", "general")
            from_cache = result.get("from_cache", False)
            cache_indicator = " (cached)" if from_cache else ""
            st.caption(f"Domain: {domain}{cache_indicator}")

            # Validation warnings
            validation_warnings = result.get("validation_warnings", [])
            if validation_warnings:
                with st.expander("⚠️ Data Quality Warnings", expanded=True):
                    for warning in validation_warnings:
                        st.warning(warning)

            # SQL Query
            with st.expander("🔧 Generated SQL Query", expanded=False):
                st.code(result['sql_query'], language='sql')

            # Prompt details
            with st.expander("🤖 Prompt Agent Output", expanded=False):
                st.markdown("**Analysis Prompt**")
                st.code(result.get("analysis_prompt", ""), language="text")
                st.markdown("**SQL Prompt**")
                st.code(result.get("sql_prompt", ""), language="text")
                source = "upload-time cached prompt" if st.session_state.prompt_pack else "query-time generated prompt"
                st.caption(f"Prompt source: {source}")

            # Data results
            if result['results_df'] is not None and not result['results_df'].empty:
                st.markdown("#### 📋 Data")

                st.dataframe(
                    result['results_df'],
                    use_container_width=True,
                    hide_index=True
                )

                # Download button
                csv_data = result['results_df'].to_csv(index=False)
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv_data,
                    file_name=f"query_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )

                # Summary statistics
                numeric_cols = result['results_df'].select_dtypes(include=['number']).columns
                if len(numeric_cols) > 0 and len(result['results_df']) > 1:
                    with st.expander("📈 Summary Statistics"):
                        st.dataframe(
                            result['results_df'][numeric_cols].describe(),
                            use_container_width=True
                        )

            elif result.get('results_df') is not None and result['results_df'].empty:
                st.markdown("#### 📋 Data")
                st.info(
                    "**No matching rows found.**\n\n"
                    "The query executed successfully but returned no data. Try:\n"
                    "- Broadening your search criteria\n"
                    "- Checking available values in the Schema Metadata section\n"
                    "- Rephrasing your question with different terms"
                )

            # Insights
            if result.get('insights'):
                st.markdown("#### 💡 Analysis Insights")
                if domain == "healthcare":
                    st.info("ℹ️ These are data observations only, not medical advice.")
                elif domain == "finance":
                    st.info("ℹ️ These are data observations only, not financial advice.")
                st.markdown(result['insights'])

            # Add to history
            st.session_state.history.append({
                'query': user_query,
                'result': {
                    'error': result.get('error', ''),
                    'sql_query': result.get('sql_query', ''),
                    'results_df': result.get('results_df'),
                    'domain': result.get('domain', ''),
                }
            })

        except Exception as e:
            error_msg = str(e)
            st.error(f"❌ An error occurred: {str(e)}")
            st.info("Try rephrasing your question or checking table metadata.")

        finally:
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            result_count = len(result['results_df']) if result and result.get('results_df') is not None else 0
            generated_sql = result.get('sql_query', '') if result else ''

            log_query(
                ACTIVE_DB_PATH,
                user_query=user_query,
                generated_sql=generated_sql,
                result_count=result_count,
                error_message=error_msg,
                execution_time_ms=execution_time,
                session_id=st.session_state.session_id
            )

elif analyze_button:
    st.warning("⚠️ Please enter a question first.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #666; font-size: 0.9rem;">'
    'Powered by AI Agents • Autonomous Pipeline • Built with Streamlit'
    '</p>',
    unsafe_allow_html=True
)