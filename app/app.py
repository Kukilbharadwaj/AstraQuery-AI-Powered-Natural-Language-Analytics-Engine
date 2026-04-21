import streamlit as st
import pandas as pd
import sys
import os
import sqlite3
import hashlib
from datetime import datetime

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

def init_logging_table():
    try:
        conn = sqlite3.connect(DB_PATH)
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


def log_query(user_query, generated_sql, result_count, error_message, execution_time_ms, session_id):
    """Log query details to database"""
    try:
        conn = sqlite3.connect(DB_PATH)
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
    page_title="Dynamic Data Analyzer",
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

init_logging_table()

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
# --- Auto-load existing tables on startup ---
# If no tables are loaded yet but the DB has user tables, auto-load them
if not st.session_state.uploaded_table_name:
    try:
        registered = get_all_registered_tables()
        if registered:
            table_names = [ds["table_name"] for ds in registered]
            schema_payload = get_schema_payload(DB_PATH, allowed_tables=table_names)
            st.session_state.uploaded_table_name = table_names
            st.session_state.latest_schema_payload = schema_payload
            st.session_state.latest_domain = schema_payload.get("domain", "general")
            st.session_state.prompt_pack = build_prompt_pack_for_schema(
                db_path=DB_PATH,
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

    # Health check
    health = check_pipeline_health()
    if health.get("healthy"):
        st.success(f"✅ {health['summary']}")
    elif health.get("functional"):
        st.warning(f"⚠️ {health['summary']}")
    else:
        st.error(f"❌ {health['summary']}")

    # Health details
    with st.expander("Health Details", expanded=False):
        for check in health.get("checks", []):
            icon = "✅" if check["passed"] else "❌"
            st.markdown(f"{icon} **{check['check']}**: {check['detail']}")

    st.markdown("---")

    # Mode selection
    st.markdown("### 📂 Data Source")
    mode = st.radio(
        "Choose data mode:",
        ["Upload New Data", "Query Existing Tables"],
        index=0 if st.session_state.mode == "upload" else 1,
        help="Upload new files or query datasets already in the database.",
    )
    st.session_state.mode = "upload" if mode == "Upload New Data" else "existing"

    # Show registered datasets
    if st.session_state.mode == "existing":
        registered = get_all_registered_tables()
        if registered:
            st.markdown("### 📋 Available Datasets")
            for ds in registered:
                st.markdown(f"- **{ds['table_name']}** ({ds['row_count']} rows)")
                st.caption(f"  From: {ds['file_name']}")

            if st.button("Load These Tables", use_container_width=True, type="primary"):
                table_names = [ds["table_name"] for ds in registered]
                st.session_state.uploaded_table_name = table_names
                schema_payload = get_schema_payload(DB_PATH, allowed_tables=table_names)
                st.session_state.latest_schema_payload = schema_payload
                st.session_state.latest_domain = schema_payload.get("domain", "general")
                st.session_state.prompt_pack = build_prompt_pack_for_schema(
                    db_path=DB_PATH,
                    allowed_tables=table_names,
                )
                st.session_state.four_agent_prompts = get_four_agent_prompts(
                    prompt_pack=st.session_state.prompt_pack,
                    schema_payload=schema_payload,
                )
                st.success(f"Loaded {len(table_names)} table(s)")
                st.rerun()
        else:
            st.info("No datasets registered yet. Upload data first.")

    st.markdown("---")

    # Query history
    if st.session_state.history:
        st.markdown("### 📜 Query History")
        for i, entry in enumerate(reversed(st.session_state.history[-10:])):
            with st.expander(f"Q{len(st.session_state.history) - i}: {entry['query'][:40]}...", expanded=False):
                st.markdown(f"**Query:** {entry['query']}")
                if entry.get("result", {}).get("error"):
                    st.error(entry["result"]["error"][:200])
                elif entry.get("result", {}).get("results_df") is not None:
                    st.caption(f"Rows: {len(entry['result']['results_df'])}")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.markdown('<h1 class="main-header">Dynamic Data Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload CSV/XLSX/XLSM files, generate schema-aware SQL, and receive domain-adaptive insights</p>', unsafe_allow_html=True)
st.warning("⚠️ This analysis is AI-generated and may not be fully accurate. Please verify results before use.")

# ---------------------------------------------------------------------------
# Upload section (only in upload mode)
# ---------------------------------------------------------------------------

if st.session_state.mode == "upload":
    with st.container():
        st.markdown("### 📤 Upload Data Files")
        uploaded_files = st.file_uploader(
            "Choose CSV/XLSX/XLSM files",
            type=["csv", "xlsx", "xlsm"],
            accept_multiple_files=True,
            help="Upload one or more files. Each file is stored as a separate SQLite table with metadata."
        )

        if uploaded_files:
            signature_source = "".join(
                f"{f.name}:{hashlib.md5(f.getvalue()).hexdigest()}" for f in uploaded_files
            )
            file_signature = hashlib.md5(signature_source.encode("utf-8")).hexdigest()
            if st.session_state.uploaded_file_signature != file_signature:
                try:
                    with st.spinner("Processing files... (AI-guided preprocessing)"):
                        result = ingest_and_register_files(uploaded_files, db_path=DB_PATH)
                    st.session_state.uploaded_table_name = result["tables"]
                    st.session_state.uploaded_file_signature = file_signature
                    schema_payload = get_schema_payload(DB_PATH)
                    st.session_state.latest_schema_payload = schema_payload
                    st.session_state.latest_domain = result.get("domain", "general")

                    with st.spinner("Generating agent prompts..."):
                        st.session_state.prompt_pack = build_prompt_pack_for_schema(
                            db_path=DB_PATH,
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

                storage_status = check_processed_table_in_sqlite(table["table_name"], db_path=DB_PATH)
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
                    db_path=DB_PATH,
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

        with st.expander("🤖 All 4 Agent Prompts", expanded=False):
            prompts = st.session_state.four_agent_prompts or {}
            for agent_name, prompt_text in prompts.items():
                st.markdown(f"**{agent_name}**")
                st.code(prompt_text or "", language="text")

# ---------------------------------------------------------------------------
# Query section
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown("### 🔍 Ask a question about your data")
st.info("🛡️ Safe query environment: only read-only SELECT/WITH queries are allowed")

with st.expander("💡 Example Questions"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        - What are the top 10 records by a numeric column?
        - Show the average of a numeric metric grouped by category.
        - Which categories have the highest counts?
        """)
    with col2:
        st.markdown("""
        - Compare metrics across different groups.
        - Find records matching specific conditions.
        - Summarize key statistics for the dataset.
        """)

user_query = st.text_area(
    "Enter your question:",
    placeholder="e.g., What is the average value grouped by category?",
    height=100,
    label_visibility="collapsed"
)

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    analyze_button = st.button("🚀 Analyze", use_container_width=True, type="primary")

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
                DB_PATH,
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