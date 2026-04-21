# Dynamic Data Analyzer

AI-assisted analytics app for uploaded CSV/XLSX/XLSM datasets.

The system performs AI-guided preprocessing during ingestion, stores cleaned data in SQLite, generates schema-aware SQL, executes safe read-only queries, validates results, and produces analytical insights — all fully autonomous with no human intervention.

## What This Project Does

- Upload one or more files from the UI or query existing tables directly.
- Dataset Check Layer: skip re-ingestion for previously uploaded datasets.
- Run AI-guided data audit and preprocessing automatically.
- Persist cleaned tables and metadata to SQLite.
- Build schema-grounded prompts for a 4-agent pipeline.
- Convert natural language questions to safe SQLite queries.
- Validate results for anomalies before analysis.
- Execute query and generate insight text from results.
- Show preprocessing preview, transformations, and prompt details in UI.
- Query result caching with dataset-change invalidation.

## Current Project Structure

```text
Finance_data_analysis/
|- app/
|  |- app.py                                # Streamlit UI with health check + dual mode
|- pipeline/
|  |- config.py                             # Centralized constants + env overrides
|  |- llm_client.py                         # Groq LLM factory with retry + timeout
|  |- orchestrator.py                       # Main workflow (dataset check → analysis)
|  |- health_analyzer.py                    # Compatibility facade
|  |- schema_metadata.py                    # Metadata + schema utilities
|  |- sql_validation.py                     # SQL safety (hardened)
|  |- dataset_registry.py                   # Persistent dataset fingerprinting
|  |- input_sanitizer.py                    # Query validation + prompt injection blocking
|  |- result_validator.py                   # Result anomaly detection
|  |- resilience.py                         # Retry, timeout, circuit breaker
|  |- pipeline_logger.py                    # Structured logging (console + SQLite)
|  |- health_check.py                       # Pipeline readiness validation
|  |- agents/
|  |  |- __init__.py
|  |  |- sql_generator_agent.py             # SQL generation with strict parsing
|  |  |- insight_generator_agent.py         # Analysis with anti-SQL enforcement
|  |  |- prompt_creation_agent.py           # Schema-grounded prompt engineering
|  |  |- data_preprocessing_agent.py        # AI-guided preprocessing
|  |- __init__.py
|- evaluation/
|  |- evaluation_framework.py
|  |- run_evaluation.py
|  |- __init__.py
|- tests/
|  |- smoke_test.py                         # Import verification
|- Data/
|  |- dynamic_data.db
|  |- raw/
|- requirements.txt
|- README.md
|- .env
```

## Setup and Run

### 1. Create and activate environment

Windows PowerShell:

```powershell
python -m venv env
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& env\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv env
source env/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Configure LLM key

Create/update .env with:

```env
GROQ_API_KEY=your_actual_api_key_here
```

If GROQ_API_KEY is missing, fallback behavior is used for SQL/analysis messaging.

### 4. Run Streamlit app

```bash
streamlit run app/app.py
```

Open: http://localhost:8501

## Pipeline Architecture

### End-to-end flow (fully autonomous)

```text
User
  ||
  || Upload Dataset / Ask Query
  \/
[Input Sanitization]
  ||
  \/
[Dataset Check Layer]
  ||------------------------------||
  ||                              ||
  || If Exists                    || If New Dataset
  \/                              \/
[Q&A Direct Flow]          [Data Understanding]
  ||                              ||
  ||                              \/
  ||                     [AI-Guided Preprocessing Agent]
  ||                              ||
  ||                 ||-----------||-----------||
  ||                 ||                       ||
  ||                 \/                       \/
  ||          [SQLite DB]        [Prompt Creation Agent]
  ||                 ||                       ||
  ||                 ||                       ||
  ||-----------------||-----------||----------||
                                \/
                         [Query Cache Check]
                                ||
                     ||---------||---------||
                     || Miss               || Hit
                     \/                    \/
                [SQL Agent]          [Return Cached]
                     ||
                     \/
              [SQL Validation]
              (tables, safety,
               CTE collisions)
                     ||
                     \/
                [SQLite DB]
                     ||
                     \/
           [Result + Top Rows]
                     ||
                     \/
          [Result Anomaly Detection]
                     ||
                     \/
             [Analysis Agent]
                     ||
                     \/
                   Output
```

### Agent roles (4-agent pipeline)

1. **Data Preprocessing Agent**
   - AI-guided strategy: LLM analyzes audit report and recommends optimal preprocessing
   - Missing value handling: median (<10%), mean (10-50%), zero (>50%)
   - Duplicate removal, outlier handling (IQR, skips binary columns)
   - Categorical encoding (one-hot ≤6 unique, label >6, skip high-cardinality)
   - Numeric normalization (z-score, skip binary columns)

2. **Prompt Creation Agent**
   - Input: full schema with column details + samples, inferred domain, user query
   - Output: schema-grounded SQL prompt and domain-adaptive analysis prompt
   - Merges AI-generated guidance with strict deterministic base prompts

3. **SQL Generator Agent**
   - Input: user question + schema-grounded SQL prompt + column-level guardrails
   - Output: single safe SQLite SELECT/WITH query
   - Advanced output parsing: handles markdown fences, trailing explanations, SQL comments
   - Read-only DB connection (URI mode)

4. **Insight Generator Agent**
   - Input: query results + statistics + categorical distributions + validation context
   - Output: structured analysis with cited numbers and domain-specific guidance
   - Two-pass anti-SQL enforcement with deterministic fallback

### Security & Validation Layers

- **Input sanitization**: max length, prompt injection detection, SQL keyword blocking
- **SQL safety**: word-boundary keyword blocking, forbidden functions (load_extension, etc.), exfiltration patterns, internal table access prevention
- **Table validation**: all referenced tables must exist in schema
- **CTE collision detection**: CTE names must differ from physical tables
- **Result anomaly detection**: empty results, excessive rows, all-NULL columns, outliers
- **Read-only execution**: URI-mode connections

### Resilience Features

- **Retry with backoff**: configurable retries for all LLM calls
- **Timeout protection**: wall-clock timeout on LLM invocations
- **Circuit breaker**: auto-opens after consecutive failures, auto-recovers after cooldown
- **Graceful fallback**: deterministic outputs when LLM unavailable

### Data Persistence (SQLite)

Main DB: `Data/dynamic_data.db`

| Table | Purpose |
|-------|---------|
| User data tables | One per uploaded file (cleaned) |
| table_metadata | Table-level metadata |
| column_metadata | Column-level metadata with samples |
| relationship_metadata | Inferred inter-table relationships |
| preprocessing_metadata | Audit + transformation records |
| transformation_log | Step-by-step preprocessing trace |
| dataset_registry | File hash → table mapping (dedup) |
| query_cache | Cached query results (invalidated on data change) |
| pipeline_logs | Structured agent execution logs |
| app_logs | User query history |

## Evaluation

Run from repository root.

Quick mode:
```bash
python evaluation/run_evaluation.py
```

Full mode:
```bash
python evaluation/run_evaluation.py full
```

Full mode + save CSV/JSON reports:
```bash
python evaluation/run_evaluation.py save
```

## Configuration

All settings in `pipeline/config.py`, overridable via environment variables:

| Setting | Default | Env Var |
|---------|---------|---------|
| LLM Model | llama-3.1-8b-instant | LLM_MODEL |
| LLM Retry Count | 3 | LLM_RETRY_COUNT |
| LLM Timeout | 45s | LLM_TIMEOUT_SECONDS |
| SQL Timeout | 30s | SQL_EXECUTION_TIMEOUT |
| Query Cache | enabled | CACHE_ENABLED |

## Notes

- Fully autonomous AI pipeline — no human intervention required.
- Only read-only SQL is allowed (SELECT/WITH).
- Dataset registry prevents redundant re-ingestion across sessions.
- Query cache invalidates when datasets change (not time-based TTL).
- AI output can be imperfect; verify important conclusions before operational use.
