# Dynamic Data Analyzer

AI-assisted analytics app for uploaded CSV/XLSX/XLSM datasets.

The system performs deterministic preprocessing during ingestion, stores cleaned data in SQLite, generates schema-aware SQL, executes safe read-only queries, and produces analytical insights.

## What This Project Does

- Upload one or more files from the UI.
- Run initial data audit and preprocessing automatically.
- Persist cleaned tables and metadata to SQLite.
- Build prompts for a 4-agent pipeline.
- Convert natural language questions to safe SQLite queries.
- Execute query and generate insight text from results.
- Show preprocessing preview, transformations, and prompt details in UI.

## Current Project Structure

```text
Finance_data_analysis/
|- app/
|  |- app.py
|- pipeline/
|  |- health_analyzer.py              # compatibility facade
|  |- orchestrator.py                 # main workflow orchestration
|  |- schema_metadata.py              # metadata + schema utilities
|  |- sql_validation.py               # SQL safety and table validation
|  |- config.py                       # DB path and constants
|  |- llm_client.py                   # Groq LLM factory
|  |- agents/
|  |  |- __init__.py
|  |  |- sql_generator_agent.py
|  |  |- insight_generator_agent.py
|  |  |- prompt_creation_agent.py
|  |  |- data_preprocessing_agent.py
|  |- __init__.py
|- evaluation/
|  |- evaluation_framework.py
|  |- run_evaluation.py
|  |- __init__.py
|- Data/
|  |- dynamic_data.db
|  |- health_data.db
|  |- raw/
|- preprocess/                # currently empty
|- requirements.txt
|- README.md
|- .env                       # optional, for GROQ_API_KEY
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

Open:
http://localhost:8501

## Pipeline Architecture

### End-to-end flow

```text
File Upload
  -> Ingestion
  -> Initial Audit
  -> Deterministic Preprocessing
  -> Store cleaned table + metadata in SQLite
  -> Build schema payload
  -> Prompt Creation
  -> SQL Generation
  -> Validation/Safety checks
  -> SQL Execution
  -> Insight Generation
  -> UI output + query logging
```

### Agent roles (4-agent view)

1. SQL Generator Agent
- Input: user question + schema-aware SQL prompt.
- Output: one SQLite SELECT/WITH query.

2. Insight Generator Agent
- Input: query, SQL, result preview/statistics.
- Output: plain-text analytical insights.

3. Prompt Creation Agent
- Input: schema payload + inferred domain + user intent.
- Output: SQL prompt and analysis prompt for downstream agents.

4. Data Preprocessing Agent
- Input: uploaded raw dataset.
- Output: cleaned dataset, updated metadata, and transformation logs.

### Preprocessing Agent behavior (ingestion stage)

Implemented in ingestion logic before downstream querying:

- Missing value handling
  - Numeric: median imputation
  - Non-numeric: mode imputation (fallback UNKNOWN)
- Duplicate removal
- Optional outlier handling
  - IQR clipping on numeric columns when applicable
- Categorical encoding
  - One-hot for low cardinality
  - Label encoding for higher cardinality
- Numeric normalization
  - Z-score columns for original numerical features

All preprocessing steps are logged and reproducible.

## SQLite Data Storage

Main DB path resolves to Data/dynamic_data.db.

### User data tables
- One cleaned table per uploaded file (sanitized table name).

### Metadata tables
- table_metadata
- column_metadata
- relationship_metadata
- preprocessing_metadata
- transformation_log
- app_logs

The UI includes a per-table confirmation showing whether processed data is stored in SQLite and the stored row count.

## UI Features

- Multi-file upload (CSV/XLSX/XLSM)
- Schema metadata explorer
- Preprocessed dataset preview
- Initial audit report (missing %, duplicates, anomalies)
- Transformation log table
- Display of all 4 agent prompts
- Generated SQL, results table, and summary statistics
- AI disclaimer on app load and result output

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

## Notes

- The preprocess directory is currently empty; preprocessing is upload-driven in pipeline/health_analyzer.py.
- Only read-only SQL is allowed (SELECT/WITH).
- AI output can be imperfect; verify important conclusions before operational use.


