# Astra Query — AI-Native Data Analytics Engine

Astra Query is an AI-powered analytics system that enables users to query structured datasets using natural language. It leverages a multi-agent LLM pipeline to automate preprocessing, SQL generation, validation, and insight generation — delivering end-to-end conversational analytics using Streamlit.

---

## 🚀 Overview

Astra Query converts raw datasets into actionable insights through a fully autonomous workflow:

- Upload datasets or select existing datasets
- Perform AI-guided preprocessing automatically
- Convert natural language queries into SQL
- Validate queries and results
- Generate structured insights without manual intervention

---

## ✨ Key Features

- Upload CSV / XLSX / XLSM datasets or use default datasets
- AI-guided preprocessing (missing values, encoding, normalization)
- Automatic schema detection and metadata storage
- Natural language → SQL conversion
- SQL validation and safety enforcement (read-only)
- Query caching with dataset-aware invalidation
- Result anomaly detection
- Automated insight generation
- Fully autonomous multi-agent pipeline
- Streamlit-based interactive UI

---

```mermaid
flowchart TD
    User([User])
    User -->|Upload Dataset / Select Default| Sanitization[Input Sanitization]

    Sanitization --> Preprocessing[AI-Guided Preprocessing Agent]

    Preprocessing --> DB[(SQLite DB)]
    Preprocessing --> PromptCreation[Prompt Creation Agent]

    DB --> CacheCheck{Query Cache Check}
    PromptCreation --> CacheCheck

    CacheCheck -->|Miss| SQLAgent[SQL Agent]
    CacheCheck -->|Hit| ReturnCached[Return Cached]

    SQLAgent --> Validation[SQL Validation tables, safety, CTE collisions]
    Validation --> DBExecute[(SQLite DB)]

    DBExecute --> Results[Result + Top Rows]
    Results --> AnomalyDetect[Result Anomaly Detection]
    AnomalyDetect --> AnalysisAgent[Analysis Agent]

    AnalysisAgent --> Output([Output])
    ReturnCached --> Output

    style User fill:#4F46E5,stroke:#333,stroke-width:2px,color:#fff
    style DB fill:#0ea5e9,stroke:#333,stroke-width:2px,color:#fff
    style DBExecute fill:#0ea5e9,stroke:#333,stroke-width:2px,color:#fff
    style Output fill:#10b981,stroke:#333,stroke-width:2px,color:#fff
```
## ⚙️ How It Works

1. User uploads dataset or selects an existing dataset  
2. Input is sanitized to prevent prompt injection  
3. AI preprocessing agent cleans and transforms data  
4. Cleaned data is stored in SQLite  
5. Prompt creation agent builds schema-aware prompts  
6. Query cache is checked  
7. On cache miss:
   - SQL agent generates query  
   - SQL validation ensures safety  
   - Query executes on SQLite  
8. Results are validated for anomalies  
9. Analysis agent generates insights  
10. Output is returned to user  

---

## 🤖 Multi-Agent Pipeline

### 1. Data Preprocessing Agent
- AI-driven preprocessing strategy
- Missing value handling
- Duplicate removal
- Outlier detection (IQR)
- Encoding (one-hot / label)
- Normalization (z-score)

---

### 2. Prompt Creation Agent
- Builds schema-aware prompts using:
  - Column metadata
  - Sample values
- Generates SQL + analysis prompts

---

### 3. SQL Generator Agent
- Converts natural language → SQL
- Ensures safe, valid SQLite queries
- Handles formatting and parsing issues

---

### 4. Insight Generator Agent
- Produces structured insights from results
- Includes summaries and contextual explanations
- Prevents unsafe or irrelevant outputs

---

## 🔐 Security & Validation

- Input sanitization (prompt injection protection)
- SQL keyword filtering
- Read-only queries only (SELECT/WITH)
- Table validation
- CTE collision prevention
- Result anomaly detection:
  - Empty results
  - All-null columns
  - Outliers
  - Excess rows

---

## ⚡ Performance & Reliability

- Query caching with intelligent invalidation
- Retry with backoff for LLM calls
- Timeout protection
- Circuit breaker for failures
- Graceful fallback when LLM unavailable

---

## 🗄️ Data Storage

Database: Data/dynamic_data.db

- Cleaned dataset tables
- Metadata tables
- Query cache
- Logs and tracking tables

---

## 📁 Project Structure

```text
Finance_data_analysis/
├── app/
│   └── app.py
├── pipeline/
│   ├── orchestrator.py
│   ├── llm_client.py
│   ├── config.py
│   ├── input_sanitizer.py
│   ├── sql_validation.py
│   ├── result_validator.py
│   ├── schema_metadata.py
│   ├── dataset_registry.py
│   ├── resilience.py
│   ├── pipeline_logger.py
│   └── agents/
│       ├── data_preprocessing_agent.py
│       ├── prompt_creation_agent.py
│       ├── sql_generator_agent.py
│       └── insight_generator_agent.py
├── evaluation/
├── tests/
├── Data/
├── requirements.txt
└── README.md
```
---

## 🛠️ Setup

### 1. Create Virtual Environment

\`\`\`bash
python -m venv env
source env/bin/activate
\`\`\`

Windows:

\`\`\`bash
env\Scripts\activate
\`\`\`

---

### 2. Install Dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`

---

### 3. Configure API Key (Optional)

Create a .env file:

\`\`\`
GROQ_API_KEY=your_api_key_here
\`\`\`

---

### 4. Run Application

\`\`\`bash
streamlit run app/app.py
\`\`\`

Open: http://localhost:8501

---

## 📊 Evaluation

\`\`\`bash
python evaluation/run_evaluation.py
\`\`\`

---

## ⚙️ Configuration

Located in pipeline/config.py

- LLM Model
- Retry count
- Timeout
- Cache settings

---

## ⚠️ Disclaimer

This system is AI-driven and may produce imperfect results. Validate outputs before using them in critical applications.

---

## 🧩 Tech Stack

- LangGraph, LangChain
- Groq LLM
- Streamlit
- SQLite
- Pandas, NumPy

---

## 💡 Use Cases

- Natural language data querying
- Automated data analysis
- AI-powered BI tools
- Conversational analytics systems

---

## 🏁 Conclusion

Astra Query demonstrates how LLMs can power end-to-end data systems, enabling intelligent analytics without requiring SQL expertise.
EOF
