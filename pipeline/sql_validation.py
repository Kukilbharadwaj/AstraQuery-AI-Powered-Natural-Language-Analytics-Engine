"""SQL safety validation and table reference checking.

Blocks destructive SQL, validates table references against the schema,
detects CTE collisions, and prevents SQLite-specific attack vectors.
"""

import re


FORBIDDEN_KEYWORDS = [
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "REINDEX",
    "VACUUM",
]

# SQLite-specific dangerous functions
FORBIDDEN_FUNCTIONS = [
    r"\bload_extension\s*\(",
    r"\bwritefile\s*\(",
    r"\breadfile\s*\(",
    r"\bfts3_tokenizer\s*\(",
    r"\bchar\s*\(\s*0",           # null-byte injection
    r"\bzeroblob\s*\(",
    r"\brandomblob\s*\(",
]

# Patterns that indicate subquery-based data exfiltration
EXFILTRATION_PATTERNS = [
    r"(?i)\binto\s+outfile\b",
    r"(?i)\binto\s+dumpfile\b",
    r"(?i)\bload\s+data\b",
    r"(?i)\bunion\s+select\s+.*\bfrom\s+sqlite_master\b",
]


def extract_referenced_tables(sql_query: str) -> set[str]:
    refs: set[str] = set()
    query = sql_query or ""
    pattern = re.compile(r"(?is)\b(?:from|join)\s+([\"'\[]?[a-zA-Z_][\w$]*[\"'\]]?)")
    for match in pattern.finditer(query):
        token = match.group(1)
        tail = query[match.end():]
        next_non_space = ""
        for ch in tail:
            if not ch.isspace():
                next_non_space = ch
                break

        if next_non_space == "(":
            continue

        cleaned = token.strip().strip('"').strip("'").strip("[").strip("]")
        if cleaned:
            refs.add(cleaned)
    return refs


def extract_cte_names(sql_query: str) -> set[str]:
    text = sql_query or ""
    cte_pattern = re.compile(r"(?is)(?:\bwith\b|,)\s*([a-zA-Z_][\w$]*)\s+as\s*\(")
    return {name.strip() for name in cte_pattern.findall(text) if name.strip()}


def validate_sql_tables(sql_query: str, schema_payload: dict) -> tuple[bool, set[str], set[str]]:
    available = {t["table_name"] for t in schema_payload.get("tables", [])}
    available_lower = {t.lower() for t in available}
    referenced = extract_referenced_tables(sql_query)
    cte_names = extract_cte_names(sql_query)
    cte_lower = {c.lower() for c in cte_names}

    invalid = {
        t
        for t in referenced
        if t.lower() not in available_lower and t.lower() not in cte_lower
    }
    return len(invalid) == 0, invalid, available


def find_cte_table_collisions(sql_query: str, schema_payload: dict) -> set[str]:
    available = {t["table_name"] for t in schema_payload.get("tables", [])}
    available_lower = {t.lower() for t in available}
    cte_names = extract_cte_names(sql_query)
    return {cte for cte in cte_names if cte.lower() in available_lower}


def is_safe_readonly_sql(sql_query: str) -> bool:
    """Check if a SQL query is safe for read-only execution.

    Returns ``False`` for destructive statements, multi-statement
    queries, forbidden functions, and exfiltration patterns.
    """
    if not sql_query or not sql_query.strip():
        return False

    cleaned = sql_query.strip().rstrip(";").strip()
    upper = cleaned.upper()

    # Multi-statement check (allow semicolons inside strings)
    stripped_strings = re.sub(r"'[^']*'", "", cleaned)
    stripped_strings = re.sub(r'"[^"]*"', "", stripped_strings)
    if ";" in stripped_strings:
        return False

    # Must start with SELECT or WITH
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return False

    # Forbidden keywords (word-boundary aware)
    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", upper):
            return False

    # Forbidden functions
    for func_pattern in FORBIDDEN_FUNCTIONS:
        if re.search(func_pattern, cleaned, re.IGNORECASE):
            return False

    # Exfiltration patterns
    for exfil_pattern in EXFILTRATION_PATTERNS:
        if re.search(exfil_pattern, cleaned):
            return False

    # Block access to internal SQLite tables
    internal_tables = ["sqlite_master", "sqlite_temp_master", "sqlite_sequence"]
    for tbl in internal_tables:
        if re.search(rf"\b{tbl}\b", cleaned, re.IGNORECASE):
            return False

    return True
