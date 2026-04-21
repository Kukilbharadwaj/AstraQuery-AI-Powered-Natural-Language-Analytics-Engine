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
]


def extract_referenced_tables(sql_query: str) -> set[str]:
    refs: set[str] = set()
    query = sql_query or ""
    pattern = re.compile(r"(?is)\b(?:from|join)\s+([\"\[]?[a-zA-Z_][\w$]*[\"\]]?)")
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

        cleaned = token.strip().strip('"').strip("[").strip("]")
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
    cleaned = sql_query.strip().strip(";")
    upper = cleaned.upper()
    if ";" in cleaned:
        return False
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return False
    if any(keyword in upper for keyword in FORBIDDEN_KEYWORDS):
        return False
    return True
