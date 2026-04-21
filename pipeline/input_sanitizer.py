"""Input sanitization for user queries.

Validates, sanitizes, and length-limits user input before it enters
the pipeline.  Blocks prompt injection patterns and dangerous content.
"""

import re


MAX_QUERY_LENGTH = 2000
MIN_QUERY_LENGTH = 3

# Patterns that attempt to override system prompts or inject instructions
_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions?"),
    re.compile(r"(?i)ignore\s+(all\s+)?above\s+instructions?"),
    re.compile(r"(?i)you\s+are\s+now\s+(?:a\s+)?(?:new|different)"),
    re.compile(r"(?i)forget\s+(everything|all|your)\s+(you\s+)?(?:know|instructions?)"),
    re.compile(r"(?i)system\s*:\s*"),
    re.compile(r"(?i)assistant\s*:\s*"),
    re.compile(r"(?i)\bact\s+as\b"),
    re.compile(r"(?i)\bpretend\s+(?:you\s+are|to\s+be)\b"),
    re.compile(r"(?i)do\s+not\s+follow\s+(?:any|your|the)\s+rules"),
    re.compile(r"(?i)override\s+(?:your|the|all)\s+(?:instructions?|rules?)"),
]


class SanitizationResult:
    """Result of input sanitization."""

    __slots__ = ("is_valid", "sanitized_query", "rejection_reason")

    def __init__(self, is_valid: bool, sanitized_query: str, rejection_reason: str = ""):
        self.is_valid = is_valid
        self.sanitized_query = sanitized_query
        self.rejection_reason = rejection_reason


def sanitize_user_query(raw_query: str) -> SanitizationResult:
    """Validate and sanitize a raw user query string.

    Returns a ``SanitizationResult`` with the cleaned query or a
    rejection reason if validation fails.
    """
    if raw_query is None:
        return SanitizationResult(False, "", "Query cannot be empty.")

    query = raw_query.strip()

    if len(query) < MIN_QUERY_LENGTH:
        return SanitizationResult(False, "", f"Query too short (minimum {MIN_QUERY_LENGTH} characters).")

    if len(query) > MAX_QUERY_LENGTH:
        return SanitizationResult(
            False, "", f"Query too long ({len(query)} chars, maximum {MAX_QUERY_LENGTH})."
        )

    # Normalize whitespace
    query = re.sub(r"\s+", " ", query).strip()

    # Check for prompt injection patterns
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return SanitizationResult(
                False, "", "Query contains disallowed instruction override patterns."
            )

    # Block SQL keywords in user natural-language queries
    sql_danger_keywords = [
        r"\bDROP\s+TABLE\b",
        r"\bDELETE\s+FROM\b",
        r"\bUPDATE\s+\w+\s+SET\b",
        r"\bINSERT\s+INTO\b",
        r"\bALTER\s+TABLE\b",
        r"\bTRUNCATE\b",
        r"\bEXEC\b",
        r"\bEXECUTE\b",
        r"\bxp_\w+",
        r"\bload_extension\b",
    ]
    for kw_pat in sql_danger_keywords:
        if re.search(kw_pat, query, re.IGNORECASE):
            return SanitizationResult(
                False, "", "Query contains disallowed SQL modification keywords."
            )

    # Remove null bytes and control characters (keep newlines)
    query = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query)

    return SanitizationResult(True, query, "")
