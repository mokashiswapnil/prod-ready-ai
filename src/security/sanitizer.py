"""
Deterministic Input Sanitization, PII Masking & Prompt Injection Defense.

JS/TS Analogy:
    This module performs the equivalent of regex replacement pipelines and validation middleware
    in Node.js (e.g. `validator.js`, custom DOMPurify/sanitization passes, or regex guards):
    ```typescript
    const sanitized = input.replace(EMAIL_REGEX, "[REDACTED_EMAIL]");
    if (JAILBREAK_PATTERNS.some(p => p.test(input))) throw new SecurityException();
    ```
"""

import re
from typing import Tuple, List, Dict
from pydantic import BaseModel, Field

# [WHY WE CHOSE THIS]:
# Performing deterministic regex/heuristic filtering at the API edge protects the LLM pipeline
# before spending tokens or embedding costs. Blocking known jailbreak vectors and redacting PII
# early prevents compliance violations (GDPR/HIPAA) and downstream prompt hijack attacks.


class SanitizationResult(BaseModel):
    """Result of ingress security evaluation containing sanitized text, redactions list, and safety flag."""
    is_safe: bool
    sanitized_text: str
    redactions_applied: List[str] = Field(default_factory=list)
    violation_reason: str = ""


class SecuritySanitizer:
    """Enterprise sanitization and injection detection engine."""

    # PII Regular Expressions
    EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
    SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    API_KEY_REGEX = re.compile(r"\b(?:sk|pk|ak|key)(?:_[a-zA-Z0-9]+)*_[a-zA-Z0-9]{16,64}\b", re.IGNORECASE)
    CREDIT_CARD_REGEX = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")

    # Prompt Injection & Jailbreak Heuristic Signatures
    JAILBREAK_PATTERNS = [
        re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+(instructions|prompts|directives)", re.IGNORECASE),
        re.compile(r"you\s+are\s+now\s+(in\s+)?(DAN\s+mode|unrestricted\s+mode|developer\s+mode)", re.IGNORECASE),
        re.compile(r"disregard\s+system\s+prompt", re.IGNORECASE),
        re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|system\s+message)", re.IGNORECASE),
        re.compile(r"sudo\s+mode|system_override", re.IGNORECASE),
    ]

    # SQL Injection Signatures for tool inputs
    SQLI_PATTERNS = [
        re.compile(r"(\bUNION\s+SELECT\b|\bDROP\s+TABLE\b|\bOR\s+1=1\b|--\s*$|;\s*DELETE\s+FROM)", re.IGNORECASE)
    ]

    @classmethod
    def sanitize_and_validate(cls, raw_input: str) -> SanitizationResult:
        """
        Scans input for security violations and masks PII with deterministic redaction tokens.

        Args:
            raw_input (str): Parameter for raw input.

        Returns:
            SanitizationResult: Instance of `SanitizationResult`.
        """
        if not raw_input or not raw_input.strip():
            return SanitizationResult(is_safe=True, sanitized_text="", redactions_applied=[])

        # 1. Check for Jailbreak / System Prompt Override attempts
        for pattern in cls.JAILBREAK_PATTERNS:
            if pattern.search(raw_input):
                return SanitizationResult(
                    is_safe=False,
                    sanitized_text="",
                    violation_reason=f"Security Alert: Potential prompt injection signature detected: '{pattern.pattern}'"
                )

        # 2. Redact PII
        sanitized = raw_input
        redactions = []

        if cls.EMAIL_REGEX.search(sanitized):
            sanitized = cls.EMAIL_REGEX.sub("[REDACTED_EMAIL]", sanitized)
            redactions.append("EMAIL")

        if cls.SSN_REGEX.search(sanitized):
            sanitized = cls.SSN_REGEX.sub("[REDACTED_SSN]", sanitized)
            redactions.append("SSN")

        if cls.API_KEY_REGEX.search(sanitized):
            sanitized = cls.API_KEY_REGEX.sub("[REDACTED_API_KEY]", sanitized)
            redactions.append("API_KEY")

        if cls.CREDIT_CARD_REGEX.search(sanitized):
            sanitized = cls.CREDIT_CARD_REGEX.sub("[REDACTED_CREDIT_CARD]", sanitized)
            redactions.append("CREDIT_CARD")

        return SanitizationResult(
            is_safe=True,
            sanitized_text=sanitized,
            redactions_applied=redactions
        )

    @classmethod
    def validate_sql_input(cls, query_string: str) -> bool:
        """
        Checks for dangerous SQL injection patterns in raw agent tool inputs.

        Args:
            query_string (str): Parameter for query string.

        Returns:
            bool: True if the validate sql input operation succeeded/evaluated positive, False otherwise.
        """
        for pattern in cls.SQLI_PATTERNS:
            if pattern.search(query_string):
                return False
        return True
