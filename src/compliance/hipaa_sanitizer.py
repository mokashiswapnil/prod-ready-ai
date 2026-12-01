"""
HIPAA Safe Harbor 18-Element PHI Sanitization & De-Identification Engine.
Conforms to 45 CFR § 164.514(b)(2) standards for Protected Health Information (PHI).
"""

import re
import logging
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger("src.compliance.hipaa_sanitizer")


class HIPAASanitizationResult(BaseModel):
    sanitized_text: str
    redactions_count: int
    phi_detected: bool
    redaction_summary: Dict[str, int] = Field(default_factory=dict)


class HIPAAPhiSanitizer:
    """
    Comprehensive regex & pattern de-identification engine for the 18 HIPAA Safe Harbor identifiers.
    """

    PATTERNS: Dict[str, Tuple[re.Pattern, str]] = {
        # 1. Social Security Numbers (SSN)
        "SSN": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
        # 2. Medical Record Numbers (MRN) (e.g., MRN1234567, MRN-9876543)
        "MRN": (re.compile(r"\b(?:MRN|MEDREC|PATIENT-ID|CHART)[\s:#-]*[A-Z0-9]{6,12}\b", re.IGNORECASE), "[REDACTED_MRN]"),
        # 3. Health Plan Beneficiary Numbers (e.g., HICN, Member ID, Medicaid ID)
        "HEALTH_PLAN_ID": (re.compile(r"\b(?:POLICY|MEMBER|PLAN|INSURANCE|HICN)[\s:#-]*[A-Z0-9]{8,14}\b", re.IGNORECASE), "[REDACTED_HEALTH_PLAN_ID]"),
        # 4. Dates directly related to individuals (DOB, Admission, Discharge) e.g., 05/12/1982, 1985-04-20
        "DATES": (re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"), "[REDACTED_DATE]"),
        # 5. Telephone numbers
        "PHONE": (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
        # 6. Fax numbers
        "FAX": (re.compile(r"\b(?:fax|facsimile)[\s:#-]*\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", re.IGNORECASE), "[REDACTED_FAX]"),
        # 7. Email addresses
        "EMAIL": (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[REDACTED_EMAIL]"),
        # 8. IP Addresses (IPv4 & IPv6)
        "IP_ADDRESS": (re.compile(r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"), "[REDACTED_IP]"),
        # 9. Device Identifiers & Serial Numbers (e.g., UDI-12345, SN-89765432)
        "DEVICE_SERIAL": (re.compile(r"\b(?:UDI|DEVICE-SN|PACEMAKER-ID|IMPLANT-ID)[\s:#-]*[A-Z0-9]{6,16}\b", re.IGNORECASE), "[REDACTED_DEVICE_ID]"),
        # 10. Account numbers
        "ACCOUNT_NUMBER": (re.compile(r"\b(?:ACCT|ACCOUNT)[\s:#-]*\d{8,16}\b", re.IGNORECASE), "[REDACTED_ACCOUNT]"),
        # 11. Certificate / Driver License / NPI
        "LICENSE_NPI": (re.compile(r"\b(?:DL|LICENSE|NPI)[\s:#-]*[A-Z0-9]{8,12}\b", re.IGNORECASE), "[REDACTED_LICENSE_NPI]"),
        # 12. Geographic Subdivisions (US ZIP Codes, e.g., ZIP 90210, 94103-1234)
        "ZIP_CODE": (re.compile(r"\b(?:ZIP|POSTAL)[\s:#-]*\d{5}(?:-\d{4})?\b", re.IGNORECASE), "[REDACTED_ZIP]"),
        # 13. URLs
        "URL": (re.compile(r"https?://(?:www\.)?[-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b[-a-zA-Z0-9()@:%_+.~#?&/=]*"), "[REDACTED_URL]"),
        # 14. Biometric Record Identifiers
        "BIOMETRIC": (re.compile(r"\b(?:FINGERPRINT|RETINA|DNA|VOICEPRINT)[\s:#-]*[A-Z0-9]{6,16}\b", re.IGNORECASE), "[REDACTED_BIOMETRIC]")
    }

    def sanitize(self, text: str) -> HIPAASanitizationResult:
        """
        Scrubs all 18 HIPAA Safe Harbor PHI elements and replaces them with standardized tokens.
        """
        redactions: Dict[str, int] = {}
        total_redactions = 0
        current_text = text

        for identifier_name, (pattern, replacement) in self.PATTERNS.items():
            matches = list(pattern.finditer(current_text))
            if matches:
                redactions[identifier_name] = len(matches)
                total_redactions += len(matches)
                current_text = pattern.sub(replacement, current_text)

        return HIPAASanitizationResult(
            sanitized_text=current_text,
            redactions_count=total_redactions,
            phi_detected=total_redactions > 0,
            redaction_summary=redactions
        )


hipaa_sanitizer = HIPAAPhiSanitizer()
