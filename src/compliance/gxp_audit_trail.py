"""
21 CFR Part 11 & GxP ALCOA+ Cryptographic Immutable Audit Trail.
Provides tamper-evident SHA-256 hash-chained event logging, model lineage provenance,
and validation verification for regulated Life Sciences, Healthcare, and Banking AI systems.
"""

import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger("src.compliance.gxp_audit_trail")

GENESIS_HASH = "0" * 64


class GxPAuditEntry(BaseModel):
    """
    ALCOA+ compliant 21 CFR Part 11 audit log entry.
    """
    sequence_id: int = Field(..., description="Monotonically increasing sequence index")
    timestamp_iso: str = Field(..., description="Contemporaneous UTC ISO-8601 timestamp")
    operator_id: str = Field(..., description="Attributable human operator or principal ID")
    agent_id: str = Field(..., description="Attributable agent identifier")
    tenant_id: str = Field(..., description="Tenant namespace identifier")
    event_type: str = Field(..., description="Action category (e.g. tool_execution, model_inference, hitl_approval)")
    model_lineage: Dict[str, Any] = Field(default_factory=dict, description="Model ID, temperature, deterministic seed")
    event_data: Dict[str, Any] = Field(default_factory=dict, description="Raw input/output state snapshot")
    previous_hash: str = Field(..., description="Cryptographic SHA-256 hash of the immediate previous block")
    current_hash: str = Field(..., description="SHA-256(previous_hash + canonical_entry_payload)")
    digital_signature: str = Field(default="", description="HMAC-SHA256 digital signature of the operator/system")


class GxPAuditTrail:
    """
    Tamper-evident 21 CFR Part 11 Audit Trail ledger with hash chaining.
    """

    def __init__(self, secret_signing_key: str = "enterprise_gxp_default_signing_key_2026"):
        self._chain: List[GxPAuditEntry] = []
        self._signing_key = secret_signing_key.encode("utf-8")

    @property
    def chain_length(self) -> int:
        return len(self._chain)

    def _compute_entry_hash(self, prev_hash: str, payload_dict: Dict[str, Any]) -> str:
        canonical_json = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"))
        combined = f"{prev_hash}:{canonical_json}".encode("utf-8")
        return hashlib.sha256(combined).hexdigest()

    def _compute_digital_signature(self, entry_hash: str) -> str:
        return hmac.new(self._signing_key, entry_hash.encode("utf-8"), hashlib.sha256).hexdigest()

    def log_event(
        self,
        operator_id: str,
        agent_id: str,
        tenant_id: str,
        event_type: str,
        event_data: Dict[str, Any],
        model_lineage: Optional[Dict[str, Any]] = None
    ) -> GxPAuditEntry:
        """
        Appends an ALCOA+ event to the cryptographic ledger.
        """
        seq_id = len(self._chain) + 1
        prev_hash = self._chain[-1].current_hash if self._chain else GENESIS_HASH
        timestamp_iso = datetime.now(timezone.utc).isoformat()

        payload = {
            "sequence_id": seq_id,
            "timestamp_iso": timestamp_iso,
            "operator_id": operator_id,
            "agent_id": agent_id,
            "tenant_id": tenant_id,
            "event_type": event_type,
            "model_lineage": model_lineage or {},
            "event_data": event_data
        }

        current_hash = self._compute_entry_hash(prev_hash, payload)
        sig = self._compute_digital_signature(current_hash)

        entry = GxPAuditEntry(
            sequence_id=seq_id,
            timestamp_iso=timestamp_iso,
            operator_id=operator_id,
            agent_id=agent_id,
            tenant_id=tenant_id,
            event_type=event_type,
            model_lineage=model_lineage or {},
            event_data=event_data,
            previous_hash=prev_hash,
            current_hash=current_hash,
            digital_signature=sig
        )

        self._chain.append(entry)
        logger.info(f"[GxP:AUDIT] Logged sequence #{seq_id} ({event_type}) for operator '{operator_id}' (Hash: {current_hash[:12]}...)")
        return entry

    def verify_chain_integrity(self) -> Tuple[bool, Optional[str]]:
        """
        Validates complete ledger integrity. Returns True if chain is untampered,
        or False with the corrupted sequence index if any block was altered or deleted.
        """
        if not self._chain:
            return True, None

        expected_prev_hash = GENESIS_HASH

        for idx, entry in enumerate(self._chain):
            # 1. Check sequence monotonicity
            if entry.sequence_id != idx + 1:
                return False, f"Broken sequence at index {idx}: expected {idx + 1}, found {entry.sequence_id}"

            # 2. Check previous hash link
            if entry.previous_hash != expected_prev_hash:
                return False, f"Hash chain break at sequence #{entry.sequence_id}: previous_hash does not match"

            # 3. Recalculate entry hash
            payload = {
                "sequence_id": entry.sequence_id,
                "timestamp_iso": entry.timestamp_iso,
                "operator_id": entry.operator_id,
                "agent_id": entry.agent_id,
                "tenant_id": entry.tenant_id,
                "event_type": entry.event_type,
                "model_lineage": entry.model_lineage,
                "event_data": entry.event_data
            }
            recomputed = self._compute_entry_hash(expected_prev_hash, payload)
            if recomputed != entry.current_hash:
                return False, f"Data tampering detected at sequence #{entry.sequence_id}: payload recomputed hash mismatch"

            # 4. Verify digital signature
            expected_sig = self._compute_digital_signature(entry.current_hash)
            if entry.digital_signature != expected_sig:
                return False, f"Signature forgery detected at sequence #{entry.sequence_id}"

            expected_prev_hash = entry.current_hash

        return True, None

    def export_audit_log(self) -> List[Dict[str, Any]]:
        return [e.dict() for e in self._chain]


gxp_audit_trail = GxPAuditTrail()
