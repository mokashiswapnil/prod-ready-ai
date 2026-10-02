"""
Cryptographic Billing Signature & Webhook Verification Module.

Enforces HMAC-SHA256 tamper-proof signature verification and timestamp replay protection
for enterprise billing meters, token usage credit deductions, and external payment providers
(Stripe, Razorpay, Enterprise Billing Gateways).

JS/TS Analogy:
    Equivalent to Stripe/Razorpay webhook verification:
    ```typescript
    import crypto from 'crypto';
    const computed = crypto.createHmac('sha256', secret).update(payload).digest('hex');
    const isValid = crypto.timingSafeEqual(Buffer.from(signature), Buffer.from(computed));
    ```
"""

import hmac
import hashlib
import time
from typing import Optional, Dict, Any, Tuple
from pydantic import BaseModel

from src.config import settings


class BillingVerificationResult(BaseModel):
    """Cryptographic verification verdict for incoming payment webhooks and token meter events."""
    is_valid: bool
    provider: str
    error_message: Optional[str] = None
    timestamp: Optional[float] = None


class BillingSignatureVerifier:
    """Production cryptographic verifier for payment webhooks and billing metering events."""

    @staticmethod
    def sign_payload(payload: bytes, secret: str) -> str:
        """
        Generates a hexadecimal HMAC-SHA256 signature.

        Args:
            payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
            secret (str): Cryptographic secret key used for HMAC signing or JWT verification.

        Returns:
            str: Output string or serialized payload.
        """
        return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()

    @classmethod
    def verify_raw_hmac(cls, payload: bytes, signature: str, secret: str) -> bool:
        """
        Constant-time HMAC-SHA256 signature verification preventing timing side-channel attacks.

        Args:
            payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
            signature (str): Parameter for signature.
            secret (str): Cryptographic secret key used for HMAC signing or JWT verification.

        Returns:
            bool: True if the verify raw hmac operation succeeded/evaluated positive, False otherwise.
        """
        if not signature or not secret:
            return False
        expected = cls.sign_payload(payload, secret)
        return hmac.compare_digest(signature.strip().lower(), expected.strip().lower())

    @classmethod
    def verify_stripe_signature(
        cls,
        payload: bytes,
        signature_header: str,
        secret: Optional[str] = None,
        tolerance_seconds: int = 300
    ) -> BillingVerificationResult:
        """
        Verifies Stripe-Signature format: `t=<timestamp>,v1=<signature>`.

        Enforces timestamp replay attack protection (default 300s window).

        Args:
            payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
            signature_header (str): Parameter for signature header.
            secret (Optional[str]): Cryptographic secret key used for HMAC signing or JWT verification. (default: None)
            tolerance_seconds (int): Parameter for tolerance seconds. (default: 300)

        Returns:
            BillingVerificationResult: Instance of `BillingVerificationResult`.
        """
        sec = secret or settings.STRIPE_WEBHOOK_SECRET
        if not signature_header or not sec:
            return BillingVerificationResult(
                is_valid=False,
                provider="stripe",
                error_message="Missing signature header or webhook secret."
            )

        # Parse key=value pairs: t=..., v1=...
        elements = {}
        for item in signature_header.split(","):
            parts = item.strip().split("=", 1)
            if len(parts) == 2:
                elements[parts[0].strip()] = parts[1].strip()

        timestamp_str = elements.get("t")
        v1_signature = elements.get("v1")

        if not timestamp_str or not v1_signature:
            return BillingVerificationResult(
                is_valid=False,
                provider="stripe",
                error_message="Malformed Stripe-Signature header; expected 't=' and 'v1=' fields."
            )

        try:
            ts = float(timestamp_str)
        except ValueError:
            return BillingVerificationResult(
                is_valid=False,
                provider="stripe",
                error_message="Invalid timestamp in Stripe-Signature."
            )

        # Replay attack prevention
        current_time = time.time()
        if abs(current_time - ts) > tolerance_seconds:
            return BillingVerificationResult(
                is_valid=False,
                provider="stripe",
                timestamp=ts,
                error_message=f"Signature timestamp expired (drift > {tolerance_seconds}s). Replay attack prevented."
            )

        # Signed payload is f"{timestamp}.{raw_payload}"
        signed_payload = f"{timestamp_str}.".encode("utf-8") + payload
        expected_sig = cls.sign_payload(signed_payload, sec)

        is_match = hmac.compare_digest(v1_signature.lower(), expected_sig.lower())
        return BillingVerificationResult(
            is_valid=is_match,
            provider="stripe",
            timestamp=ts,
            error_message=None if is_match else "HMAC signature mismatch."
        )

    @classmethod
    def verify_razorpay_signature(
        cls,
        payload: bytes,
        signature: str,
        secret: Optional[str] = None
    ) -> BillingVerificationResult:
        """
        Verifies Razorpay X-Razorpay-Signature header against raw webhook payload.

        Args:
            payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
            signature (str): Parameter for signature.
            secret (Optional[str]): Cryptographic secret key used for HMAC signing or JWT verification. (default: None)

        Returns:
            BillingVerificationResult: Instance of `BillingVerificationResult`.
        """
        sec = secret or settings.RAZORPAY_WEBHOOK_SECRET
        if not signature or not sec:
            return BillingVerificationResult(
                is_valid=False,
                provider="razorpay",
                error_message="Missing signature or Razorpay secret."
            )

        is_match = cls.verify_raw_hmac(payload, signature, sec)
        return BillingVerificationResult(
            is_valid=is_match,
            provider="razorpay",
            error_message=None if is_match else "Razorpay HMAC signature mismatch."
        )

    @classmethod
    def verify_enterprise_billing_signature(
        cls,
        payload: bytes,
        signature: str,
        timestamp: float,
        secret: Optional[str] = None,
        tolerance_seconds: int = 300
    ) -> BillingVerificationResult:
        """
        Verifies internal enterprise usage metering / billing payload signature.

        Combines payload and timestamp for tamper-proof token usage reporting.

        Args:
            payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
            signature (str): Parameter for signature.
            timestamp (float): Parameter for timestamp.
            secret (Optional[str]): Cryptographic secret key used for HMAC signing or JWT verification. (default: None)
            tolerance_seconds (int): Parameter for tolerance seconds. (default: 300)

        Returns:
            BillingVerificationResult: Instance of `BillingVerificationResult`.
        """
        sec = secret or settings.BILLING_WEBHOOK_SECRET
        if not signature or not sec:
            return BillingVerificationResult(
                is_valid=False,
                provider="enterprise_billing",
                error_message="Missing signature or enterprise billing secret."
            )

        if abs(time.time() - timestamp) > tolerance_seconds:
            return BillingVerificationResult(
                is_valid=False,
                provider="enterprise_billing",
                timestamp=timestamp,
                error_message="Timestamp expired. Replay attack blocked."
            )

        signed_body = f"{int(timestamp)}:".encode("utf-8") + payload
        is_match = cls.verify_raw_hmac(signed_body, signature, sec)
        return BillingVerificationResult(
            is_valid=is_match,
            provider="enterprise_billing",
            timestamp=timestamp,
            error_message=None if is_match else "Enterprise billing signature mismatch."
        )


billing_verifier = BillingSignatureVerifier()
