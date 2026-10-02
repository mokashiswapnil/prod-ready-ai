"""
Billing & Webhook API Endpoints with Cryptographic Signature Verification.
"""

import json
import time
from fastapi import APIRouter, Request, HTTPException, Header, status
from typing import Optional, Dict, Any

from src.security.billing_signature import billing_verifier
from src.core.redis_client import redis_manager
from src.core.observability import obs_service

router = APIRouter(prefix="/v1/billing", tags=["Billing & Metering Webhooks"])


@router.post("/webhook/stripe")
async def handle_stripe_webhook(
    request: Request,
    stripe_signature: Optional[str] = Header(None, alias="Stripe-Signature")
):
    """
    Receives Stripe payment/subscription webhooks with cryptographic HMAC signature verification.

    Args:
        request (Request): HTTP request object or incoming endpoint payload model.
        stripe_signature (Optional[str]): Parameter for stripe signature. (default: Header(None, alias='Stripe-Signature'))

    Raises:
        HTTPException: If an error or invalid state occurs during execution.
    """
    if not stripe_signature:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required Stripe-Signature header."
        )

    raw_body = await request.body()
    result = billing_verifier.verify_stripe_signature(raw_body, stripe_signature)

    if not result.is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Stripe signature verification failed: {result.error_message}"
        )

    try:
        event = json.loads(raw_body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON payload.")

    event_type = event.get("type", "unknown")
    event_id = event.get("id", f"evt_{int(time.time()*1000)}")

    # Deduplicate webhook delivery via Redis
    await redis_manager.ensure_connected()
    dedup_key = f"billing:webhook:stripe:{event_id}"
    already_processed = await redis_manager.client.get(dedup_key)
    if already_processed:
        return {"status": "success", "message": "Webhook already processed (idempotent bypass).", "event_id": event_id}

    await redis_manager.client.set(dedup_key, "1", ex=86400)

    return {
        "status": "success",
        "provider": "stripe",
        "verified": True,
        "event_type": event_type,
        "event_id": event_id
    }


@router.post("/webhook/razorpay")
async def handle_razorpay_webhook(
    request: Request,
    x_razorpay_signature: Optional[str] = Header(None, alias="X-Razorpay-Signature")
):
    """
    Receives Razorpay payment webhooks with HMAC-SHA256 signature verification.

    Args:
        request (Request): HTTP request object or incoming endpoint payload model.
        x_razorpay_signature (Optional[str]): Parameter for x razorpay signature. (default: Header(None, alias='X-Razorpay-Signature'))

    Raises:
        HTTPException: If an error or invalid state occurs during execution.
    """
    if not x_razorpay_signature:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required X-Razorpay-Signature header."
        )

    raw_body = await request.body()
    result = billing_verifier.verify_razorpay_signature(raw_body, x_razorpay_signature)

    if not result.is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Razorpay signature verification failed: {result.error_message}"
        )

    try:
        event = json.loads(raw_body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON payload.")

    event_name = event.get("event", "payment.captured")
    return {
        "status": "success",
        "provider": "razorpay",
        "verified": True,
        "event": event_name
    }


@router.post("/meter")
async def record_usage_meter(
    request: Request,
    x_billing_signature: Optional[str] = Header(None, alias="X-Billing-Signature"),
    x_billing_timestamp: Optional[float] = Header(None, alias="X-Billing-Timestamp")
):
    """
    Records signed token usage metering metrics for enterprise tenant billing.

    Args:
        request (Request): HTTP request object or incoming endpoint payload model.
        x_billing_signature (Optional[str]): Parameter for x billing signature. (default: Header(None, alias='X-Billing-Signature'))
        x_billing_timestamp (Optional[float]): Parameter for x billing timestamp. (default: Header(None, alias='X-Billing-Timestamp'))

    Raises:
        HTTPException: If an error or invalid state occurs during execution.
    """
    if not x_billing_signature or x_billing_timestamp is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required X-Billing-Signature or X-Billing-Timestamp headers."
        )

    raw_body = await request.body()
    result = billing_verifier.verify_enterprise_billing_signature(
        payload=raw_body,
        signature=x_billing_signature,
        timestamp=x_billing_timestamp
    )

    if not result.is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Billing signature verification failed: {result.error_message}"
        )

    payload = json.loads(raw_body)
    tenant_id = payload.get("tenant_id", "default_tenant")
    tokens_consumed = payload.get("tokens_consumed", 0)

    # Record token usage against Redis meter
    await redis_manager.ensure_connected()
    meter_key = f"billing:meter:{tenant_id}:tokens"
    total_tokens = await redis_manager.client.get(meter_key)
    new_total = (int(total_tokens) if total_tokens else 0) + tokens_consumed
    await redis_manager.client.set(meter_key, str(new_total))

    return {
        "status": "success",
        "tenant_id": tenant_id,
        "tokens_added": tokens_consumed,
        "cumulative_tokens": new_total,
        "signature_verified": True
    }
