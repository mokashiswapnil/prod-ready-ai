"""
Ingress Fast-Path & Intent Classifier using TypeSafe AI Jev System One.
Evaluates queries before triggering the heavy ReWOO/LangGraph planner.
Handles sub-200ms prompt injection refusal and single-step RAG fast-path routing.
"""

import logging
from typing import Any, Dict, Optional, Tuple
from pydantic import BaseModel, Field

from gateway.system_one_jev import system_one_gateway, IngressDecision

logger = logging.getLogger("gateway.intent_classifier")


class IngressClassificationResult(BaseModel):
    is_blocked: bool = False
    refusal_reason: Optional[str] = None
    is_fast_path: bool = False
    target_route: str = "multi_agent_workflow"  # "refusal", "rag_fast_path", "multi_agent_workflow"
    decision: IngressDecision


class IngressIntentClassifier:
    """
    Evaluates ingress queries before invoking System 2 Multi-Agent Planning.
    """

    def __init__(self, gateway=None):
        self.gateway = gateway or system_one_gateway

    async def classify_and_route(
        self,
        query: str,
        user_role: str = "member",
        trace_id: Optional[str] = None
    ) -> IngressClassificationResult:
        """
        Runs Jev System 1 route_ingress() and applies fast-path gating rules:
        1. prompt_injection >= 0.80 -> immediately block with security refusal & audit log.
        2. intent == 'simple_faq' and confidence >= 0.85 -> bypass heavy planner to RAG fast path.
        3. Else -> route to full multi-agent workflow.
        """
        tr_id = trace_id or "trace_ingress_classifier"
        decision = await self.gateway.route_ingress(query=query, user_role=user_role, trace_id=tr_id)

        # Rule 1: Prompt Injection / Adversarial Short-Circuit
        if decision.prompt_injection_prob >= 0.80:
            logger.error(
                f"[SYSTEM1_INJECTION_BLOCK] Query blocked by Jev System One: prob={decision.prompt_injection_prob:.2f}, "
                f"trace_id={tr_id}, model={decision.model_version}"
            )
            return IngressClassificationResult(
                is_blocked=True,
                refusal_reason="SecurityRefusal: Input rejected by System 1 prompt injection guardrail.",
                is_fast_path=True,
                target_route="refusal",
                decision=decision
            )

        # Rule 2: High-Confidence Simple FAQ Fast-Path Bypass
        if decision.intent_choice == "simple_faq" and decision.intent_confidence >= 0.85:
            logger.info(
                f"[System1:FastPath] Bypassing multi-agent planner for simple FAQ: conf={decision.intent_confidence:.2f}, "
                f"trace_id={tr_id}"
            )
            return IngressClassificationResult(
                is_blocked=False,
                refusal_reason=None,
                is_fast_path=True,
                target_route="rag_fast_path",
                decision=decision
            )

        # Rule 3: Complex / Multi-Step Planner Path
        return IngressClassificationResult(
            is_blocked=False,
            refusal_reason=None,
            is_fast_path=False,
            target_route="multi_agent_workflow",
            decision=decision
        )


ingress_classifier = IngressIntentClassifier()
