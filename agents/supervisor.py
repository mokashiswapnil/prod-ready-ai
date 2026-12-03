"""
System 1 + System 2 Enterprise Agent Supervisor.
Combines sub-200ms Jev System One fast-path ingress routing and guardrails
with System Two ReWOO Multi-Agent Planning & LangGraph execution.
"""

import logging
import uuid
from typing import Any, Dict, Optional
from pydantic import BaseModel

from gateway.intent_classifier import ingress_classifier, IngressClassificationResult
from agents.orchestrator import MultiAgentOrchestrator, OrchestrationResult
from agents.langgraph_orchestrator import langgraph_orchestrator
from agents.state import BlackboardState
from mcp.tools import mcp_tools_manager
from mcp.protocol import MCPMetaParams
from security.quarantined_reader import quarantined_reader

logger = logging.getLogger("agents.supervisor")


class SupervisorResponse(BaseModel):
    task_id: str
    status: str  # "COMPLETED", "FAST_PATH_RAG", "BLOCKED_BY_POLICY", "PAUSED_FOR_HITL", "ERROR"
    final_response: Optional[str] = None
    refusal_reason: Optional[str] = None
    approval_prompt: Optional[str] = None
    proposal: Optional[Dict[str, Any]] = None
    system1_routing: Dict[str, Any]
    blackboard: Dict[str, Any]


class EnterpriseSupervisor:
    """
    Ingress Supervisor executing Jev System 1 evaluation before System 2 multi-agent planning.
    Supports both MultiAgentOrchestrator and LangGraphOrchestrator execution engines.
    """

    def __init__(self, classifier=None, orchestrator=None):
        self.classifier = classifier or ingress_classifier
        self.orchestrator = orchestrator or MultiAgentOrchestrator

    async def run(
        self,
        prompt: str,
        tenant_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_role: str = "member",
        context_tainted: bool = False,
        trace_id: Optional[str] = None,
        engine: str = "multi_agent",
        untrusted_content: Optional[str] = None
    ) -> SupervisorResponse:
        t_id = task_id or f"task_{uuid.uuid4().hex[:12]}"
        s_id = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        tr_id = trace_id or f"trace_{uuid.uuid4().hex[:8]}"

        effective_prompt = prompt
        effective_tainted = context_tainted
        if untrusted_content:
            extracted = await quarantined_reader.extract_safe_content(
                untrusted_content,
                source_label="supervisor_ingress"
            )
            effective_tainted = True
            effective_prompt = f"{prompt}\n\n[Quarantined Summary]: {extracted.clean_summary}"

        # =========================================================================
        # 1. System 1 Fast-Path Decision & Prompt Injection Guardrail
        # =========================================================================
        classification: IngressClassificationResult = await self.classifier.classify_and_route(
            query=effective_prompt,
            user_role=user_role,
            trace_id=tr_id
        )

        sys1_metadata = classification.decision.model_dump()

        # Gate 1: Security Block
        if classification.is_blocked:
            logger.warning(
                f"[SYSTEM1_INJECTION_BLOCK] Security refusal for task {t_id} (prob={classification.decision.prompt_injection_prob:.2f})"
            )
            bb_state: BlackboardState = {
                "task_id": t_id,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "user_role": user_role,
                "session_id": s_id,
                "original_prompt": effective_prompt,
                "context_tainted": effective_tainted,
                "status": "BLOCKED_BY_POLICY",
                "final_response": classification.refusal_reason,
                "trace_id": tr_id,
                "system1_routing": sys1_metadata
            }
            return SupervisorResponse(
                task_id=t_id,
                status="BLOCKED_BY_POLICY",
                final_response=classification.refusal_reason,
                refusal_reason=classification.refusal_reason,
                system1_routing=sys1_metadata,
                blackboard=dict(bb_state)
            )

        # Gate 2: High-Confidence Simple FAQ Fast-Path Bypass
        if classification.is_fast_path and classification.target_route == "rag_fast_path":
            logger.info(f"[Supervisor] Routing task {t_id} to single-step RAG fast path.")
            meta = MCPMetaParams(
                trace_id=tr_id,
                tenant_id=tenant_id,
                user_id=user_id,
                context_tainted=effective_tainted
            )
            # Execute single-step knowledge lookup without spawning multi-agent workers
            rag_output = await mcp_tools_manager.execute_tool(
                "knowledge_search",
                {"query": effective_prompt, "top_k": 3},
                meta
            )
            faq_answer = f"Fast-Path Verified Answer: Retrieved {len(rag_output.get('documents', []))} verified documents for query: {effective_prompt}"

            bb_state: BlackboardState = {
                "task_id": t_id,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "user_role": user_role,
                "session_id": s_id,
                "original_prompt": effective_prompt,
                "context_tainted": effective_tainted,
                "status": "COMPLETED",
                "final_response": faq_answer,
                "trace_id": tr_id,
                "system1_routing": sys1_metadata
            }
            return SupervisorResponse(
                task_id=t_id,
                status="FAST_PATH_RAG",
                final_response=faq_answer,
                refusal_reason=None,
                system1_routing=sys1_metadata,
                blackboard=dict(bb_state)
            )

        # =========================================================================
        # 2. System 2 ReWOO Multi-Agent Planning & Execution
        # =========================================================================
        selected_orchestrator = (
            langgraph_orchestrator
            if engine == "langgraph" and self.orchestrator is MultiAgentOrchestrator
            else self.orchestrator
        )
        logger.info(f"[Supervisor] Routing task {t_id} to System 2 orchestrator (engine={engine}).")
        res = await selected_orchestrator.run(
            prompt=effective_prompt,
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=s_id,
            task_id=t_id,
            user_role=user_role,
            context_tainted=effective_tainted,
            trace_id=tr_id
        )

        # Normalize either LangGraphAgentState (dict) or OrchestrationResult (BaseModel)
        if isinstance(res, dict):
            bb_dict = dict(res)
            bb_dict["system1_routing"] = sys1_metadata
            return SupervisorResponse(
                task_id=res.get("task_id", t_id),
                status=res.get("status", "COMPLETED"),
                final_response=res.get("final_response"),
                refusal_reason=None,
                approval_prompt=res.get("approval_prompt"),
                proposal=res.get("proposal"),
                system1_routing=sys1_metadata,
                blackboard=bb_dict
            )

        bb_dict = dict(res.blackboard)
        bb_dict["system1_routing"] = sys1_metadata

        return SupervisorResponse(
            task_id=t_id,
            status=res.status,
            final_response=res.final_response,
            refusal_reason=None,
            approval_prompt=res.approval_prompt,
            proposal=res.proposal.model_dump() if res.proposal else None,
            system1_routing=sys1_metadata,
            blackboard=bb_dict
        )


supervisor = EnterpriseSupervisor()
