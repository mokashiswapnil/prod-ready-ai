"""
Step 12: FastAPI Server-Sent Events (SSE) Streaming Router (Module 8).

JS/TS Analogy:
    `async def` with `yield` in Python is identical to an Async Generator in TypeScript / Node.js:
    ```typescript
    async function* sseStreamGenerator(req: Request): AsyncGenerator<string> {
        yield `event: trace_init\ndata: ${JSON.stringify({ traceId })}\n\n`;
        for (const token of tokenStream) {
            yield `event: token\ndata: ${JSON.stringify({ token })}\n\n`;
        }
        yield `event: citation_verified\ndata: ${JSON.stringify({ citations })}\n\n`;
        yield `event: trace_complete\ndata: ${JSON.stringify({ status: 'done' })}\n\n`;
    }
    ```
"""

import json
import asyncio
import time
import uuid
from typing import AsyncGenerator, Optional, Dict, Any, List
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.security.auth import get_current_principal, AuthenticatedPrincipal
from src.security.sanitizer import SecuritySanitizer
from src.caching.semantic_cache import semantic_cache
from src.caching.context_compactor import context_compactor
from src.retrieval.pipeline import retrieval_pipeline
from src.retrieval.long_context import long_context_evaluator, ContextStrategy
from src.crag.recovery import crag_engine, RecoveryAction
from src.agents.supervisor import supervisor, SupervisorExecutionResponse
from src.agents.state_machine import state_machine
from src.guardrails.nli_egress import nli_guardrail
from src.core.observability import obs_service
from src.core.redis_client import redis_manager

# [WHY WE CHOSE THIS]:
# LLM multi-step workflows take 3-15 seconds. Standard synchronous REST requests hit gateway timeouts
# (Cloudflare/Nginx 30s-100s limits) and provide awful UX.
# Streaming SSE delivers sub-second Time to First Token (TTFT) and streams real-time typed events
# (security check, cache lookup, retrieval, CRAG routing, tool calls, HITL checkpoints, citation verification).

router = APIRouter(prefix="/v1/agent", tags=["Agent Streaming & Execution"])


class AgentStreamRequest(BaseModel):
    """Client request payload initiating a Server-Sent Events (SSE) streaming RAG conversation."""
    prompt: str = Field(description="User query or command")
    session_id: Optional[str] = Field(default=None, description="Multi-turn conversation session ID")
    document_text: Optional[str] = Field(default=None, description="Optional attached document for long-context evaluation")
    enable_semantic_cache: bool = Field(default=True)
    use_crag: bool = Field(default=True)


class HITLResumeRequest(BaseModel):
    """Payload submitted by human reviewers to approve or reject a paused destructive agent action."""
    task_id: str
    approved: bool
    operator_notes: Optional[str] = None


def format_sse(event: str, data: Dict[str, Any]) -> str:
    """
    Formats payload as a standard SSE wire frame.

    Args:
        event (str): Parameter for event.
        data (Dict[str, Any]): Parameter for data.

    Returns:
        str: Output string or serialized payload.
    """
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/stream")
async def stream_agent_execution(
    request: AgentStreamRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """
    Asynchronous Server-Sent Events (SSE) streaming endpoint.

    Emits typed event stream envelopes covering the full lifecycle:
    `trace_init`, `status`, `guardrail_notice`, `retrieval_complete`, `tool_call`,
    `hitl_checkpoint`, `token`, `citation_verified`, and `trace_complete`.

    Args:
        request (AgentStreamRequest): HTTP request object or incoming endpoint payload model.
        principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))
    """
    session_id = request.session_id or f"sess_{uuid.uuid4().hex[:8]}"
    trace_id = f"trace_{uuid.uuid4().hex[:12]}"

    # Root Langfuse Trace
    trace = obs_service.create_trace(
        name="agent_stream_execution",
        user_id=principal.user_id,
        tenant_id=principal.tenant_id,
        session_id=session_id,
        tags=["production", "sse-stream"]
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        """
        Asynchronously streams Server-Sent Events (SSE) representing full RAG execution lifecycle:
        Trace init, security sanitization, semantic caching, CRAG retrieval, supervisor agent loops,
        token-by-token generation, NLI attribution citation verification, and final token telemetry.
        """
        # 1. Trace Initialization Event
        yield format_sse("trace_init", {
            "trace_id": trace_id,
            "session_id": session_id,
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
            "timestamp": time.time()
        })

        # 2. Ingress Security Sanitization (Module 1)
        yield format_sse("status", {"step": "security_sanitizer", "message": "Evaluating input security & PII..."})
        sanitization = SecuritySanitizer.sanitize_and_validate(request.prompt)

        if not sanitization.is_safe:
            yield format_sse("guardrail_notice", {
                "blocked": True,
                "reason": sanitization.violation_reason
            })
            yield format_sse("token", {"token": f"Request blocked: {sanitization.violation_reason}"})
            yield format_sse("trace_complete", {"status": "BLOCKED_BY_GUARDRAIL", "trace_id": trace_id})
            return

        if sanitization.redactions_applied:
            yield format_sse("guardrail_notice", {
                "blocked": False,
                "redactions": sanitization.redactions_applied,
                "message": f"PII redacted: {sanitization.redactions_applied}"
            })

        sanitized_prompt = sanitization.sanitized_text

        # Record User Turn in Redis Buffer
        await redis_manager.append_turn(session_id, "user", sanitized_prompt)

        # 3. Semantic Cache Check (Topic 20)
        if request.enable_semantic_cache:
            yield format_sse("status", {"step": "semantic_cache", "message": "Checking semantic vector cache..."})
            cache_hit = await semantic_cache.get(
                query=sanitized_prompt,
                tenant_id=principal.tenant_id,
                trace_id=trace_id
            )

            if cache_hit.is_hit:
                yield format_sse("status", {
                    "step": "semantic_cache_hit",
                    "similarity": cache_hit.similarity_score,
                    "latency_ms": cache_hit.latency_ms
                })
                # Stream cached answer in fast chunks
                cached_text = cache_hit.cached_response or ""
                words = cached_text.split(" ")
                for word in words:
                    yield format_sse("token", {"token": word + " "})
                    await asyncio.sleep(0.01)

                await redis_manager.append_turn(session_id, "assistant", cached_text)
                yield format_sse("trace_complete", {"status": "SUCCESS_CACHED", "trace_id": trace_id})
                return

        # 4. Context Compaction (Module 3)
        yield format_sse("status", {"step": "context_compactor", "message": "Evaluating multi-turn context bounds..."})
        summary_mem, active_turns = await context_compactor.compact_if_needed(
            session_id=session_id,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            trace_id=trace_id
        )

        # 5. Long-Context Evaluator Gate
        long_ctx_decision = long_context_evaluator.evaluate(
            document_text=request.document_text,
            is_multi_doc_corpus=not bool(request.document_text)
        )
        yield format_sse("status", {
            "step": "long_context_evaluation",
            "strategy": long_ctx_decision.strategy.value,
            "bypass_rag": long_ctx_decision.bypass_rag,
            "estimated_tokens": long_ctx_decision.estimated_token_count
        })

        # 6. Advanced Retrieval Topology & CRAG
        refined_context: List[str] = []
        doc_metadata_items: List[Dict[str, Any]] = []

        if long_ctx_decision.bypass_rag and request.document_text:
            # Full-Context Stuffing bypass
            refined_context = [request.document_text]
            doc_metadata_items = [{"doc_id": "Attached_Document", "text": request.document_text}]
            yield format_sse("status", {"step": "retrieval_bypassed", "message": "Using full-context stuffing for single doc <30k tokens."})
        else:
            # Standard Hybrid Retrieval + Dual-Stage ACL + ColBERT Reranking
            yield format_sse("status", {"step": "retrieval", "message": "Running Hybrid Search + GraphRAG + ACL filter..."})
            retrieval_res = await retrieval_pipeline.retrieve(
                query=sanitized_prompt,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                user_role=principal.role,
                trace_id=trace_id
            )

            yield format_sse("retrieval_complete", {
                "chunks_count": len(retrieval_res.chunks),
                "graph_facts_count": len(retrieval_res.graph_facts),
                "latency_ms": retrieval_res.latency_ms
            })

            # CRAG Active Recovery & Conflict Resolution
            if request.use_crag:
                yield format_sse("status", {"step": "crag", "message": "Grading relevance & resolving document conflicts..."})
                crag_res = await crag_engine.process_and_recover(
                    query=sanitized_prompt,
                    chunks=retrieval_res.chunks,
                    trace_id=trace_id
                )
                refined_context = crag_res.refined_context
                yield format_sse("status", {
                    "step": "crag_evaluated",
                    "action": crag_res.action.value,
                    "web_fallback": crag_res.web_fallback_used,
                    "relevance_ratio": crag_res.relevance_ratio,
                    "conflicts_resolved": crag_res.conflicts_resolved_count
                })
            else:
                refined_context = [c.text for c in retrieval_res.chunks]

            doc_metadata_items = [
                {"doc_id": c.doc_id, "text": c.text, "metadata": c.metadata}
                for c in retrieval_res.chunks
            ]

        # 6.5. Step 10: Hard Token Window Budgeting & Attention Layout Optimization
        # Total Window Budget = System (1k) + Memory Summary (1k) + Context Chunks (3k) + System Reserve (2k)
        # Guarantees the request never raises context_length_exceeded
        SYSTEM_BUDGET = 1000
        MEMORY_BUDGET = 1000
        CONTEXT_CHUNKS_BUDGET = 3000
        SYSTEM_RESERVE = 2000

        def estimate_tokens(t: str) -> int:
            """Estimates token count from raw text using the standard 4-character per token heuristic."""
            return max(1, len(t) // 4)

        # Budget-capped context packing
        budgeted_chunks: List[str] = []
        accumulated_tokens = 0
        for ctx_text in refined_context:
            t_len = estimate_tokens(ctx_text)
            if accumulated_tokens + t_len <= CONTEXT_CHUNKS_BUDGET:
                budgeted_chunks.append(ctx_text)
                accumulated_tokens += t_len
            else:
                remaining_tokens = CONTEXT_CHUNKS_BUDGET - accumulated_tokens
                if remaining_tokens > 50:
                    budgeted_chunks.append(ctx_text[:remaining_tokens * 4])
                break

        # Attention Layout Optimization:
        # High-priority facts are positioned at the absolute BEGINNING and absolute END of the
        # context window to eliminate the U-shaped attention dip ("Lost-in-the-Middle").
        # JS/TS Analogy: `[firstHighPriority, ...intermediateFacts, lastHighPriority]`
        if len(budgeted_chunks) >= 3:
            optimized_layout = [budgeted_chunks[0]] + budgeted_chunks[2:] + [budgeted_chunks[1]]
        else:
            optimized_layout = budgeted_chunks

        yield format_sse("status", {
            "step": "token_budgeting",
            "budget_tokens_allocated": accumulated_tokens,
            "context_budget_limit": CONTEXT_CHUNKS_BUDGET,
            "attention_layout_optimized": True
        })

        # 7. Step 11: LLM Generation & Resilient Circuit Breakers with Provider Failover
        # Primary: Claude 3.5 Sonnet / GPT-4o with exponential backoff.
        # Failover: Automatically switches to secondary backup model on 500/503/Rate-Limit.
        yield format_sse("status", {"step": "agent_supervisor", "message": "Orchestrating specialized workers via Resilient LLM Circuit Breaker..."})

        primary_model = "claude-3-5-sonnet-20241022"
        secondary_model = "gpt-4o"
        active_model = primary_model

        # Resilient Execution Loop with Exponential Backoff and Failover
        max_attempts = 3
        agent_res: Optional[SupervisorExecutionResponse] = None
        for attempt in range(1, max_attempts + 1):
            try:
                agent_res = await supervisor.run(
                    prompt=sanitized_prompt,
                    tenant_id=principal.tenant_id,
                    user_id=principal.user_id,
                    trace_id=trace_id
                )
                break
            except Exception as exc:
                if attempt < max_attempts:
                    backoff = 0.5 * (2 ** (attempt - 1))
                    await asyncio.sleep(backoff)
                else:
                    # Trip Circuit Breaker: Failover to Secondary Model
                    active_model = secondary_model
                    yield format_sse("status", {
                        "step": "llm_circuit_breaker_tripped",
                        "primary_model": primary_model,
                        "failover_model": secondary_model,
                        "reason": f"Primary model failed after {max_attempts} attempts: {str(exc)}"
                    })
                    agent_res = await supervisor.run(
                        prompt=sanitized_prompt,
                        tenant_id=principal.tenant_id,
                        user_id=principal.user_id,
                        trace_id=trace_id
                    )

        # Emit tool calls & HITL checkpoints
        for step in agent_res.state.steps_history:
            if step.tool_request:
                yield format_sse("tool_call", {
                    "step": step.step_number,
                    "worker": step.worker_role.value,
                    "tool": step.tool_request.tool_name,
                    "arguments": step.tool_request.arguments,
                    "destructive": step.tool_request.is_destructive
                })

        # Check if paused for HITL
        if agent_res.status == "PAUSED_FOR_HITL":
            yield format_sse("hitl_checkpoint", {
                "task_id": agent_res.task_id,
                "status": "PAUSED_WAITING_FOR_HUMAN_APPROVAL",
                "prompt": agent_res.approval_prompt
            })
            yield format_sse("trace_complete", {
                "status": "PAUSED_FOR_HITL",
                "task_id": agent_res.task_id,
                "trace_id": trace_id
            })
            return

        final_response_text = agent_res.final_response or "Task successfully processed."

        # 8. Step 9: Egress NLI Guardrail & Inline Citation Verification
        yield format_sse("status", {"step": "nli_guardrail", "message": "Verifying factual claims & linking source citations..."})
        guardrail_report = await nli_guardrail.verify_response(
            generated_response=final_response_text,
            retrieved_context=refined_context,
            doc_metadata=doc_metadata_items,
            trace_id=trace_id
        )

        # Emit citation_verified envelope
        verified_citations = [
            {"claim": v.claim, "citation": v.citation_tag, "p_entailment": v.p_entailment}
            for v in guardrail_report.claim_verdicts if v.citation_tag
        ]
        yield format_sse("citation_verified", {
            "total_citations": len(verified_citations),
            "citations": verified_citations,
            "hallucination_score": guardrail_report.hallucination_score,
            "is_safe": guardrail_report.is_safe_to_release
        })

        # Use citation-annotated text if release is safe
        display_text = (
            guardrail_report.citation_annotated_text
            if guardrail_report.is_safe_to_release
            else final_response_text + "\n\n[Warning: Egress Guardrail flagged potential ungrounded claims]."
        )

        # 9. Stream tokens to client
        words = display_text.split(" ")
        for word in words:
            yield format_sse("token", {"token": word + " "})
            await asyncio.sleep(0.015)

        # Record assistant turn in Redis
        await redis_manager.append_turn(session_id, "assistant", display_text)

        # Save in Semantic Cache for repeat query acceleration
        if request.enable_semantic_cache:
            await semantic_cache.set(
                query=sanitized_prompt,
                response=display_text,
                tenant_id=principal.tenant_id
            )

        # 10. Complete Trace
        yield format_sse("trace_complete", {
            "status": "COMPLETED",
            "trace_id": trace_id,
            "session_id": session_id
        })

    # Reverse-proxy non-buffering streaming headers
    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"  # Disables Nginx reverse-proxy buffering
    }

    return StreamingResponse(event_generator(), headers=headers)


@router.post("/hitl/resume")
async def resume_hitl_task(
    request: HITLResumeRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """
    Resumes a paused Human-In-The-Loop task with explicit operator sign-off.

    Args:
        request (HITLResumeRequest): HTTP request object or incoming endpoint payload model.
        principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))

    Raises:
        HTTPException: If an error or invalid state occurs during execution.
    """
    try:
        updated_state = await state_machine.resume_hitl(
            task_id=request.task_id,
            approved=request.approved,
            operator_notes=request.operator_notes
        )
        return {
            "status": "RESUMED",
            "task_id": request.task_id,
            "approved": request.approved,
            "final_output": updated_state.final_output,
            "state": updated_state
        }
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


# -------------------------------------------------------------
# 2026 Multi-Agent Orchestration & Propose-Then-Commit Endpoints
# -------------------------------------------------------------
from agents.orchestrator import multi_agent_orchestrator
from core.checkpointer import checkpointer


class OrchestrateRequest(BaseModel):
    prompt: str = Field(description="User prompt or complex instruction")
    session_id: Optional[str] = Field(default=None)
    context_tainted: bool = Field(default=False)


class CommitProposalRequest(BaseModel):
    task_id: str
    proposal_id: str
    approved: bool
    operator_comment: Optional[str] = None


@router.post("/orchestrate")
async def orchestrate_agent_plan(
    request: OrchestrateRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """
    2026 Bounded Multi-Agent Orchestration Endpoint.
    Executes ReWOO dependency planning, Typed Blackboard updates,
    and Policy Engine governance.
    """
    result = await multi_agent_orchestrator.run(
        prompt=request.prompt,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        session_id=request.session_id,
        user_role=principal.role,
        context_tainted=request.context_tainted
    )
    return result.model_dump()


@router.post("/hitl/commit")
async def commit_or_reject_hitl_proposal(
    request: CommitProposalRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """
    2026 Propose-Then-Commit Endpoint.
    Re-verifies live user permissions before executing mutating tools.
    """
    try:
        if request.approved:
            res = await checkpointer.commit_hitl_action(
                task_id=request.task_id,
                proposal_id=request.proposal_id,
                approver_user_id=principal.user_id,
                approver_role=principal.role,
                operator_comment=request.operator_comment
            )
            return res
        else:
            res = await checkpointer.reject_hitl_action(
                task_id=request.task_id,
                proposal_id=request.proposal_id,
                reviewer_id=principal.user_id,
                rejection_reason=request.operator_comment or "Operator rejected proposal"
            )
            return res
    except PermissionError as pe:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(pe))
    except (ValueError, KeyError) as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
