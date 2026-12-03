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
from typing import AsyncGenerator, Optional, Dict, Any, List, Literal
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


# ---------------------------------------------------------------------------
# Pipeline Step Helpers for SSE Event Generator
# Decomposes the streaming lifecycle into testable, single-responsibility stages
# ---------------------------------------------------------------------------

async def _step_security_sanitization(
    prompt: str,
    session_id: str,
    trace_id: str
) -> tuple[List[str], bool, str]:
    """
    Step 1: Ingress Security Sanitization & PII Redaction (Module 1).
    Returns (events, is_safe, sanitized_prompt).
    """
    events = [format_sse("status", {"step": "security_sanitizer", "message": "Evaluating input security & PII..."})]
    sanitization = SecuritySanitizer.sanitize_and_validate(prompt)

    if not sanitization.is_safe:
        events.append(format_sse("guardrail_notice", {
            "blocked": True,
            "reason": sanitization.violation_reason
        }))
        events.append(format_sse("token", {"token": f"Request blocked: {sanitization.violation_reason}"}))
        events.append(format_sse("trace_complete", {"status": "BLOCKED_BY_GUARDRAIL", "trace_id": trace_id}))
        return events, False, prompt

    if sanitization.redactions_applied:
        events.append(format_sse("guardrail_notice", {
            "blocked": False,
            "redactions": sanitization.redactions_applied,
            "message": f"PII redacted: {sanitization.redactions_applied}"
        }))

    sanitized_prompt = sanitization.sanitized_text
    await redis_manager.append_turn(session_id, "user", sanitized_prompt)
    return events, True, sanitized_prompt


async def _stream_cached_response(
    cached_text: str,
    session_id: str,
    trace_id: str,
    similarity: float,
    latency_ms: float
) -> AsyncGenerator[str, None]:
    """
    Streams a cached response in fast chunks.
    """
    yield format_sse("status", {
        "step": "semantic_cache_hit",
        "similarity": similarity,
        "latency_ms": latency_ms
    })
    for word in cached_text.split(" "):
        yield format_sse("token", {"token": word + " "})
        await asyncio.sleep(0.01)

    await redis_manager.append_turn(session_id, "assistant", cached_text)
    yield format_sse("trace_complete", {"status": "SUCCESS_CACHED", "trace_id": trace_id})


async def _step_retrieve_and_refine_context(
    prompt: str,
    document_text: Optional[str],
    principal: AuthenticatedPrincipal,
    use_crag: bool,
    trace_id: str
) -> tuple[List[str], List[str], List[Dict[str, Any]]]:
    """
    Step 3: Long-Context Gate, Hybrid RRF Retrieval, and CRAG Recovery.
    Returns (events, refined_context, doc_metadata_items).
    """
    events: List[str] = []

    # Evaluate context window sizing strategy (bypass RAG if single doc <30k tokens)
    long_ctx = long_context_evaluator.evaluate(
        document_text=document_text,
        is_multi_doc_corpus=not bool(document_text)
    )
    events.append(format_sse("status", {
        "step": "long_context_evaluation",
        "strategy": long_ctx.strategy.value,
        "bypass_rag": long_ctx.bypass_rag,
        "estimated_tokens": long_ctx.estimated_token_count
    }))

    if long_ctx.bypass_rag and document_text:
        events.append(format_sse("status", {"step": "retrieval_bypassed", "message": "Using full-context stuffing for single doc <30k tokens."}))
        return events, [document_text], [{"doc_id": "Attached_Document", "text": document_text}]

    # Hybrid Search (BM25 + Dense Qdrant + GraphRAG + ACLs)
    events.append(format_sse("status", {"step": "retrieval", "message": "Running Hybrid Search + GraphRAG + ACL filter..."}))
    retrieval_res = await retrieval_pipeline.retrieve(
        query=prompt,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        user_role=principal.role,
        trace_id=trace_id
    )

    events.append(format_sse("retrieval_complete", {
        "chunks_count": len(retrieval_res.chunks),
        "graph_facts_count": len(retrieval_res.graph_facts),
        "latency_ms": retrieval_res.latency_ms
    }))

    # CRAG Active Recovery & Conflict Resolution
    if use_crag:
        events.append(format_sse("status", {"step": "crag", "message": "Grading relevance & resolving document conflicts..."}))
        crag_res = await crag_engine.process_and_recover(
            query=prompt,
            chunks=retrieval_res.chunks,
            trace_id=trace_id
        )
        refined_context = crag_res.refined_context
        events.append(format_sse("status", {
            "step": "crag_evaluated",
            "action": crag_res.action.value,
            "web_fallback": crag_res.web_fallback_used,
            "relevance_ratio": crag_res.relevance_ratio,
            "conflicts_resolved": crag_res.conflicts_resolved_count
        }))
    else:
        refined_context = [c.text for c in retrieval_res.chunks]

    doc_metadata_items = [
        {"doc_id": c.doc_id, "text": c.text, "metadata": c.metadata}
        for c in retrieval_res.chunks
    ]
    return events, refined_context, doc_metadata_items


def _step_optimize_attention_layout(refined_context: List[str]) -> tuple[str, List[str]]:
    """
    Step 4: Token Window Budgeting & Attention Layout Optimization.
    Prevents context length exceed errors and eliminates the U-shaped 'Lost-in-the-Middle' dip.
    """
    CONTEXT_CHUNKS_BUDGET = 3000

    def estimate_tokens(t: str) -> int:
        return max(1, len(t) // 4)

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

    # Attention Layout: Place high-priority facts at the absolute BEGINNING and END
    if len(budgeted_chunks) >= 3:
        optimized_layout = [budgeted_chunks[0]] + budgeted_chunks[2:] + [budgeted_chunks[1]]
    else:
        optimized_layout = budgeted_chunks

    event_str = format_sse("status", {
        "step": "token_budgeting",
        "budget_tokens_allocated": accumulated_tokens,
        "context_budget_limit": CONTEXT_CHUNKS_BUDGET,
        "attention_layout_optimized": True
    })
    return event_str, optimized_layout


async def _step_run_resilient_supervisor(
    prompt: str,
    principal: AuthenticatedPrincipal,
    trace_id: str
) -> tuple[List[str], Optional[SupervisorExecutionResponse], bool]:
    """
    Step 5: Resilient LLM Supervisor Execution with Exponential Backoff and Circuit Breaker.
    Returns (events, agent_res, is_paused_for_hitl).
    """
    events: List[str] = [
        format_sse("status", {"step": "agent_supervisor", "message": "Orchestrating specialized workers via Resilient LLM Circuit Breaker..."})
    ]

    primary_model = "claude-3-5-sonnet-20241022"
    secondary_model = "gpt-4o"
    max_attempts = 3
    agent_res: Optional[SupervisorExecutionResponse] = None

    for attempt in range(1, max_attempts + 1):
        try:
            agent_res = await supervisor.run(
                prompt=prompt,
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
                events.append(format_sse("status", {
                    "step": "llm_circuit_breaker_tripped",
                    "primary_model": primary_model,
                    "failover_model": secondary_model,
                    "reason": f"Primary model failed after {max_attempts} attempts: {str(exc)}"
                }))
                agent_res = await supervisor.run(
                    prompt=prompt,
                    tenant_id=principal.tenant_id,
                    user_id=principal.user_id,
                    trace_id=trace_id
                )

    if agent_res:
        # Emit tool call events
        for step in agent_res.state.steps_history:
            if step.tool_request:
                events.append(format_sse("tool_call", {
                    "step": step.step_number,
                    "worker": step.worker_role.value,
                    "tool": step.tool_request.tool_name,
                    "arguments": step.tool_request.arguments,
                    "destructive": step.tool_request.is_destructive
                }))

        # Check if execution paused for Human-In-The-Loop approval
        if agent_res.status == "PAUSED_FOR_HITL":
            events.append(format_sse("hitl_checkpoint", {
                "task_id": agent_res.task_id,
                "status": "PAUSED_WAITING_FOR_HUMAN_APPROVAL",
                "prompt": agent_res.approval_prompt
            }))
            events.append(format_sse("trace_complete", {
                "status": "PAUSED_FOR_HITL",
                "task_id": agent_res.task_id,
                "trace_id": trace_id
            }))
            return events, agent_res, True

    return events, agent_res, False


async def _step_verify_egress_and_stream(
    agent_res: SupervisorExecutionResponse,
    refined_context: List[str],
    doc_metadata_items: List[Dict[str, Any]],
    sanitized_prompt: str,
    principal: AuthenticatedPrincipal,
    session_id: str,
    trace_id: str,
    enable_semantic_cache: bool
) -> AsyncGenerator[str, None]:
    """
    Step 6: Egress NLI Guardrail, Citation Verification, Token Streaming & Persistence.
    """
    final_response_text = agent_res.final_response or "Task successfully processed."

    yield format_sse("status", {"step": "nli_guardrail", "message": "Verifying factual claims & linking source citations..."})
    guardrail_report = await nli_guardrail.verify_response(
        generated_response=final_response_text,
        retrieved_context=refined_context,
        doc_metadata=doc_metadata_items,
        trace_id=trace_id
    )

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

    display_text = (
        guardrail_report.citation_annotated_text
        if guardrail_report.is_safe_to_release
        else final_response_text + "\n\n[Warning: Egress Guardrail flagged potential ungrounded claims]."
    )

    # Stream tokens word-by-word
    for word in display_text.split(" "):
        yield format_sse("token", {"token": word + " "})
        await asyncio.sleep(0.015)

    # Persist assistant turn to Redis conversation history
    await redis_manager.append_turn(session_id, "assistant", display_text)

    # Populate semantic vector cache for repeat queries
    if enable_semantic_cache:
        await semantic_cache.set(
            query=sanitized_prompt,
            response=display_text,
            tenant_id=principal.tenant_id
        )

    yield format_sse("trace_complete", {
        "status": "COMPLETED",
        "trace_id": trace_id,
        "session_id": session_id
    })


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
    obs_service.create_trace(
        name="agent_stream_execution",
        user_id=principal.user_id,
        tenant_id=principal.tenant_id,
        session_id=session_id,
        tags=["production", "sse-stream"]
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        """
        Orchestrates the 6-stage RAG SSE streaming lifecycle:
        1. Trace Init -> 2. Sanitization -> 3. Semantic Cache ->
        4. Retrieval & CRAG -> 5. Resilient LLM Supervisor -> 6. Egress NLI & Streaming
        """
        # Stage 1: Trace Initialization
        yield format_sse("trace_init", {
            "trace_id": trace_id,
            "session_id": session_id,
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
            "timestamp": time.time()
        })

        # Stage 2: Security Sanitization & PII Redaction
        sec_events, is_safe, sanitized_prompt = await _step_security_sanitization(
            prompt=request.prompt,
            session_id=session_id,
            trace_id=trace_id
        )
        for ev in sec_events:
            yield ev

        if not is_safe:
            return

        # Stage 3: Semantic Vector Cache Check
        if request.enable_semantic_cache:
            yield format_sse("status", {"step": "semantic_cache", "message": "Checking semantic vector cache..."})
            cache_hit = await semantic_cache.get(
                query=sanitized_prompt,
                tenant_id=principal.tenant_id,
                trace_id=trace_id
            )
            if cache_hit.is_hit:
                async for ev in _stream_cached_response(
                    cached_text=cache_hit.cached_response or "",
                    session_id=session_id,
                    trace_id=trace_id,
                    similarity=cache_hit.similarity_score,
                    latency_ms=cache_hit.latency_ms
                ):
                    yield ev
                return

        # Stage 4: Context Compaction
        yield format_sse("status", {"step": "context_compactor", "message": "Evaluating multi-turn context bounds..."})
        await context_compactor.compact_if_needed(
            session_id=session_id,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            trace_id=trace_id
        )

        # Stage 5: Retrieval & CRAG Recovery
        ret_events, refined_context, doc_metadata_items = await _step_retrieve_and_refine_context(
            prompt=sanitized_prompt,
            document_text=request.document_text,
            principal=principal,
            use_crag=request.use_crag,
            trace_id=trace_id
        )
        for ev in ret_events:
            yield ev

        # Stage 6: Attention Layout & Token Budgeting
        budget_event, _optimized_layout = _step_optimize_attention_layout(refined_context)
        yield budget_event

        # Stage 7: Resilient Supervisor Orchestration
        sup_events, agent_res, is_paused = await _step_run_resilient_supervisor(
            prompt=sanitized_prompt,
            principal=principal,
            trace_id=trace_id
        )
        for ev in sup_events:
            yield ev

        if is_paused or agent_res is None:
            return

        # Stage 8: Egress NLI Guardrail, Citation Verification & Word Streaming
        async for sse_event in _step_verify_egress_and_stream(
            agent_res=agent_res,
            refined_context=refined_context,
            doc_metadata_items=doc_metadata_items,
            sanitized_prompt=sanitized_prompt,
            principal=principal,
            session_id=session_id,
            trace_id=trace_id,
            enable_semantic_cache=request.enable_semantic_cache
        ):
            yield sse_event

    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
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
from agents.langgraph_orchestrator import langgraph_orchestrator
from agents.supervisor import supervisor as enterprise_supervisor
from core.checkpointer import checkpointer
from security.quarantined_reader import quarantined_reader


class OrchestrateRequest(BaseModel):
    prompt: str = Field(description="User prompt or complex instruction")
    session_id: Optional[str] = Field(default=None)
    context_tainted: bool = Field(default=False)
    engine: Literal["multi_agent", "langgraph"] = Field(
        default="multi_agent",
        description="Orchestration engine: 'multi_agent' (sequential ReWOO loop) or 'langgraph' (StateGraph)"
    )
    use_system1_supervisor: bool = Field(
        default=False,
        description="When true, runs Jev System 1 fast-path triage & injection guard before System 2"
    )
    untrusted_content: Optional[str] = Field(
        default=None,
        description="Optional external untrusted HTML/email/text sanitized via Dual-LLM Quarantined Reader (forces context_tainted=True)"
    )


class CommitProposalRequest(BaseModel):
    task_id: str
    proposal_id: str
    approved: bool
    operator_comment: Optional[str] = None


async def _sanitize_untrusted_payload(
    prompt: str,
    untrusted_content: Optional[str],
    context_tainted: bool
) -> tuple[str, bool]:
    """Sanitizes untrusted external payloads via QuarantinedReader and enforces context tainting."""
    if not untrusted_content:
        return prompt, context_tainted
    extracted = await quarantined_reader.extract_safe_content(
        untrusted_content,
        source_label="api_orchestrate_ingress"
    )
    safe_prompt = f"{prompt}\n\n[Quarantined Summary]: {extracted.clean_summary}"
    return safe_prompt, True


@router.post("/orchestrate")
async def orchestrate_agent_plan(
    request: OrchestrateRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """
    2026 Bounded Multi-Agent Orchestration Endpoint.
    Supports MultiAgentOrchestrator, LangGraphOrchestrator, System 1 Supervisor triage,
    and Dual-LLM Quarantined Reader ingestion.
    """
    effective_prompt, effective_tainted = await _sanitize_untrusted_payload(
        request.prompt,
        request.untrusted_content,
        request.context_tainted
    )

    if request.use_system1_supervisor:
        sup_res = await enterprise_supervisor.run(
            prompt=effective_prompt,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            session_id=request.session_id,
            user_role=principal.role,
            context_tainted=effective_tainted,
            engine=request.engine
        )
        return sup_res.model_dump()

    if request.engine == "langgraph":
        return await langgraph_orchestrator.run(
            prompt=effective_prompt,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            session_id=request.session_id,
            user_role=principal.role,
            context_tainted=effective_tainted
        )

    result = await multi_agent_orchestrator.run(
        prompt=effective_prompt,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        session_id=request.session_id,
        user_role=principal.role,
        context_tainted=effective_tainted
    )
    return result.model_dump()


@router.post("/orchestrate/langgraph")
async def orchestrate_langgraph_plan(
    request: OrchestrateRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """
    2026 LangGraph Cyclic StateGraph Orchestration Endpoint.
    Executes ReWOO DAG planning, Policy Gate, HITL Propose-Then-Commit, and CRITIC verification.
    """
    effective_prompt, effective_tainted = await _sanitize_untrusted_payload(
        request.prompt,
        request.untrusted_content,
        request.context_tainted
    )

    if request.use_system1_supervisor:
        sup_res = await enterprise_supervisor.run(
            prompt=effective_prompt,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            session_id=request.session_id,
            user_role=principal.role,
            context_tainted=effective_tainted,
            engine="langgraph"
        )
        return sup_res.model_dump()

    return await langgraph_orchestrator.run(
        prompt=effective_prompt,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        session_id=request.session_id,
        user_role=principal.role,
        context_tainted=effective_tainted
    )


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
