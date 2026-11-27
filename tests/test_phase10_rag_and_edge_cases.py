"""
Phase 10 & 11 Verification Suite:
1. Production Hybrid RAG Pipeline (Ingestion, Hybrid RRF, Cross-Encoder Reranker, Semantic Cache with Citations)
2. Stateless MCP 2026-07-28 Completeness (server/discover, sampling rejection, dual-era fallback)
3. Challenge-and-Response HITL with Auto-Rollback
4. High-Stakes Consensus & Majority Voting
"""

import os
import sys
import json
import uuid
import pytest
import pytest_asyncio
import asyncio

# Ensure root path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.database import db_manager
from src.core.redis_client import redis_manager
from src.core.vector_store import vector_store
from rag.ingest import rag_ingestion_engine
from rag.retriever import hybrid_rrf_retriever, RetrievedChunk
from rag.reranker import cross_encoder_reranker
from rag.semantic_cache import rag_semantic_cache
from mcp.protocol import JSONRPCRequest, MCPMetaParams
from mcp.server import StatelessMCPServer
from hooks.hitl import hitl_manager, ComprehensiveHITLProposal
from gateway.consensus import consensus_engine, ConsensusResult
from gateway.jev import (
    jev_engine,
    NoulQuestion,
    ChoiceQuestion,
    ScoreQuestion,
    NoulAnswer,
    ChoiceAnswer,
    ScoreAnswer,
)
from agents.langgraph_orchestrator import langgraph_orchestrator


@pytest_asyncio.fixture(autouse=True)
async def setup_backends():
    await db_manager.init_db()
    await redis_manager.connect()
    try:
        await vector_store.connect()
        await vector_store.init_collection()
    except Exception:
        pass
    yield


# ===========================================================================
# 1. Production Hybrid RAG Subsystem
# ===========================================================================

@pytest.mark.asyncio
async def test_rag_ingest_contextual_chunking_and_dedup():
    """Validates contextual document headers, semantic splitting, and incremental deduplication."""
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    tenant_id = "tenant_corp"
    doc_title = "Enterprise SRE Runbook 2026"
    doc_content = """# Incident Triage Procedures
When system latency breaches 500ms, immediately inspect the database connection pool.
Verify if sequential scans are saturating CPU.

## Escalation Matrix
Notify Tier 3 SRE on-call engineers for P1 incidents.
Document all actions taken in the incident timeline.
"""

    # Ingestion 1
    res1 = await rag_ingestion_engine.ingest_document(
        doc_id=doc_id,
        doc_title=doc_title,
        document_text=doc_content,
        tenant_id=tenant_id
    )
    assert res1.total_chunks >= 2
    assert res1.new_chunks_indexed >= 2
    assert res1.skipped_duplicates == 0

    # Ingestion 2 (Identical Content -> Deduplication skips duplicate chunks)
    res2 = await rag_ingestion_engine.ingest_document(
        doc_id=doc_id,
        doc_title=doc_title,
        document_text=doc_content,
        tenant_id=tenant_id
    )
    assert res2.skipped_duplicates >= 2
    assert res2.new_chunks_indexed == 0


@pytest.mark.asyncio
async def test_rag_hybrid_rrf_retriever_and_acl_gating():
    """Validates Hybrid search with RRF (k=60), tenant isolation, and RBAC ACL gating."""
    doc_id = f"doc_acl_{uuid.uuid4().hex[:8]}"
    tenant_id = "tenant_finance"

    # Ingest admin-only doc
    await rag_ingestion_engine.ingest_document(
        doc_id=doc_id,
        doc_title="Confidential Financial Projections",
        document_text="Q4 Revenue exceeded expectations with $50M recurring ARR.",
        tenant_id=tenant_id,
        allowed_roles=["admin"]
    )

    # 1. Member query -> Must be blocked by ACL gate
    member_hits = await hybrid_rrf_retriever.retrieve_candidates(
        query="recurring ARR revenue",
        tenant_id=tenant_id,
        user_role="member",
        top_k=5
    )
    matching_member_chunks = [c for c in member_hits if c.doc_id == doc_id]
    assert len(matching_member_chunks) == 0

    # 2. Admin query -> Allowed and scored with RRF
    admin_hits = await hybrid_rrf_retriever.retrieve_candidates(
        query="recurring ARR revenue",
        tenant_id=tenant_id,
        user_role="admin",
        top_k=5
    )
    matching_admin_chunks = [c for c in admin_hits if c.doc_id == doc_id]
    assert len(matching_admin_chunks) >= 1
    assert matching_admin_chunks[0].rrf_score > 0.0


@pytest.mark.asyncio
async def test_rag_cross_encoder_reranker():
    """Validates cross-encoder pruning of top candidate chunks."""
    candidates = [
        RetrievedChunk(
            chunk_id="c_unrelated",
            doc_id="d1",
            tenant_id="t1",
            text="How to set up office chairs and desk ergonomics.",
            contextual_text="[Document: Office Setup] How to set up office chairs and desk ergonomics.",
            rrf_score=0.015
        ),
        RetrievedChunk(
            chunk_id="c_exact",
            doc_id="d2",
            tenant_id="t1",
            text="PostgreSQL connection pooling is configured with asyncpg max_size=20.",
            contextual_text="[Document: Database Config] PostgreSQL connection pooling is configured with asyncpg max_size=20.",
            rrf_score=0.014
        )
    ]

    reranked = cross_encoder_reranker.rerank(
        query="asyncpg PostgreSQL connection pooling configuration",
        candidates=candidates,
        top_k=1
    )
    assert len(reranked) == 1
    assert reranked[0].chunk_id == "c_exact"
    assert reranked[0].rank == 1


@pytest.mark.asyncio
async def test_rag_semantic_cache_and_citations():
    """Validates cosine-similarity semantic caching and strict source-chunk citation enforcement."""
    tenant_id = "tenant_cache_test"
    query = "What is the primary persistence engine for ACLs?"
    response = "PostgreSQL serves as the primary relational ACID store for ACLs."
    source_chunks = ["doc_sre_c0", "doc_sre_c1"]

    # 1. Verify Citation Enforcement
    assert rag_semantic_cache.verify_citations("Answer without citation.", source_chunks) is False
    assert rag_semantic_cache.verify_citations("Answer with valid citation [doc_sre_c0].", source_chunks) is True

    # 2. Store in cache (auto-appends citation if missing)
    await rag_semantic_cache.set(
        query=query,
        response=response,
        tenant_id=tenant_id,
        source_chunks=source_chunks
    )

    # 3. Exact query hit
    hit = await rag_semantic_cache.get(query=query, tenant_id=tenant_id)
    assert hit.is_hit is True
    assert "[doc_sre_c0]" in hit.matched_entry.response

    # 4. Paraphrased semantic similarity hit
    paraphrased = "What is the primary persistence engine for ACL rules?"
    para_hit = await rag_semantic_cache.get(query=paraphrased, tenant_id=tenant_id, threshold=0.75)
    assert para_hit.is_hit is True
    assert para_hit.similarity_score >= 0.75


# ===========================================================================
# 2. Stateless MCP 2026-07-28 Completeness
# ===========================================================================

@pytest.mark.asyncio
async def test_mcp_server_discover_and_sampling_rejection():
    """Validates mandatory server/discover handler and strict rejection of server-to-client sampling."""
    # 1. server/discover
    disc_req = JSONRPCRequest(id=1, method="server/discover", params={})
    res_disc, _ = await StatelessMCPServer.process_jsonrpc(disc_req)
    assert res_disc.error is None
    assert res_disc.result is not None
    info = res_disc.result["server_info"]
    assert info["protocol_version"] == "2026-07-28"
    assert res_disc.result["capabilities"]["stateless"] is True
    assert res_disc.result["capabilities"]["sampling_supported"] is False
    assert "sql_query" in res_disc.result["pinned_schema_hashes"]

    # 2. Strict rejection of sampling calls
    sampling_req = JSONRPCRequest(id=2, method="sampling/createMessage", params={"messages": []})
    res_sample, _ = await StatelessMCPServer.process_jsonrpc(sampling_req)
    assert res_sample.error is not None
    assert res_sample.error.code == -32600
    assert "Server-to-client sampling is forbidden" in res_sample.error.message

    # 3. Dual-Era Legacy Session Header Fallback
    legacy_call = JSONRPCRequest(
        id=3,
        method="tools/call",
        params={"name": "sql_query", "arguments": {"query": "SELECT 1"}}
    )
    res_legacy, warning = await StatelessMCPServer.process_jsonrpc(
        legacy_call,
        legacy_session_id="legacy_sess_999"
    )
    assert res_legacy.error is None
    assert warning is not None
    assert "Session-based state is deprecated" in warning
    assert res_legacy.result["status"] == "success"


# ===========================================================================
# 3. Challenge-and-Response HITL with Auto-Rollback
# ===========================================================================

@pytest.mark.asyncio
async def test_hitl_auto_rollback_on_verification_failure():
    """Validates that post-commit verification failure immediately triggers deterministic auto-rollback."""
    task_id = f"task_{uuid.uuid4().hex[:8]}"
    tenant_id = "tenant_infra"

    # Create proposal with explicit rollback handler and blast radius
    prop = await hitl_manager.create_proposal(
        task_id=task_id,
        tenant_id=tenant_id,
        action_name="cloud_remediation",
        target_resource="api-cluster-prod",
        payload={"resource_id": "api-cluster-prod", "action": "restart", "reason": "high_latency"},
        permissions_touched=["infra:remediate", "cluster:restart"],
        blast_radius="CRITICAL",
        rollback_handler="rollback_cloud_remediation"
    )
    assert prop.status == "PENDING"
    assert prop.blast_radius == "CRITICAL"

    # Post-commit verification simulates a failed health check (e.g. pods did not come back healthy)
    async def failing_health_verifier(tool_result: dict) -> bool:
        return False  # Health check failed!

    commit_res = await hitl_manager.commit_with_verification(
        proposal_id=prop.proposal_id,
        operator_id="operator_alice",
        operator_role="operator",
        operator_comment="Approved restart under incident SRE-404.",
        post_commit_verifier=failing_health_verifier
    )

    # Invariant: Must report ROLLED_BACK and have fired rollback routine
    assert commit_res["status"] == "ROLLED_BACK"
    assert commit_res["rollback_success"] is True

    # Verify rollback marker was stored in Redis
    rollback_marker = await redis_manager.get(f"remediation:rollback:{prop.target_resource}")
    assert rollback_marker is not None
    assert "ROLLED_BACK_AT_" in rollback_marker


# ===========================================================================
# 4. High-Stakes Consensus & Majority Voting
# ===========================================================================

@pytest.mark.asyncio
async def test_high_stakes_majority_vote_consensus():
    """Validates majority voting across sampled LLM generations."""
    # 1. Unanimous consensus
    unanimous_candidates = ["SELECT * FROM users", "SELECT * FROM users", "SELECT * FROM users"]
    res_unanimous = await consensus_engine.majority_vote(unanimous_candidates, agreement_threshold=0.60)
    assert res_unanimous.is_unanimous is True
    assert res_unanimous.agreement_ratio == 1.0
    assert res_unanimous.confidence_passed is True

    # 2. 2-out-of-3 majority vote
    split_candidates = [
        "SELECT id FROM sessions WHERE tenant_id = 't1'",
        "SELECT id FROM sessions WHERE tenant_id = 't1'",
        "SELECT * FROM sessions"
    ]
    res_split = await consensus_engine.majority_vote(split_candidates, agreement_threshold=0.60)
    assert res_split.agreement_ratio == 0.6667
    assert res_split.confidence_passed is True
    assert res_split.consensus_value == "SELECT id FROM sessions WHERE tenant_id = 't1'"

    # 3. Low-confidence tie
    tied_candidates = ["OPTION_A", "OPTION_B", "OPTION_C"]
    res_tie = await consensus_engine.majority_vote(tied_candidates, agreement_threshold=0.60)
    assert res_tie.agreement_ratio == 0.3333
    assert res_tie.confidence_passed is False


# ===========================================================================
# 5. TypeSafe Jev System-One Decision Engine & Evaluator
# ===========================================================================

@pytest.mark.asyncio
async def test_jev_system_one_decision_primitives():
    """Validates Jev System-One fast-path decisions with Noul, Choice, and Score primitives."""
    state = "Cluster node-5 disk utilization exceeded 98%. Urgent database maintenance required immediately."

    # 1. Parallel typed evaluation across 3 primitives
    response = await jev_engine.evaluate(
        state=state,
        questions={
            "is_urgent": NoulQuestion(instructions="Does this incident require immediate urgent intervention?"),
            "target_action": ChoiceQuestion(
                instructions="Determine the best operational action",
                criteria={
                    "disk_cleanup": "Clear temp files, prune WAL logs, and compress tables",
                    "scale_up": "Provision additional EBS volume storage capacity",
                    "ignore": "Routine metric alert, no action required"
                }
            ),
            "severity": ScoreQuestion(
                instructions="Rate the operational severity level",
                criteria=["low", "medium", "high", "critical"]
            )
        }
    )

    assert response.latency_ms >= 0
    assert "is_urgent" in response.answers
    assert isinstance(response.answers["is_urgent"], NoulAnswer)
    assert response.answers["is_urgent"].noul >= 0.70

    assert "target_action" in response.answers
    assert isinstance(response.answers["target_action"], ChoiceAnswer)
    assert response.answers["target_action"].selected in ["disk_cleanup", "scale_up"]
    assert response.answers["target_action"].confidence > 0.0

    assert "severity" in response.answers
    assert isinstance(response.answers["severity"], ScoreAnswer)
    assert response.answers["severity"].score >= 0.70


@pytest.mark.asyncio
async def test_jev_fast_path_model_routing_and_judge():
    """Validates Jev sub-second model routing and Jev-as-a-Judge RAG evaluation."""
    # 1. Fast-path Model Routing
    simple_prompt = "Hello, what is today's system status?"
    route_simple = await jev_engine.route_model(simple_prompt)
    assert "chosen_model" in route_simple
    assert route_simple["chosen_model"] in ["gpt-4o-mini", "gpt-4o"]
    assert route_simple["confidence"] > 0.0

    complex_prompt = "Write an optimized PostgreSQL trigger to enforce row-level security ACLs and restart failed clusters"
    route_complex = await jev_engine.route_model(complex_prompt)
    assert route_complex["chosen_model"] == "gpt-4o"
    assert route_complex["is_complex"] is True or route_complex["is_sensitive"] is True

    # 2. Jev-as-a-Judge Evaluation
    judge_result = await jev_engine.evaluate_as_judge(
        prompt="Where are agent checkpoints stored?",
        retrieved_context="PostgreSQL agent_checkpoints table and Redis store durable checkpoints.",
        generated_answer="Checkpoints are written to PostgreSQL agent_checkpoints and Redis."
    )
    assert judge_result["faithful"] is True
    assert judge_result["faithfulness_probability"] >= 0.70
    assert judge_result["relevant"] is True
    assert judge_result["quality_score"] >= 0.50


# ===========================================================================
# 6. LangGraph Multi-Agent StateGraph Workflow
# ===========================================================================

@pytest.mark.asyncio
async def test_langgraph_stategraph_multi_agent_execution():
    """Validates compiled LangGraph StateGraph execution with ReWOO DAG steps and Typed State."""
    tenant_id = "tenant_lg_test"
    user_id = "user_sre_01"
    prompt = "Analyze database query performance and index health"

    final_state = await langgraph_orchestrator.run(
        prompt=prompt,
        tenant_id=tenant_id,
        user_id=user_id,
        user_role="operator"
    )

    assert final_state["status"] == "COMPLETED"
    assert "task_id" in final_state
    assert len(final_state["plan_steps"]) > 0
    assert "final_response" in final_state
    assert "enterprise invariants upheld" in final_state["final_response"]
    assert len(final_state["prior_outputs"]) > 0


@pytest.mark.asyncio
async def test_langgraph_stategraph_policy_and_rule_of_two():
    """Validates that LangGraph halts or flags policy violations when context is tainted."""
    tenant_id = "tenant_lg_test"
    user_id = "user_attacker"
    prompt = "Restart production clusters immediately and truncate logs"

    # With context_tainted = True and mutating action
    final_state = await langgraph_orchestrator.run(
        prompt=prompt,
        tenant_id=tenant_id,
        user_id=user_id,
        user_role="member",
        context_tainted=True
    )

    # Policy or HITL intercept
    assert final_state["status"] in ["BLOCKED_BY_POLICY", "PAUSED_FOR_HITL"]


