"""
Advanced Retrieval Topology Pipeline Orchestrator.

JS/TS Analogy:
    The pipeline is a functional composable asynchronous workflow:
    ```typescript
    const hydeDoc = hydeEngine.generate(query);
    const rawCandidates = await hybridSearch.execute(hydeDoc, tenantId);
    const graphFacts = await graphRag.localSearch(extractedEntities);
    const authorized = await aclGate.filter(rawCandidates, tenantId, userId);
    const ranked = crossEncoder.rerank(query, authorized);
    ```
"""

import time
from typing import List, Dict, Any, Optional
from pydantic import BaseModel

from src.retrieval.hyde_raptor import HyDEAndRaptorEngine
from src.retrieval.hybrid_search import hybrid_search_orchestrator, SearchCandidate
from src.retrieval.graph_rag import graph_rag_engine
from src.retrieval.acl_filter import acl_gate
from src.retrieval.reranker import cross_encoder_reranker, RerankedChunk
from src.core.observability import obs_service


class RetrievalResult(BaseModel):
    """Consolidated retrieval result holding reranked passages, graph facts, and telemetry."""
    query: str
    chunks: List[RerankedChunk]
    graph_facts: List[str]
    latency_ms: float
    total_candidates_scanned: int


class AdvancedRetrievalPipeline:
    """Orchestrates HyDE, Hybrid Search, GraphRAG, ACL filtering, and Cross-Encoder reranking."""

    @classmethod
    async def retrieve(
        cls,
        query: str,
        tenant_id: str,
        user_id: str,
        user_role: str = "member",
        use_hyde: bool = True,
        entities: Optional[List[str]] = None,
        trace_id: Optional[str] = None
    ) -> RetrievalResult:
        """
        Executes end-to-end multi-stage information retrieval:

        1. HyDE hypothetical document generation for query formulation.
        2. Reciprocal Rank Fusion (RRF) over dense vector + BM25 sparse search.
        3. Dual-stage Access Control List (ACL) permission security filtering.
        4. Cross-Encoder neural reranking with score normalization.
        5. GraphRAG blast-radius entity exploration and factual extraction.

        Args:
            query (str): The natural language query or instruction string.
            tenant_id (str): Unique multi-tenant isolation identifier.
            user_id (str): Unique identifier of the executing user/principal.
            user_role (str): Parameter for user role. (default: 'member')
            use_hyde (bool): Parameter for use hyde. (default: True)
            entities (Optional[List[str]]): Parameter for entities. (default: None)
            trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            RetrievalResult: Instance of `RetrievalResult`.
        """
        start_time = time.time()

        # 1. HyDE Query Formulation
        search_query = query
        if use_hyde:
            search_query = HyDEAndRaptorEngine.generate_hypothetical_document(query)

        # 2. Parallel Hybrid Search (Dense + BM25 RRF)
        raw_candidates: List[SearchCandidate] = await hybrid_search_orchestrator.search(
            query=search_query,
            tenant_id=tenant_id,
            top_k=15
        )

        # 3. GraphRAG Knowledge Graph Search
        graph_facts: List[str] = []
        if entities:
            # Local Blast-Radius search around entities
            graph_facts = graph_rag_engine.local_search(entities, max_hops=2)
        else:
            # Fallback to Global Community Search
            graph_facts = graph_rag_engine.global_search(query)

        # 4. Topic 19: Dual-Stage ACL Gate (Live PostgreSQL Permission Verification)
        authorized_candidates = await acl_gate.filter_authorized_chunks(
            candidates=raw_candidates,
            tenant_id=tenant_id,
            user_id=user_id,
            user_role=user_role,
            trace_id=trace_id
        )

        # 5. Cross-Encoder Reranker
        reranked_chunks = cross_encoder_reranker.rerank(
            query=query,
            candidates=authorized_candidates,
            top_k=5
        )

        latency = (time.time() - start_time) * 1000

        if trace_id:
            obs_service.log_score(
                trace_id=trace_id,
                name="retrieval_latency_ms",
                value=latency,
                comment=f"Retrieved {len(reranked_chunks)} chunks, {len(graph_facts)} graph facts"
            )

        return RetrievalResult(
            query=query,
            chunks=reranked_chunks,
            graph_facts=graph_facts,
            latency_ms=latency,
            total_candidates_scanned=len(raw_candidates)
        )


retrieval_pipeline = AdvancedRetrievalPipeline()
