"""
Hybrid RAG Retriever with Reciprocal Rank Fusion (RRF, k=60).
Combines dense semantic vector search + sparse BM25 lexical search with
mandatory tenant isolation and RBAC ACL pre-filtering.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from src.core.vector_store import vector_store
from src.core.embeddings import embedding_service
from src.retrieval.hybrid_search import bm25_index

logger = logging.getLogger("rag.retriever")


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    contextual_text: str
    dense_rank: int = 9999
    sparse_rank: int = 9999
    rrf_score: float = 0.0
    allowed_roles: List[str] = Field(default_factory=lambda: ["member", "operator", "admin"])
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HybridRRFRetriever:
    """Orchestrates parallel dense and sparse retrieval with RRF rank fusion and ACL gating."""

    RRF_K = 60  # Canonical constant for Reciprocal Rank Fusion

    @classmethod
    async def retrieve_candidates(
        cls,
        query: str,
        tenant_id: str,
        user_role: str = "member",
        user_id: Optional[str] = None,
        top_k: int = 20
    ) -> List[RetrievedChunk]:
        """
        Executes parallel dense + sparse retrieval, applies tenant & ACL filters,
        and merges rankings using RRF score.
        """
        # Step 1: Parallel Dense and Sparse Lookups
        dense_task = cls._search_dense(query, tenant_id, top_k=top_k * 2)
        sparse_task = cls._search_sparse(query, tenant_id, top_k=top_k * 2)

        dense_hits, sparse_hits = await asyncio.gather(dense_task, sparse_task, return_exceptions=True)

        if isinstance(dense_hits, Exception):
            logger.warning(f"Dense search encountered error: {dense_hits}")
            dense_hits = []
        if isinstance(sparse_hits, Exception):
            logger.warning(f"Sparse search encountered error: {sparse_hits}")
            sparse_hits = []

        # Step 2: Merge and compute RRF scores
        candidates_map: Dict[str, RetrievedChunk] = {}

        # Process Dense Ranks
        for rank, hit in enumerate(dense_hits, start=1):
            chunk_id = hit.get("chunk_id")
            if not chunk_id:
                continue

            # ACL & Tenant verification gate
            if not cls._passes_acl(hit, tenant_id, user_role, user_id):
                continue

            chunk = RetrievedChunk(
                chunk_id=chunk_id,
                doc_id=hit.get("doc_id", "doc_unknown"),
                tenant_id=hit.get("tenant_id", tenant_id),
                text=hit.get("text", ""),
                contextual_text=hit.get("contextual_text", hit.get("text", "")),
                dense_rank=rank,
                allowed_roles=hit.get("allowed_roles", ["member", "operator", "admin"]),
                metadata=hit.get("metadata", {})
            )
            candidates_map[chunk_id] = chunk

        # Process Sparse Ranks
        for rank, hit in enumerate(sparse_hits, start=1):
            chunk_id = hit.get("chunk_id")
            if not chunk_id:
                continue

            if not cls._passes_acl(hit, tenant_id, user_role, user_id):
                continue

            if chunk_id in candidates_map:
                candidates_map[chunk_id].sparse_rank = rank
            else:
                chunk = RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=hit.get("doc_id", "doc_unknown"),
                    tenant_id=hit.get("tenant_id", tenant_id),
                    text=hit.get("text", ""),
                    contextual_text=hit.get("contextual_text", hit.get("text", "")),
                    sparse_rank=rank,
                    allowed_roles=hit.get("allowed_roles", ["member", "operator", "admin"]),
                    metadata=hit.get("metadata", {})
                )
                candidates_map[chunk_id] = chunk

        # Step 3: Compute canonical RRF score for all candidate chunks
        fused_candidates: List[RetrievedChunk] = []
        for chunk in candidates_map.values():
            dense_comp = 1.0 / (cls.RRF_K + chunk.dense_rank) if chunk.dense_rank < 9999 else 0.0
            sparse_comp = 1.0 / (cls.RRF_K + chunk.sparse_rank) if chunk.sparse_rank < 9999 else 0.0
            chunk.rrf_score = dense_comp + sparse_comp
            fused_candidates.append(chunk)

        # Step 4: Sort descending by RRF score
        fused_candidates.sort(key=lambda x: x.rrf_score, reverse=True)
        return fused_candidates[:top_k]

    @classmethod
    def _passes_acl(cls, hit: Dict[str, Any], tenant_id: str, user_role: str, user_id: Optional[str]) -> bool:
        """Mandatory tenant isolation and RBAC ACL verification gate."""
        # Tenant isolation boundary
        if hit.get("tenant_id") != tenant_id:
            return False

        # Admin bypass
        if user_role == "admin":
            return True

        # RBAC role requirement
        allowed_roles = hit.get("allowed_roles", ["member", "operator", "admin"])
        if user_role not in allowed_roles:
            return False

        # Optional user ownership restriction
        owner_id = hit.get("user_id")
        if owner_id and user_id and owner_id != user_id and user_role not in ["operator", "admin"]:
            return False

        return True

    @classmethod
    async def _search_dense(cls, query: str, tenant_id: str, top_k: int = 40) -> List[Dict[str, Any]]:
        """Dense vector cosine similarity search."""
        query_vector = embedding_service.get_embedding(query)
        hits = await vector_store.dense_search(
            query_vector=query_vector,
            tenant_id=tenant_id,
            limit=top_k
        )
        results = []
        for h in hits:
            payload = h.get("payload", {})
            results.append({
                "chunk_id": payload.get("chunk_id", h.get("id")),
                "doc_id": payload.get("doc_id", "doc_unknown"),
                "tenant_id": payload.get("tenant_id", tenant_id),
                "text": payload.get("text", ""),
                "contextual_text": payload.get("contextual_text", ""),
                "allowed_roles": payload.get("allowed_roles", ["member", "operator", "admin"]),
                "user_id": payload.get("user_id"),
                "metadata": payload
            })
        return results

    @classmethod
    async def _search_sparse(cls, query: str, tenant_id: str, top_k: int = 40) -> List[Dict[str, Any]]:
        """BM25 sparse inverted index search."""
        hits = bm25_index.search(query=query, top_k=top_k)
        results = []
        for h in hits:
            payload = h.get("payload", {})
            if payload.get("tenant_id") == tenant_id:
                results.append({
                    "chunk_id": h.get("chunk_id"),
                    "doc_id": payload.get("doc_id", "doc_unknown"),
                    "tenant_id": payload.get("tenant_id", tenant_id),
                    "text": payload.get("text", ""),
                    "contextual_text": payload.get("contextual_text", ""),
                    "allowed_roles": payload.get("allowed_roles", ["member", "operator", "admin"]),
                    "user_id": payload.get("user_id"),
                    "metadata": payload
                })
        return results


hybrid_rrf_retriever = HybridRRFRetriever()
