"""
Production Hybrid RAG API Router.
Exposes tenant-isolated document ingestion, Hybrid RRF retrieval (k=60),
Cross-Encoder reranking, and Semantic Cache lookup endpoints.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from src.security.auth import get_current_principal, AuthenticatedPrincipal
from security.quarantined_reader import quarantined_reader
from rag import (
    rag_ingestion_engine,
    hybrid_rrf_retriever,
    cross_encoder_reranker,
    rag_semantic_cache,
)

router = APIRouter(prefix="/v1/rag", tags=["Hybrid RAG"])


class RAGIngestRequest(BaseModel):
    doc_id: str = Field(description="Unique document identifier")
    doc_title: str = Field(description="Human-readable document title for contextual headers")
    document_text: str = Field(description="Raw document markdown or text content")
    allowed_roles: Optional[List[str]] = Field(
        default=None,
        description="RBAC roles permitted to retrieve this document"
    )
    untrusted_external: bool = Field(
        default=False,
        description="When true, sanitizes document via Dual-LLM Quarantined Reader before indexing"
    )
    extra_metadata: Optional[Dict[str, Any]] = Field(default=None)


class RAGSearchRequest(BaseModel):
    query: str = Field(description="Natural language search query")
    top_k: int = Field(default=5, ge=1, le=20)
    use_semantic_cache: bool = Field(default=True)


@router.post("/ingest")
async def ingest_rag_document(
    request: RAGIngestRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """Ingests a document with contextual headers, RBAC ACLs, and SHA-256 deduplication."""
    content = request.document_text
    if request.untrusted_external:
        extracted = await quarantined_reader.extract_safe_content(
            request.document_text,
            source_label=f"rag_ingest:{request.doc_id}"
        )
        content = extracted.clean_summary

    roles = request.allowed_roles
    if roles and principal.role != "admin":
        # Non-admins cannot grant broader access than their own role + admin
        roles = list(dict.fromkeys([principal.role, "admin"]))

    result = await rag_ingestion_engine.ingest_document(
        doc_id=request.doc_id,
        doc_title=request.doc_title,
        document_text=content,
        tenant_id=principal.tenant_id,
        allowed_roles=roles,
        user_id=principal.user_id,
        extra_metadata=request.extra_metadata,
    )
    return result.model_dump()


@router.post("/search")
async def search_rag_documents(
    request: RAGSearchRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
):
    """Executes tenant-isolated Hybrid RRF search + Cross-Encoder reranking."""
    if request.use_semantic_cache:
        cache_hit = await rag_semantic_cache.get(
            query=request.query,
            tenant_id=principal.tenant_id,
        )
        if cache_hit.is_hit and cache_hit.matched_entry:
            return {
                "cache_hit": True,
                "similarity_score": cache_hit.similarity_score,
                "latency_ms": cache_hit.latency_ms,
                "cached_response": cache_hit.matched_entry.response,
                "source_chunk_ids": cache_hit.matched_entry.source_chunk_ids,
                "results": [],
            }

    candidates = await hybrid_rrf_retriever.retrieve_candidates(
        query=request.query,
        tenant_id=principal.tenant_id,
        user_role=principal.role,
        user_id=principal.user_id,
        top_k=20,
    )
    reranked = cross_encoder_reranker.rerank(
        query=request.query,
        candidates=candidates,
        top_k=request.top_k,
    )
    return {
        "cache_hit": False,
        "candidate_count": len(candidates),
        "results": [r.model_dump() for r in reranked],
    }
