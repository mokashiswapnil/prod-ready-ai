"""
Production Hybrid RAG & Reranking Subsystem.
Implements contextual chunking, tenant/ACL metadata tagging, content_hash deduplication,
Hybrid RRF search, cross-encoder reranking, and semantic vector caching with citation enforcement.
"""

from rag.ingest import (
    RAGIngestionEngine,
    DocumentChunk,
    IngestionResult,
    rag_ingestion_engine,
)
from rag.retriever import (
    HybridRRFRetriever,
    RetrievedChunk,
    hybrid_rrf_retriever,
)
from rag.reranker import (
    CrossEncoderReranker,
    RerankResult,
    cross_encoder_reranker,
)
from rag.semantic_cache import (
    RAGSemanticCache,
    CachedAnswer,
    rag_semantic_cache,
)

__all__ = [
    "RAGIngestionEngine",
    "DocumentChunk",
    "IngestionResult",
    "rag_ingestion_engine",
    "HybridRRFRetriever",
    "RetrievedChunk",
    "hybrid_rrf_retriever",
    "CrossEncoderReranker",
    "RerankResult",
    "cross_encoder_reranker",
    "RAGSemanticCache",
    "CachedAnswer",
    "rag_semantic_cache",
]
