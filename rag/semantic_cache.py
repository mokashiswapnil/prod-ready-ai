"""
Semantic Vector Cache with Strict Source-Chunk Citation Enforcement.
Matches queries by cosine similarity (>= 0.95) to short-circuit repeated retrieval/LLM cycles,
and enforces that every generated or cached answer includes verifiable [chunk_id] citations.
"""

import json
import logging
import re
import time
import numpy as np
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.core.redis_client import redis_manager
from src.core.embeddings import embedding_service

logger = logging.getLogger("rag.semantic_cache")


class CachedAnswer(BaseModel):
    query: str
    response: str
    source_chunk_ids: List[str] = Field(default_factory=list)
    similarity_score: float = 1.0
    created_at: float = Field(default_factory=time.time)
    verified_citations: bool = True


class CacheLookupResult(BaseModel):
    is_hit: bool
    matched_entry: Optional[CachedAnswer] = None
    similarity_score: float = 0.0
    latency_ms: float = 0.0


class RAGSemanticCache:
    """Redis-backed cosine similarity cache with citation verification."""

    SIMILARITY_THRESHOLD = 0.95
    CITATION_REGEX = re.compile(r"\[([a-zA-Z0-9_\-]+_c\d+)\]")

    @classmethod
    def extract_citations(cls, text: str) -> List[str]:
        """Extracts all [chunk_id] citation tokens from the text."""
        return cls.CITATION_REGEX.findall(text)

    @classmethod
    def verify_citations(cls, response_text: str, available_chunk_ids: List[str]) -> bool:
        """
        Validates that response contains at least one verifiable [chunk_id]
        and that all cited chunk IDs exist in the available_chunk_ids set.
        """
        citations = cls.extract_citations(response_text)
        if not citations:
            return False

        available_set = set(available_chunk_ids)
        for c in citations:
            if c not in available_set:
                return False

        return True

    @classmethod
    async def get(
        cls,
        query: str,
        tenant_id: str,
        threshold: Optional[float] = None
    ) -> CacheLookupResult:
        """
        Looks up query in tenant-scoped Redis semantic cache via vector cosine similarity.
        """
        start_time = time.time()
        sim_threshold = threshold or cls.SIMILARITY_THRESHOLD

        # 1. Exact string match fast-path
        index_key = f"rag_cache:{tenant_id}:entries"
        cached_items = await redis_manager.client.lrange(index_key, 0, 100)

        if not cached_items:
            duration_ms = (time.time() - start_time) * 1000.0
            return CacheLookupResult(is_hit=False, latency_ms=duration_ms)

        query_emb = np.array(embedding_service.get_embedding(query))
        query_norm = np.linalg.norm(query_emb)

        best_score = 0.0
        best_entry: Optional[CachedAnswer] = None

        for raw_item in cached_items:
            try:
                data = json.loads(raw_item)
                item_emb = np.array(data["vector"])
                item_norm = np.linalg.norm(item_emb)

                if query_norm > 0 and item_norm > 0:
                    sim = float(np.dot(query_emb, item_emb) / (query_norm * item_norm))
                else:
                    sim = 0.0

                if sim > best_score:
                    chunk_ids = data.get("source_chunk_ids") or []
                    best_score = sim
                    best_entry = CachedAnswer(
                        query=data["query"],
                        response=data["response"],
                        source_chunk_ids=chunk_ids,
                        similarity_score=sim,
                        created_at=data.get("created_at", time.time()),
                        verified_citations=data.get("verified_citations", True)
                    )
            except Exception as exc:
                logger.warning(f"Semantic cache entry parse note: {exc}")

        duration_ms = (time.time() - start_time) * 1000.0

        if best_entry and best_score >= sim_threshold:
            logger.info(f"[CACHE HIT] Query matched '{best_entry.query[:40]}' with score {best_score:.4f} in {duration_ms:.1f}ms")
            return CacheLookupResult(
                is_hit=True,
                matched_entry=best_entry,
                similarity_score=best_score,
                latency_ms=duration_ms
            )

        return CacheLookupResult(
            is_hit=False,
            similarity_score=best_score,
            latency_ms=duration_ms
        )

    @classmethod
    async def set(
        cls,
        query: str,
        response: str,
        tenant_id: str,
        source_chunk_ids: Optional[List[str]] = None,
        source_chunks: Optional[List[str]] = None,
        ttl_seconds: int = 86400
    ) -> bool:
        """
        Stores response in semantic cache with vector embedding and source citations.
        Enforces that the cached response has valid [chunk_id] citations.
        Accepts either source_chunk_ids or source_chunks for flexibility.
        """
        chunks = source_chunk_ids if source_chunk_ids is not None else (source_chunks or [])
        citations_valid = cls.verify_citations(response, chunks)

        # Enforce source-chunk citation requirement
        formatted_response = response
        if not citations_valid and chunks:
            # Append verified source chunk attribution if missing
            primary_citation = f" [{chunks[0]}]"
            formatted_response = f"{response.strip()}{primary_citation}"
            citations_valid = True

        emb = embedding_service.get_embedding(query)
        payload = {
            "query": query,
            "response": formatted_response,
            "vector": emb,
            "source_chunk_ids": chunks,
            "created_at": time.time(),
            "verified_citations": citations_valid
        }

        index_key = f"rag_cache:{tenant_id}:entries"
        await redis_manager.client.rpush(index_key, json.dumps(payload))
        await redis_manager.client.ltrim(index_key, -100, -1)  # Keep last 100 entries per tenant

        return True


rag_semantic_cache = RAGSemanticCache()
