"""
Topic 20: High-Performance Semantic Vector Caching (<30ms).

JS/TS Analogy:
    Semantic caching is like an intelligent LRU cache (e.g. `quick-lru` or Redis) that matches
    by cosine similarity rather than exact string equality:
    ```typescript
    // Instead of: cache.get(exactQueryString)
    // Semantic cache: const [hit] = await qdrant.search('cache', { vector: queryEmb, scoreThreshold: 0.96 });
    ```
"""

import hashlib
import time
from typing import Optional, Dict, Any, List
import numpy as np
from pydantic import BaseModel

from src.config import settings
from src.core.redis_client import redis_manager
from src.core.observability import obs_service
from src.core.embeddings import embedding_service

# [WHY WE CHOSE THIS]:
# LLM generation is expensive ($0.01 - $0.06 / call) and slow (1.5s - 5s).
# Semantic caching intercepts duplicate or paraphrased queries at the vector layer, returning verified
# responses in <30ms, slashing API bills by 40-70% and drastically reducing P99 latency.


class SemanticCacheHit(BaseModel):
    """Result envelope indicating whether a query matched the exact or vector semantic cache."""
    is_hit: bool
    matched_query: Optional[str] = None
    cached_response: Optional[str] = None
    similarity_score: float = 0.0
    latency_ms: float = 0.0


class SemanticCacheManager:
    """Manages embedding-based similarity lookup in Redis and Qdrant."""

    @staticmethod
    def compute_embedding(text: str, dim: Optional[int] = None) -> List[float]:
        """
        Computes real semantic dense embedding using EmbeddingService.

        Args:
            text (str): Raw textual content to process, parse, or evaluate.
            dim (Optional[int]): Parameter for dim. (default: None)

        Returns:
            List[float]: List of matched items, processed chunks, or evaluation results.
        """
        return embedding_service.get_embedding(text)

    # Backward compatibility alias
    _compute_mock_embedding = compute_embedding

    async def get(
        self,
        query: str,
        tenant_id: str,
        trace_id: Optional[str] = None,
        is_user_specific: bool = False
    ) -> SemanticCacheHit:
        """
        Searches the cache for semantically equivalent queries within the same tenant.

        Threshold >= 0.96 ensures only virtually identical semantic intents trigger a cache hit.
        Architectural Rule (Step 3):
        Enforce caching ONLY for static/tenant policy queries. Strictly bypass caching for dynamic,
        user-specific, or permission-sensitive requests (e.g. personal records, live ACL queries,
        or real-time account balances) to eliminate stale metadata leaks.

        Args:
            query (str): The natural language query or instruction string.
            tenant_id (str): Unique multi-tenant isolation identifier.
            trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)
            is_user_specific (bool): Parameter for is user specific. (default: False)

        Returns:
            SemanticCacheHit: Instance of `SemanticCacheHit`.
        """
        start_time = time.time()

        # Architectural Invariant Check: Bypass cache for user-specific or dynamic queries
        q_lower = query.lower()
        dynamic_indicators = ["my ", "me ", "current user", "balance", "profile", "password", "token", "salary", "who am i"]
        if is_user_specific or any(ind in q_lower for ind in dynamic_indicators):
            latency = (time.time() - start_time) * 1000
            if trace_id:
                obs_service.log_score(
                    trace_id=trace_id,
                    name="semantic_cache_bypassed",
                    value=1.0,
                    comment="Bypassed: Dynamic or user-specific permission-sensitive query."
                )
            return SemanticCacheHit(is_hit=False, latency_ms=latency)

        # 1. Check exact hash in Redis first (O(1) < 2ms fast path)
        query_hash = hashlib.sha256(f"{tenant_id}:{query.strip().lower()}".encode("utf-8")).hexdigest()
        exact_hit = await self._check_redis_exact(query_hash)
        if exact_hit:
            latency = (time.time() - start_time) * 1000
            if trace_id:
                obs_service.log_score(trace_id=trace_id, name="semantic_cache_hit", value=1.0, comment="Exact Redis Hit")
            return SemanticCacheHit(
                is_hit=True,
                matched_query=exact_hit.get("query"),
                cached_response=exact_hit.get("response"),
                similarity_score=1.0,
                latency_ms=latency
            )

        # 2. Vector search in semantic cache index
        query_vector = self.compute_embedding(query)
        # JS/TS Analogy: `const results = await qdrant.search(...)`
        try:
            from src.core.vector_store import vector_store
            results = await vector_store.dense_search(
                query_vector=query_vector,
                tenant_id=tenant_id,
                limit=1,
                score_threshold=settings.SEMANTIC_CACHE_THRESHOLD,
                collection_name=f"{settings.QDRANT_COLLECTION_NAME}_cache"
            )
            if results and len(results) > 0:
                best = results[0]
                latency = (time.time() - start_time) * 1000
                if trace_id:
                    obs_service.log_score(
                        trace_id=trace_id,
                        name="semantic_cache_hit",
                        value=1.0,
                        comment=f"Vector Hit score={best['score']:.4f}"
                    )
                return SemanticCacheHit(
                    is_hit=True,
                    matched_query=best["payload"].get("query"),
                    cached_response=best["payload"].get("response"),
                    similarity_score=best["score"],
                    latency_ms=latency
                )
        except Exception:
            # Vector cache miss or collection not initialized yet
            pass

        latency = (time.time() - start_time) * 1000
        if trace_id:
            obs_service.log_score(trace_id=trace_id, name="semantic_cache_hit", value=0.0)
        return SemanticCacheHit(is_hit=False, latency_ms=latency)

    async def _check_redis_exact(self, query_hash: str) -> Optional[Dict[str, Any]]:
        """
        Performs sub-millisecond Tier-1 exact key lookup in Redis using the query SHA-256 hash.

        Bypasses vector embedding computation entirely on cache hits.

        Args:
            query_hash (str): Parameter for query hash.

        Returns:
            Optional[Dict[str, Any]]: Structured dictionary containing execution metadata or results.
        """
        try:
            key = f"cache:exact:{query_hash}"
            val = await redis_manager.client.get(key)
            if val:
                import json
                return json.loads(val)
        except Exception:
            return None
        return None

    async def set(
        self,
        query: str,
        response: str,
        tenant_id: str,
        ttl_seconds: int = 86400
    ):
        """
        Stores new query response pair into both Redis exact key and Qdrant cache index.

        Args:
            query (str): The natural language query or instruction string.
            response (str): LLM generated response or API output payload.
            tenant_id (str): Unique multi-tenant isolation identifier.
            ttl_seconds (int): Time-to-live expiration duration in seconds. (default: 86400)
        """
        import json
        query_hash = hashlib.sha256(f"{tenant_id}:{query.strip().lower()}".encode("utf-8")).hexdigest()
        payload = {"query": query, "response": response, "tenant_id": tenant_id}

        # Save exact
        try:
            await redis_manager.client.set(f"cache:exact:{query_hash}", json.dumps(payload), ex=ttl_seconds)
        except Exception:
            pass

        # Save to Qdrant cache collection
        try:
            from src.core.vector_store import vector_store
            query_vector = self.compute_embedding(query)
            point_id = query_hash[:32]
            await vector_store.upsert_chunks(
                points=[{
                    "id": point_id,
                    "vector": query_vector,
                    "payload": payload
                }],
                collection_name=f"{settings.QDRANT_COLLECTION_NAME}_cache"
            )
        except Exception:
            pass


semantic_cache = SemanticCacheManager()
