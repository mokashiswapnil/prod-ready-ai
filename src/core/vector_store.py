"""
Vector Storage & Hybrid Search Engine (Qdrant Client).

ARCHITECTURAL COMPARISON: FILTERING STRATEGIES IN VECTOR DATABASES
1. Post-Filtering:
   - Approach: Perform top-K nearest-neighbor search on the unconstrained HNSW graph, then discard candidates that do not match metadata filters.
   - Fatal Flaw ("Filter Exhaustion"): If metadata filter matches only 1% of the dataset, a top-100 search might return 0 valid results after post-filtering.
2. Pre-Filtering:
   - Approach: Filter metadata first to isolate matching document IDs, then perform exhaustive brute-force vector search or construct temporary indexes.
   - Fatal Flaw: Destroys HNSW graph traversal performance when the subset is large, resulting in linear O(N) scan times.
3. Single-Stage In-Graph Payload Bitset Filtering (Qdrant Implementation):
   - Approach: Computes a compressed bitset/mask of matching IDs using payload inverted indexes, then consults this bitset *during* HNSW graph edge traversal.
   - Advantage: Guarantees zero filter exhaustion, preserves logarithmic O(log N) HNSW graph search speed, and enforces strict tenant isolation without separate physical collections.
"""

import os
import uuid
import asyncio
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime

try:
    from qdrant_client import AsyncQdrantClient
    from qdrant_client.http import models as qmodels
except ImportError:
    AsyncQdrantClient = None
    qmodels = None

from src.config import settings


def _format_point_id(raw_id: Any) -> str:
    """
    Ensures Qdrant receives a valid UUID or integer ID.

    Args:
        raw_id (Any): Parameter for raw id.

    Returns:
        str: Output string or serialized payload.
    """
    if isinstance(raw_id, int):
        return raw_id
    id_str = str(raw_id)
    try:
        uuid.UUID(id_str)
        return id_str
    except (ValueError, AttributeError):
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, id_str))


class QdrantVectorStore:
    """Manages collections, hybrid indexing, and single-stage in-graph filtered vector queries in Qdrant."""

    def __init__(self):
        """
        Initializes the Qdrant vector database container with default collection configuration.
        """
        self.client: Optional[AsyncQdrantClient] = None
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self._loop = None

    async def _ensure_connected(self):
        """
        Auto-connects to real Qdrant service if not already connected or event loop changed.
        """
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if self.client is None or self._loop != current_loop:
            await self.connect()

    async def connect(self):
        """
        Initializes connection to Qdrant cluster (network daemon or embedded persistent storage engine).

        Raises:
            RuntimeError: If an error or invalid state occurs during execution.
        """
        if self.client is not None:
            await self.close()

        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        if AsyncQdrantClient is None:
            raise RuntimeError("qdrant-client package is required but not installed.")

        # 1. Try remote/server Qdrant URL or host:port
        server_connected = False
        try:
            if settings.QDRANT_URL:
                test_client = AsyncQdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY,
                    check_compatibility=False,
                    timeout=1.0
                )
            else:
                test_client = AsyncQdrantClient(
                    host=settings.QDRANT_HOST,
                    port=settings.QDRANT_PORT,
                    api_key=settings.QDRANT_API_KEY,
                    check_compatibility=False,
                    timeout=1.0
                )
            await test_client.get_collections()
            self.client = test_client
            server_connected = True
        except Exception:
            server_connected = False

        # 2. If no server listening on 6333, connect to local embedded persistent Qdrant
        if not server_connected:
            os.makedirs(settings.QDRANT_STORAGE_PATH, exist_ok=True)
            self.client = AsyncQdrantClient(path=settings.QDRANT_STORAGE_PATH)
            # Verify connectivity
            await self.client.get_collections()

    async def close(self):
        """
        Closes the client connection.
        """
        if self.client and hasattr(self.client, "close"):
            try:
                await self.client.close()
            except Exception:
                pass
            self.client = None

    async def init_collection(self, collection_name: Optional[str] = None):
        """
        Creates collection with payload indexes for single-stage in-graph bitset filtering

        and HNSW/PQ optimizations.

        Args:
            collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)
        """
        await self._ensure_connected()
        if not self.client or qmodels is None:
            return

        name = collection_name or self.collection_name
        collections = await self.client.get_collections()
        existing_names = [col.name for col in collections.collections]

        # Initialize requested collection
        if name not in existing_names:
            await self.client.create_collection(
                collection_name=name,
                vectors_config=qmodels.VectorParams(
                    size=settings.VECTOR_DIMENSION,
                    distance=qmodels.Distance.COSINE
                ),
                hnsw_config=qmodels.HnswConfigDiff(
                    m=32,
                    ef_construct=200,
                    full_scan_threshold=10000
                ),
                optimizers_config=qmodels.OptimizersConfigDiff(
                    indexing_threshold=10000
                )
            )
            # Inverted payload indexes for single-stage bitset mask construction
            try:
                await self.client.create_payload_index(name, "tenant_id", qmodels.PayloadSchemaType.KEYWORD)
                await self.client.create_payload_index(name, "doc_id", qmodels.PayloadSchemaType.KEYWORD)
                await self.client.create_payload_index(name, "doc_type", qmodels.PayloadSchemaType.KEYWORD)
                await self.client.create_payload_index(name, "created_at", qmodels.PayloadSchemaType.FLOAT)
                await self.client.create_payload_index(name, "role", qmodels.PayloadSchemaType.KEYWORD)
            except Exception:
                pass

        # Also ensure semantic cache collection exists
        cache_col = f"{self.collection_name}_cache"
        if cache_col not in existing_names and name != cache_col:
            try:
                await self.client.create_collection(
                    collection_name=cache_col,
                    vectors_config=qmodels.VectorParams(
                        size=settings.VECTOR_DIMENSION,
                        distance=qmodels.Distance.COSINE
                    )
                )
                await self.client.create_payload_index(cache_col, "tenant_id", qmodels.PayloadSchemaType.KEYWORD)
            except Exception:
                pass

    async def upsert_chunks(
        self,
        points: List[Dict[str, Any]],
        collection_name: Optional[str] = None
    ):
        """
        Inserts or updates vector points in Qdrant with payload metadata.

        Args:
            points (List[Dict[str, Any]]): Parameter for points.
            collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)
        """
        await self._ensure_connected()
        if not self.client or qmodels is None or not points:
            return

        name = collection_name or self.collection_name
        # Ensure collection exists before upsert
        collections = await self.client.get_collections()
        existing_names = [col.name for col in collections.collections]
        if name not in existing_names:
            await self.init_collection(name)

        qdrant_points = []
        for p in points:
            raw_id = p["id"]
            formatted_id = _format_point_id(raw_id)
            payload = dict(p.get("payload", {}))
            payload["point_id"] = str(raw_id)
            qdrant_points.append(
                qmodels.PointStruct(
                    id=formatted_id,
                    vector=p["vector"],
                    payload=payload
                )
            )

        await self.client.upsert(
            collection_name=name,
            points=qdrant_points,
            wait=True
        )

    async def dense_search(
        self,
        query_vector: List[float],
        tenant_id: str,
        doc_type: Optional[str] = None,
        date_from: Optional[float] = None,
        date_to: Optional[float] = None,
        roles: Optional[List[str]] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
        collection_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Executes Single-Stage In-Graph Payload Bitset Filtering in Qdrant.

        Filters by tenant_id, document type, timestamp ranges, and RBAC roles simultaneously
        during HNSW traversal to prevent filter exhaustion.

        Args:
            query_vector (List[float]): Dense float embedding vector array.
            tenant_id (str): Unique multi-tenant isolation identifier.
            doc_type (Optional[str]): Parameter for doc type. (default: None)
            date_from (Optional[float]): Parameter for date from. (default: None)
            date_to (Optional[float]): Parameter for date to. (default: None)
            roles (Optional[List[str]]): Parameter for roles. (default: None)
            limit (int): Maximum number of candidate records or items to retrieve. (default: 10)
            score_threshold (Optional[float]): Minimum similarity or confidence score cut-off (0.0 to 1.0). (default: None)
            collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)

        Returns:
            List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.
        """
        await self._ensure_connected()
        if not self.client or qmodels is None:
            return []

        name = collection_name or self.collection_name

        must_conditions: List[Any] = [
            qmodels.FieldCondition(
                key="tenant_id",
                match=qmodels.MatchValue(value=tenant_id)
            )
        ]

        if doc_type:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="doc_type",
                    match=qmodels.MatchValue(value=doc_type)
                )
            )

        if date_from is not None or date_to is not None:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="created_at",
                    range=qmodels.Range(gte=date_from, lte=date_to)
                )
            )

        if roles:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="role",
                    match=qmodels.MatchAny(any=roles)
                )
            )

        composite_filter = qmodels.Filter(must=must_conditions)

        # Query points using query_points (or search fallback)
        try:
            if hasattr(self.client, "query_points"):
                search_result = await self.client.query_points(
                    collection_name=name,
                    query=query_vector,
                    query_filter=composite_filter,
                    search_params=qmodels.SearchParams(
                        hnsw_ef=64,
                        exact=False
                    ),
                    limit=limit,
                    score_threshold=score_threshold
                )
                points = search_result.points
            else:
                points = await self.client.search(
                    collection_name=name,
                    query_vector=query_vector,
                    query_filter=composite_filter,
                    search_params=qmodels.SearchParams(
                        hnsw_ef=64,
                        exact=False
                    ),
                    limit=limit,
                    score_threshold=score_threshold
                )

            return [
                {
                    "id": hit.payload.get("point_id", str(hit.id)) if hit.payload else str(hit.id),
                    "score": float(hit.score),
                    "payload": hit.payload or {}
                }
                for hit in points
            ]
        except Exception:
            return []

    async def delete_by_doc_id(self, doc_id: str, tenant_id: str, collection_name: Optional[str] = None):
        """
        Purges document vectors from Qdrant matching tenant and doc_id (CDC Tombstone).

        Args:
            doc_id (str): Unique identifier for the document or chunk entity.
            tenant_id (str): Unique multi-tenant isolation identifier.
            collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)
        """
        await self._ensure_connected()
        if not self.client or qmodels is None:
            return

        name = collection_name or self.collection_name
        try:
            del_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(key="tenant_id", match=qmodels.MatchValue(value=tenant_id)),
                    qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=doc_id))
                ]
            )
            await self.client.delete(
                collection_name=name,
                points_selector=qmodels.FilterSelector(filter=del_filter),
                wait=True
            )
        except Exception:
            pass


vector_store = QdrantVectorStore()
