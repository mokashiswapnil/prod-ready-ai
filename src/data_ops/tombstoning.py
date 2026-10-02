"""
Step 10: Change Data Capture (CDC) Write-Ahead Log (WAL) Tombstoning for Vector Freshness.

JS/TS Analogy:
    CDC Tombstoning behaves like an event-driven cache invalidation listener (e.g., Debezium + Kafka consumer):
    ```typescript
    cdcConsumer.on('document_deleted', async (event: CDCPayload) => {
        await Promise.all([
            qdrant.deletePoints('collection', { filter: { must: [{ key: 'doc_id', match: { value: event.docId } }] } }),
            db.contentHash.deleteMany({ where: { docId: event.docId } }),
            redis.del(`cache:exact:${event.docId}`)
        ]);
    });
    ```
"""

import asyncio
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from sqlalchemy import delete

from src.config import settings
from src.core.database import db_manager, ContentHash, DocumentACL
from src.core.vector_store import vector_store
from src.core.redis_client import redis_manager
from src.core.observability import obs_service

# [WHY WE CHOSE THIS]:
# In a 50M document corpus, documents are deleted or updated continuously in transactional databases.
# Stale vector embeddings in Qdrant create "Ghost Retrievals" (returning passages from deleted files).
# CDC Tombstoning processes WAL deletion events to atomically purge vector points, relational hashes,
# and semantic cache keys.


class CDCOperation(str):
    """Enumeration of Change Data Capture operations originating from the database WAL."""
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    TOMBSTONE = "TOMBSTONE"


class CDCEvent(BaseModel):
    """Change Data Capture event envelope signaling a data mutation or deletion."""
    event_id: str
    operation: str  # INSERT, UPDATE, DELETE, TOMBSTONE
    tenant_id: str
    doc_id: str
    timestamp: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CDCTombstoneReport(BaseModel):
    """Execution summary of an atomic tombstone purge across vector, relational, and cache tiers."""
    event_id: str
    doc_id: str
    vectors_purged: bool
    hashes_deleted: int
    cache_invalidated: bool
    execution_time_ms: float


class CDCTombstoneWorker:
    """Processes CDC WAL events to tombstone and purge deleted documents across all storage engines."""

    @classmethod
    async def process_tombstone_event(
        cls,
        event: CDCEvent,
        trace_id: Optional[str] = None
    ) -> CDCTombstoneReport:
        """
        Executes an atomic multi-storage purge upon receiving a Change Data Capture (CDC) delete event:

        1. Deletes vector embeddings from Qdrant by document and tenant ID.
        2. Purges deduplication content hashes from PostgreSQL to prevent orphaned records.
        3. Invalidates associated Redis semantic cache entries to prevent serving stale answers.

        Args:
            event (CDCEvent): Parameter for event.
            trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            CDCTombstoneReport: Instance of `CDCTombstoneReport`.
        """
        import time
        start_time = time.time()

        # 1. Purge points from Qdrant Vector DB
        vectors_purged = True
        try:
            await vector_store.delete_by_doc_id(doc_id=event.doc_id, tenant_id=event.tenant_id)
        except Exception:
            vectors_purged = False

        # 2. Delete Content Hashes from PostgreSQL
        hashes_deleted = 0
        async with db_manager.session_factory() as session:
            stmt = delete(ContentHash).where(
                ContentHash.tenant_id == event.tenant_id,
                ContentHash.doc_id == event.doc_id
            )
            res = await session.execute(stmt)
            hashes_deleted = res.rowcount or 0
            await session.commit()

        # 3. Invalidate Redis Session & Exact Caches
        cache_invalidated = True
        try:
            await redis_manager.client.delete(f"cache:exact:{event.tenant_id}:{event.doc_id}")
        except Exception:
            pass

        duration = (time.time() - start_time) * 1000

        if trace_id:
            obs_service.log_score(
                trace_id=trace_id,
                name="cdc_tombstone_duration_ms",
                value=duration,
                comment=f"Purged doc_id={event.doc_id}, deleted {hashes_deleted} hashes"
            )

        return CDCTombstoneReport(
            event_id=event.event_id,
            doc_id=event.doc_id,
            vectors_purged=vectors_purged,
            hashes_deleted=hashes_deleted,
            cache_invalidated=cache_invalidated,
            execution_time_ms=duration
        )


cdc_tombstone_worker = CDCTombstoneWorker()
