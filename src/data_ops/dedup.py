"""
Topic 15: Content Deduplication Worker (SHA-256 Chunk Hashing).

JS/TS Analogy:
    Deduplication acts as an idempotent content-addressed storage filter:
    ```typescript
    const hash = crypto.createHash('sha256').update(`${tenantId}:${chunkText}`).digest('hex');
    const exists = await db.contentHash.findUnique({ where: { hashId: hash } });
    if (exists) return { skipped: true };
    ```
"""

import hashlib
from typing import List, Dict, Any, Tuple
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from src.core.database import db_manager, ContentHash

# [WHY WE CHOSE THIS]:
# Ingesting 50M enterprise documents costs hundreds of thousands of dollars in GPU embedding cycles.
# 60-80% of document updates contain identical paragraphs (disclaimers, headers, unchanged sections).
# SHA-256 content hashing at the chunk level skips identical chunks before embedding, cutting compute bills by 70%.


class ContentDeduplicator:
    """Computes SHA-256 digests and checks PostgreSQL registry to skip duplicate chunks."""

    @staticmethod
    def compute_chunk_hash(tenant_id: str, doc_id: str, chunk_text: str) -> str:
        """
        Computes deterministic SHA-256 content digest.

        Args:
            tenant_id (str): Unique multi-tenant isolation identifier.
            doc_id (str): Unique identifier for the document or chunk entity.
            chunk_text (str): Parameter for chunk text.

        Returns:
            str: Output string or serialized payload.
        """
        payload = f"{tenant_id}:{chunk_text.strip()}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    async def filter_unchanged_chunks(
        cls,
        tenant_id: str,
        doc_id: str,
        chunks: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Filters out chunks that already exist in PostgreSQL with identical SHA-256 hash.

        Returns (new_or_modified_chunks, skipped_count).

        Args:
            tenant_id (str): Unique multi-tenant isolation identifier.
            doc_id (str): Unique identifier for the document or chunk entity.
            chunks (List[Dict[str, Any]]): Parameter for chunks.

        Returns:
            Tuple[List[Dict[str, Any]], int]: Structured dictionary containing execution metadata or results.
        """
        if not chunks:
            return [], 0

        # Map chunks by their computed hash
        chunk_hash_map: Dict[str, Dict[str, Any]] = {}
        for idx, chunk in enumerate(chunks):
            ch_hash = cls.compute_chunk_hash(tenant_id, doc_id, chunk["text"])
            chunk["hash_id"] = ch_hash
            chunk["chunk_index"] = idx
            chunk_hash_map[ch_hash] = chunk

        hashes = list(chunk_hash_map.keys())

        # Query existing hashes from PostgreSQL
        existing_hashes = set()
        async with db_manager.session_factory() as session:
            stmt = select(ContentHash.hash_id).where(
                ContentHash.tenant_id == tenant_id,
                ContentHash.hash_id.in_(hashes)
            )
            result = await session.execute(stmt)
            existing_hashes = set(result.scalars().all())

        new_chunks = [c for c in chunks if c["hash_id"] not in existing_hashes]
        skipped_count = len(chunks) - len(new_chunks)

        return new_chunks, skipped_count

    @classmethod
    async def record_new_chunk_hashes(
        cls,
        tenant_id: str,
        doc_id: str,
        new_chunks: List[Dict[str, Any]]
    ):
        """
        Persists newly embedded chunk hashes into PostgreSQL.

        Args:
            tenant_id (str): Unique multi-tenant isolation identifier.
            doc_id (str): Unique identifier for the document or chunk entity.
            new_chunks (List[Dict[str, Any]]): Parameter for new chunks.
        """
        if not new_chunks:
            return

        async with db_manager.session_factory() as session:
            for chunk in new_chunks:
                record = ContentHash(
                    hash_id=chunk["hash_id"],
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    chunk_index=chunk["chunk_index"]
                )
                session.add(record)
            await session.commit()


content_deduplicator = ContentDeduplicator()
