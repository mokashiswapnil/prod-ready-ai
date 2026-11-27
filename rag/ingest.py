"""
Production RAG Ingestion Engine.
Implements semantic/recursive chunking with contextual document headers,
tenant/ACL metadata tagging, and incremental content_hash deduplication.
"""

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from src.core.database import db_manager, ContentHash
from src.core.redis_client import redis_manager
from src.core.vector_store import vector_store
from src.core.embeddings import embedding_service
from src.retrieval.hybrid_search import bm25_index

logger = logging.getLogger("rag.ingest")


class DocumentChunk(BaseModel):
    """Structured representation of an indexed chunk with contextual header and ACLs."""
    chunk_id: str
    doc_id: str
    tenant_id: str
    chunk_index: int
    text: str
    contextual_text: str  # text prepended with [Document: ... | Section: ...]
    content_hash: str
    allowed_roles: List[str] = Field(default_factory=lambda: ["member", "operator", "admin"])
    user_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestionResult(BaseModel):
    doc_id: str
    tenant_id: str
    total_chunks: int
    new_chunks_indexed: int
    skipped_duplicates: int
    chunk_ids: List[str]


class RAGIngestionEngine:
    """Manages document chunking, contextual header synthesis, deduplication, and indexing."""

    HEADING_REGEX = re.compile(r"^(#{1,4}\s+.+)$", re.MULTILINE)

    def __init__(self, target_chunk_size: int = 600, overlap_size: int = 100):
        self.target_chunk_size = target_chunk_size
        self.overlap_size = overlap_size

    @staticmethod
    def compute_chunk_hash(text: str, tenant_id: str, doc_id: str) -> str:
        """Computes SHA-256 fingerprint for incremental deduplication."""
        hasher = hashlib.sha256()
        hasher.update(tenant_id.encode("utf-8"))
        hasher.update(doc_id.encode("utf-8"))
        hasher.update(text.strip().encode("utf-8"))
        return hasher.hexdigest()

    def recursive_split_text(self, document_text: str) -> List[tuple[str, str]]:
        """
        Recursively segments text by section headings and paragraphs.
        Returns a list of (section_header, text_block) tuples.
        """
        lines = document_text.split("\n")
        sections: List[tuple[str, str]] = []
        current_header = "General"
        current_buffer: List[str] = []

        for line in lines:
            heading_match = self.HEADING_REGEX.match(line)
            if heading_match:
                # Flush previous buffer if populated
                if current_buffer:
                    body = "\n".join(current_buffer).strip()
                    if body:
                        sections.append((current_header, body))
                    current_buffer = []
                current_header = heading_match.group(1).lstrip("#").strip()
            else:
                current_buffer.append(line)

        if current_buffer:
            body = "\n".join(current_buffer).strip()
            if body:
                sections.append((current_header, body))

        # Further slice oversized sections into target-sized chunks
        chunks: List[tuple[str, str]] = []
        for header, content in sections:
            if len(content) <= self.target_chunk_size:
                chunks.append((header, content))
            else:
                paragraphs = content.split("\n\n")
                sub_buffer = ""
                for p in paragraphs:
                    if len(sub_buffer) + len(p) + 2 <= self.target_chunk_size:
                        sub_buffer = f"{sub_buffer}\n\n{p}".strip()
                    else:
                        if sub_buffer:
                            chunks.append((header, sub_buffer))
                        sub_buffer = p
                if sub_buffer:
                    chunks.append((header, sub_buffer))

        return chunks

    async def ingest_document(
        self,
        doc_id: str,
        doc_title: str,
        document_text: str,
        tenant_id: str,
        allowed_roles: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None
    ) -> IngestionResult:
        """
        Splits text, applies contextual headers, skips duplicate hashes, and stores in vector/sparse indices.
        """
        raw_sections = self.recursive_split_text(document_text)
        roles = allowed_roles or ["member", "operator", "admin"]
        meta = extra_metadata or {}

        indexed_count = 0
        skipped_count = 0
        chunk_ids: List[str] = []

        for idx, (header, text_block) in enumerate(raw_sections):
            c_hash = self.compute_chunk_hash(text_block, tenant_id, doc_id)
            chunk_id = f"{doc_id}_c{idx}"

            # Step 1: Incremental deduplication check via Redis
            redis_dedup_key = f"content_hash:{tenant_id}:{c_hash}"
            already_indexed = await redis_manager.get(redis_dedup_key)

            if already_indexed:
                skipped_count += 1
                chunk_ids.append(chunk_id)
                continue

            # Step 2: Contextual Document Header synthesis
            # Invariant: Chunk text is prepended with document context header to preserve global topic identity
            contextual_header = f"[Document: {doc_title} | Section: {header} | Tenant: {tenant_id}]\n"
            contextual_text = f"{contextual_header}{text_block}"

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                tenant_id=tenant_id,
                chunk_index=idx,
                text=text_block,
                contextual_text=contextual_text,
                content_hash=c_hash,
                allowed_roles=roles,
                user_id=user_id,
                metadata={**meta, "doc_title": doc_title, "section_header": header}
            )

            # Step 3: Embed and store in Dense Vector Store
            try:
                embedding = embedding_service.get_embedding(contextual_text)
                await vector_store.upsert_chunks([
                    {
                        "id": chunk_id,
                        "vector": embedding,
                        "payload": {
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "tenant_id": tenant_id,
                            "text": text_block,
                            "contextual_text": contextual_text,
                            "allowed_roles": roles,
                            "user_id": user_id,
                            "content_hash": c_hash,
                            **chunk.metadata
                        }
                    }
                ])
            except Exception as exc:
                logger.warning(f"Dense vector upsert fallback: {exc}")

            # Step 4: Index into Sparse BM25 Engine
            bm25_index.index_document(
                chunk_id=chunk_id,
                text=contextual_text,
                payload={
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "text": text_block,
                    "contextual_text": contextual_text,
                    "allowed_roles": roles,
                    "user_id": user_id,
                    "content_hash": c_hash
                }
            )

            # Step 5: Mark hash in Redis cache (30-day TTL)
            await redis_manager.set(redis_dedup_key, chunk_id, ex=2592000)

            indexed_count += 1
            chunk_ids.append(chunk_id)

        return IngestionResult(
            doc_id=doc_id,
            tenant_id=tenant_id,
            total_chunks=len(raw_sections),
            new_chunks_indexed=indexed_count,
            skipped_duplicates=skipped_count,
            chunk_ids=chunk_ids
        )


rag_ingestion_engine = RAGIngestionEngine()
