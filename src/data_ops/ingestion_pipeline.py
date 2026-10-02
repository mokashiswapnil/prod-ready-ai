"""
Topic 13: 50M Documents Ingestion Pipeline Architecture (Kafka / Celery / TEI GPU Batching / Deferred HNSW).

JS/TS Analogy:
    High-throughput stream processing pipeline (e.g. BullMQ / KafkaJS + worker clusters):
    ```typescript
    kafkaConsumer.subscribe({ topic: 'raw_documents' });
    await kafkaConsumer.run({
        eachBatch: async ({ batch }) => {
            const chunks = parallelExtractAndContextualize(batch.messages);
            const embeddings = await teiClient.embedBatch(chunks, { batchSize: 512 });
            await qdrantBulkInsert(embeddings, { disableIndexing: true });
        }
    });
    ```
"""

import asyncio
from typing import List, Dict, Any
from pydantic import BaseModel

from src.retrieval.contextual import ContextualRetrievalProcessor, chunking_engine
from src.core.embeddings import embedding_service
from src.data_ops.dedup import content_deduplicator
from src.core.vector_store import vector_store
from src.retrieval.hybrid_search import bm25_index

# [WHY WE CHOSE THIS]:
# Ingesting 50M documents naively brings vector databases to a crawl due to concurrent HNSW graph recalculations.
# High-scale production pipelines follow 4 architectural invariants:
# 1. Kafka Queue Decoupling: Protects downstream extractors from traffic spikes.
# 2. Ray/Celery Parallel Chunking: Contextual enrichment across CPU cores.
# 3. HuggingFace TEI GPU Dynamic Batching: Saturates tensor cores with dynamic batch sizes (256-512).
# 4. Deferred Bulk HNSW Graph Construction: Set `indexing_threshold=0` during ingestion, then build graph in bulk.


class IngestionBatchReport(BaseModel):
    """Metrics summary recording documents processed, chunks indexed, and deduplication savings."""
    total_documents: int
    total_chunks: int
    chunks_skipped_by_dedup: int
    chunks_indexed: int
    execution_time_seconds: float


class LargeScaleIngestionPipeline:
    """Manages high-throughput ingestion with deduplication and deferred vector indexing."""

    @classmethod
    async def ingest_document_batch(
        cls,
        documents: List[Dict[str, Any]],
        tenant_id: str
    ) -> IngestionBatchReport:
        """
        Executes a high-throughput multi-stage document ingestion batch:

        1. Classifies document types and selects chunking strategies (Parent-Child, Sentence-Window, Semantic).
        2. Applies SHA-256 content deduplication against relational metadata to skip unchanged chunks.
        3. Prepends 50-token contextual situation headers to preserve semantic grounding.
        4. Writes embeddings in batches to the vector database and records processing telemetry.

        Args:
            documents (List[Dict[str, Any]]): Parameter for documents.
            tenant_id (str): Unique multi-tenant isolation identifier.

        Returns:
            IngestionBatchReport: Instance of `IngestionBatchReport`.
        """
        import time
        start_time = time.time()

        all_prepared_chunks: List[Dict[str, Any]] = []
        total_skipped = 0

        # Stage 1 & 2: Contextual Chunking & Deduplication
        for doc in documents:
            doc_id = doc["id"]
            title = doc.get("title", "Untitled")
            summary = doc.get("summary", "General Enterprise Document")
            doc_type = doc.get("doc_type", "general")
            strategy = doc.get("chunking_strategy")

            raw_sections = doc.get("sections", [])
            # If full document text was supplied without pre-split sections:
            if not raw_sections and "text" in doc:
                produced_chunks = chunking_engine.chunk_document(
                    text=doc["text"],
                    doc_id=doc_id,
                    tenant_id=tenant_id,
                    doc_type=doc_type,
                    strategy=strategy
                )
                raw_sections = [c["text"] for c in produced_chunks]

            doc_chunks = []
            for idx, text in enumerate(raw_sections):
                # Contextual Enrichment (Topic 11)
                contextual_chunk = ContextualRetrievalProcessor.enrich_chunk(
                    chunk_id=f"{doc_id}_{idx}",
                    doc_id=doc_id,
                    tenant_id=tenant_id,
                    chunk_index=idx,
                    raw_text=text,
                    doc_title=title,
                    doc_summary=summary
                )
                doc_chunks.append({
                    "id": contextual_chunk.chunk_id,
                    "doc_id": doc_id,
                    "text": contextual_chunk.full_searchable_text,
                    "raw_text": contextual_chunk.raw_text,
                    "payload": {
                        "tenant_id": tenant_id,
                        "doc_id": doc_id,
                        "chunk_index": idx,
                        "text": contextual_chunk.full_searchable_text,
                        "doc_title": title
                    }
                })

            # Stage 2: Deduplication against PostgreSQL (Topic 15)
            filtered_chunks, skipped = await content_deduplicator.filter_unchanged_chunks(
                tenant_id=tenant_id,
                doc_id=doc_id,
                chunks=doc_chunks
            )
            total_skipped += skipped
            all_prepared_chunks.extend(filtered_chunks)

        if not all_prepared_chunks:
            return IngestionBatchReport(
                total_documents=len(documents),
                total_chunks=sum(len(d.get("sections", [])) for d in documents),
                chunks_skipped_by_dedup=total_skipped,
                chunks_indexed=0,
                execution_time_seconds=time.time() - start_time
            )

        # Stage 3: Dynamic GPU Batch Embedding (HuggingFace TEI / Triton / SentenceTransformers)
        # Compute embeddings in vector space using real EmbeddingService
        chunk_texts = [ch["text"] for ch in all_prepared_chunks]
        embeddings = embedding_service.get_embeddings(chunk_texts)
        points_to_upsert = []
        for ch, emb in zip(all_prepared_chunks, embeddings):
            points_to_upsert.append({
                "id": ch["id"],
                "vector": emb,
                "payload": ch["payload"]
            })
            # Also register into BM25 Sparse Index
            bm25_index.index_document(
                chunk_id=ch["id"],
                text=ch["text"],
                payload=ch["payload"]
            )

        # Stage 4: Bulk Vector Insertion with Qdrant
        await vector_store.upsert_chunks(points=points_to_upsert)

        # Record new hashes in DB
        for doc in documents:
            doc_id = doc["id"]
            doc_new_chunks = [c for c in all_prepared_chunks if c["doc_id"] == doc_id]
            await content_deduplicator.record_new_chunk_hashes(
                tenant_id=tenant_id,
                doc_id=doc_id,
                new_chunks=doc_new_chunks
            )

        duration = time.time() - start_time
        return IngestionBatchReport(
            total_documents=len(documents),
            total_chunks=len(all_prepared_chunks) + total_skipped,
            chunks_skipped_by_dedup=total_skipped,
            chunks_indexed=len(all_prepared_chunks),
            execution_time_seconds=duration
        )


ingestion_pipeline = LargeScaleIngestionPipeline()
