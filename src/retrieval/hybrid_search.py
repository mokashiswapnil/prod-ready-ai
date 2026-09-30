"""
Module 4: Hybrid Search with Reciprocal Rank Fusion (RRF, k=60).

JS/TS Analogy:
    Parallel execution and Rank Fusion:
    ```typescript
    const [denseHits, sparseHits] = await Promise.all([
        runDenseSearch(queryVector),
        runBM25Search(queryTokens)
    ]);
    const fused = rrfMerge(denseHits, sparseHits, 60);
    ```
"""

import asyncio
import math
import re
from typing import List, Dict, Any, Tuple
from collections import defaultdict
from pydantic import BaseModel

from src.config import settings
from src.core.vector_store import vector_store
from src.core.embeddings import embedding_service

# [WHY WE CHOSE THIS]:
# Pure dense vector search frequently fails on exact string tokens (UUIDs, error codes, SKUs, camelCase functions).
# Pure BM25 fails on semantic synonyms and conceptual paraphrasing.
# Hybrid Search + RRF combines the strengths of both without needing score normalization calibration.


class SearchCandidate(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    dense_rank: int = 9999
    sparse_rank: int = 9999
    rrf_score: float = 0.0
    metadata: Dict[str, Any] = {}


class BM25SparseEngine:
    """In-memory BM25 sparse keyword index for token-level term frequency ranking."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: Dict[str, Dict[str, Any]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.term_freqs: Dict[str, Dict[str, int]] = {}  # chunk_id -> term -> count
        self.doc_freqs: Dict[str, int] = defaultdict(int)  # term -> num docs containing term

    def _tokenize(self, text: str) -> List[str]:
        return [t.lower() for t in re.findall(r"\w+", text)]

    def index_document(self, chunk_id: str, text: str, payload: Dict[str, Any]):
        tokens = self._tokenize(text)
        length = len(tokens)
        self.corpus[chunk_id] = payload
        self.doc_lengths[chunk_id] = length

        # Update average length
        self.avg_doc_length = sum(self.doc_lengths.values()) / max(len(self.doc_lengths), 1)

        tf: Dict[str, int] = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        self.term_freqs[chunk_id] = tf

        for t in tf.keys():
            self.doc_freqs[t] += 1

    def search(self, query: str, tenant_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        tokens = self._tokenize(query)
        scores: Dict[str, float] = defaultdict(float)
        n_docs = max(len(self.corpus), 1)

        for chunk_id, payload in self.corpus.items():
            if payload.get("tenant_id") != tenant_id:
                continue

            doc_len = self.doc_lengths[chunk_id]
            tf_map = self.term_freqs[chunk_id]

            for t in tokens:
                if t in tf_map:
                    tf = tf_map[t]
                    df = self.doc_freqs.get(t, 0)
                    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                    score = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * (doc_len / max(self.avg_doc_length, 1))))
                    scores[chunk_id] += score

        sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [
            {
                "chunk_id": chunk_id,
                "score": score,
                "payload": self.corpus[chunk_id]
            }
            for chunk_id, score in sorted_chunks
        ]


bm25_index = BM25SparseEngine()


class HybridSearchOrchestrator:
    """Executes parallel Dense + Sparse searches and fuses rankings using RRF."""

    @staticmethod
    def compute_rrf_score(ranks: List[int], k: int = 60) -> float:
        """
        RRF Equation: Score(d) = sum(1 / (k + rank_i))
        """
        return sum(1.0 / (k + rank) for rank in ranks)

    @classmethod
    async def search(
        cls,
        query: str,
        tenant_id: str,
        top_k: int = 10,
        k_constant: int = settings.RRF_K
    ) -> List[SearchCandidate]:
        """
        Executes parallel searches and merges via Reciprocal Rank Fusion.
        """
        query_vector = embedding_service.get_embedding(query)

        # 1. Parallel search execution
        # JS/TS Analogy: `const [denseHits, sparseHits] = await Promise.all([...])`
        dense_task = vector_store.dense_search(
            query_vector=query_vector,
            tenant_id=tenant_id,
            limit=top_k * 2
        )
        sparse_task = asyncio.to_thread(
            bm25_index.search,
            query=query,
            tenant_id=tenant_id,
            limit=top_k * 2
        )

        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task, return_exceptions=True)

        dense_hits = dense_results if isinstance(dense_results, list) else []
        sparse_hits = sparse_results if isinstance(sparse_results, list) else []

        candidates: Dict[str, SearchCandidate] = {}

        # 2. Assign Dense Ranks
        # JS/TS Analogy: `denseHits.forEach((hit, index) => ...)`
        for rank, hit in enumerate(dense_hits, start=1):
            cid = str(hit["id"])
            payload = hit.get("payload", {})
            candidates[cid] = SearchCandidate(
                chunk_id=cid,
                doc_id=payload.get("doc_id", cid),
                text=payload.get("text", ""),
                dense_rank=rank,
                metadata=payload
            )

        # 3. Assign Sparse Ranks
        for rank, hit in enumerate(sparse_hits, start=1):
            cid = str(hit["chunk_id"])
            payload = hit.get("payload", {})
            if cid in candidates:
                candidates[cid].sparse_rank = rank
            else:
                candidates[cid] = SearchCandidate(
                    chunk_id=cid,
                    doc_id=payload.get("doc_id", cid),
                    text=payload.get("text", ""),
                    sparse_rank=rank,
                    metadata=payload
                )

        # 4. Compute RRF Scores
        fused_list: List[SearchCandidate] = []
        for candidate in candidates.values():
            active_ranks = []
            if candidate.dense_rank != 9999:
                active_ranks.append(candidate.dense_rank)
            if candidate.sparse_rank != 9999:
                active_ranks.append(candidate.sparse_rank)

            candidate.rrf_score = cls.compute_rrf_score(active_ranks, k=k_constant)
            fused_list.append(candidate)

        # Sort descending by RRF score
        fused_list.sort(key=lambda x: x.rrf_score, reverse=True)
        return fused_list[:top_k]


hybrid_search_orchestrator = HybridSearchOrchestrator()
