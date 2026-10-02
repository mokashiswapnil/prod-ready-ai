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
from typing import List, Dict, Any, Tuple, Set, Optional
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
    """Candidate passage retrieved during hybrid search with dense/sparse ranks and computed RRF score."""
    chunk_id: str
    doc_id: str
    text: str
    dense_rank: int = 9999
    sparse_rank: int = 9999
    rrf_score: float = 0.0
    metadata: Dict[str, Any] = {}


import json
import os


class BM25SparseEngine:
    """Production BM25 sparse keyword inverted index with postings lists and persistence."""

    STOPWORDS = {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
        "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
        "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
        "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "me", "more",
        "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
        "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so",
        "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
        "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
    }

    def __init__(self, k1: float = 1.5, b: float = 0.75, storage_path: str = "./data/bm25_index.json"):
        """
        Initializes the in-memory BM25 index with Okapi parameters (k1=1.5, b=0.75) and storage path.

        Args:
            k1 (float): Parameter for k1. (default: 1.5)
            b (float): Parameter for b. (default: 0.75)
            storage_path (str): Filesystem path for persistence or serialization. (default: './data/bm25_index.json')
        """
        self.k1 = k1
        self.b = b
        self.storage_path = storage_path
        self.corpus: Dict[str, Dict[str, Any]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.term_freqs: Dict[str, Dict[str, int]] = {}  # chunk_id -> term -> count
        self.doc_freqs: Dict[str, int] = defaultdict(int)  # term -> num docs containing term
        self.inverted_index: Dict[str, Set[str]] = defaultdict(set)  # term -> set of chunk_ids

    def _tokenize(self, text: str, filter_stopwords: bool = False) -> List[str]:
        """
        Tokenizes text into lowercase alphanumeric words with optional English stopword filtering.

        Args:
            text (str): Raw textual content to process, parse, or evaluate.
            filter_stopwords (bool): Whether to strip common English stopwords during tokenization. (default: False)

        Returns:
            List[str]: List of matched items, processed chunks, or evaluation results.
        """
        tokens = [t.lower() for t in re.findall(r"\w+", text)]
        if filter_stopwords:
            tokens = [t for t in tokens if t not in self.STOPWORDS and len(t) > 1]
        return tokens

    def index_document(self, chunk_id: str, text: str, payload: Dict[str, Any]):
        """
        Indexes a document chunk into the inverted postings list.

        Updates term frequencies, document frequencies, and rolling average document length.

        Args:
            chunk_id (str): Unique identifier for the document or chunk entity.
            text (str): Raw textual content to process, parse, or evaluate.
            payload (Dict[str, Any]): Arbitrary metadata dictionary associated with the payload or document.
        """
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
            self.inverted_index[t].add(chunk_id)

    def search(self, query: str, tenant_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Performs Okapi BM25 scoring across inverted index candidate postings for the given tenant.

        Returns top scored chunks with term frequencies and length normalization applied.

        Args:
            query (str): The natural language query or instruction string.
            tenant_id (str): Unique multi-tenant isolation identifier.
            limit (int): Maximum number of candidate records or items to retrieve. (default: 20)

        Returns:
            List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.
        """
        tokens = self._tokenize(query)
        scores: Dict[str, float] = defaultdict(float)
        n_docs = max(len(self.corpus), 1)

        # Inverted index candidate selection: only evaluate docs containing at least one query term
        candidate_chunk_ids: Set[str] = set()
        for t in tokens:
            if t in self.inverted_index:
                candidate_chunk_ids.update(self.inverted_index[t])

        for chunk_id in candidate_chunk_ids:
            payload = self.corpus.get(chunk_id, {})
            if payload.get("tenant_id") != tenant_id:
                continue

            doc_len = self.doc_lengths.get(chunk_id, 0)
            tf_map = self.term_freqs.get(chunk_id, {})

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

    def save_index(self, path: Optional[str] = None):
        """
        Serializes inverted index postings, vocabulary maps, and document lengths to JSON disk storage.

        Args:
            path (Optional[str]): Filesystem path for persistence or serialization. (default: None)
        """
        target = path or self.storage_path
        os.makedirs(os.path.dirname(target), exist_ok=True)
        data = {
            "corpus": self.corpus,
            "doc_lengths": self.doc_lengths,
            "avg_doc_length": self.avg_doc_length,
            "term_freqs": self.term_freqs,
            "doc_freqs": dict(self.doc_freqs),
            "inverted_index": {k: list(v) for k, v in self.inverted_index.items()}
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load_index(self, path: Optional[str] = None) -> bool:
        """
        Loads and deserializes inverted index postings from JSON disk storage into memory.

        Args:
            path (Optional[str]): Filesystem path for persistence or serialization. (default: None)

        Returns:
            bool: True if the load index operation succeeded/evaluated positive, False otherwise.
        """
        target = path or self.storage_path
        if not os.path.exists(target):
            return False
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.corpus = data.get("corpus", {})
            self.doc_lengths = data.get("doc_lengths", {})
            self.avg_doc_length = data.get("avg_doc_length", 0.0)
            self.term_freqs = data.get("term_freqs", {})
            self.doc_freqs = defaultdict(int, data.get("doc_freqs", {}))
            self.inverted_index = defaultdict(set, {k: set(v) for k, v in data.get("inverted_index", {}).items()})
            return True
        except Exception:
            return False


bm25_index = BM25SparseEngine()


class HybridSearchOrchestrator:
    """Executes parallel Dense + Sparse searches and fuses rankings using RRF."""

    @staticmethod
    def compute_rrf_score(ranks: List[int], k: int = 60) -> float:
        """
        RRF Equation: Score(d) = sum(1 / (k + rank_i))

        Args:
            ranks (List[int]): Parameter for ranks.
            k (int): Maximum number of candidate records or items to retrieve. (default: 60)

        Returns:
            float: Computed numerical metric, similarity score, or count.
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

        Args:
            query (str): The natural language query or instruction string.
            tenant_id (str): Unique multi-tenant isolation identifier.
            top_k (int): Maximum number of candidate records or items to retrieve. (default: 10)
            k_constant (int): Parameter for k constant. (default: settings.RRF_K)

        Returns:
            List[SearchCandidate]: List of matched items, processed chunks, or evaluation results.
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
