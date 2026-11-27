"""
Cross-Encoder Reranking Engine.
Prunes top-20 hybrid candidates down to top-3/5 high-precision chunks
prior to prompt context injection to eliminate noise and hallucinations.
"""

import logging
import numpy as np
from typing import List, Optional
from pydantic import BaseModel

from rag.retriever import RetrievedChunk
from src.core.embeddings import embedding_service

logger = logging.getLogger("rag.reranker")


class RerankResult(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    contextual_text: str
    rrf_score: float
    rerank_score: float
    rank: int


class CrossEncoderReranker:
    """Production cross-encoder re-scoring candidate chunks against the input query."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _ensure_model_loaded(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info(f"Loaded CrossEncoder model '{self.model_name}'")
            except Exception as exc:
                logger.info(f"CrossEncoder neural weights unavailable ({exc}). Using cosine semantic similarity re-scorer.")
                self._model = False

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5
    ) -> List[RerankResult]:
        """
        Reranks retrieved candidate chunks and returns the top-k highest precision results.
        """
        if not candidates:
            return []

        self._ensure_model_loaded()

        pairs = [[query, c.contextual_text or c.text] for c in candidates]

        if self._model:
            try:
                scores = self._model.predict(pairs)
            except Exception as exc:
                logger.warning(f"CrossEncoder prediction error: {exc}. Falling back to semantic cosine.")
                scores = self._compute_semantic_fallback_scores(query, candidates)
        else:
            scores = self._compute_semantic_fallback_scores(query, candidates)

        results: List[RerankResult] = []
        for idx, chunk in enumerate(candidates):
            score = float(scores[idx]) if idx < len(scores) else 0.0
            results.append(
                RerankResult(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    tenant_id=chunk.tenant_id,
                    text=chunk.text,
                    contextual_text=chunk.contextual_text,
                    rrf_score=chunk.rrf_score,
                    rerank_score=score,
                    rank=0
                )
            )

        # Sort descending by rerank score
        results.sort(key=lambda x: x.rerank_score, reverse=True)

        for rank, res in enumerate(results[:top_k], start=1):
            res.rank = rank

        return results[:top_k]

    @staticmethod
    def _compute_semantic_fallback_scores(query: str, candidates: List[RetrievedChunk]) -> List[float]:
        """Fallback semantic scoring using dense embeddings and cosine similarity."""
        query_emb = np.array(embedding_service.get_embedding(query))
        query_norm = np.linalg.norm(query_emb)
        scores = []

        for c in candidates:
            chunk_emb = np.array(embedding_service.get_embedding(c.contextual_text or c.text))
            chunk_norm = np.linalg.norm(chunk_emb)
            if query_norm > 0 and chunk_norm > 0:
                sim = float(np.dot(query_emb, chunk_emb) / (query_norm * chunk_norm))
            else:
                sim = 0.0
            scores.append(sim)

        return scores


cross_encoder_reranker = CrossEncoderReranker()
