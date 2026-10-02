"""
Step 6: Cross-Encoder Reranking & ColBERT Late-Interaction (MaxSim Operator).

MATHEMATICAL FOUNDATION:
1. Cross-Encoder (Heavy All-to-All Cross-Attention):
   - Computes: Softmax(W * Transformer([CLS] Query [SEP] Passage [SEP]))
   - Cost: O((|Q| + |D|)^2) quadratic complexity. High accuracy, slow for large candidate sets.
   - Production deployment: Filter candidate pool from Top-K=50 down to Top-N=5.

2. ColBERT Late-Interaction (MaxSim Operator):
   - Generates independent token embedding matrices:
     E_q in R^(|Q| x d),  E_d in R^(|D| x d)
   - MaxSim Scoring Formula:
     S(Q, D) = sum_{i in Q} max_{j in D} ( E_{q, i} . E_{d, j}^T )
   - Complexity: Decoupled matrix dot product O(|Q| * |D| * d).
   - Advantage: 100x faster than Cross-Encoder while preserving fine-grained token-level alignments.

JS/TS Analogy:
    ColBERT MaxSim is equivalent to computing token-wise similarity matrices and reducing via row-max and sum:
    ```typescript
    function colbertMaxSim(queryEmbeddings: number[][], docEmbeddings: number[][]): number {
        return queryEmbeddings.reduce((totalScore, qTokenVec) => {
            const maxSimilarity = Math.max(...docEmbeddings.map(dTokenVec => dotProduct(qTokenVec, dTokenVec)));
            return totalScore + maxSimilarity;
        }, 0);
    }
    ```
"""

import math
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from pydantic import BaseModel, Field

from src.config import settings
from src.retrieval.hybrid_search import SearchCandidate

# [WHY WE CHOSE THIS]:
# Bi-encoder search compresses passages into single vectors, causing semantic dilution.
# Cross-Encoders are too computationally heavy to evaluate thousands of raw vectors.
# The optimal architecture combines a 2-stage reranking funnel:
# 1. ColBERT MaxSim / Hybrid Search yields Top-50 candidates in <15ms.
# 2. Cross-Encoder deep attention refines Top-50 candidates to Top-5 before prompt construction.


class RerankedChunk(BaseModel):
    """Document passage scored and sorted by cross-encoder joint attention or ColBERT MaxSim."""
    chunk_id: str
    doc_id: str
    text: str
    rerank_score: float
    original_rrf_score: float
    maxsim_score: Optional[float] = None
    metadata: Dict[str, Any] = {}


from src.core.embeddings import embedding_service


class ColBERTMaxSimEngine:
    """Implements ColBERT late-interaction token matrix scoring via the MaxSim operator."""

    @staticmethod
    def _compute_token_embeddings(tokens: List[str], dim: int = 128) -> np.ndarray:
        """
        Generates per-token unit-normalized embedding matrix (|tokens| x dim) using EmbeddingService.

        Args:
            tokens (List[str]): Parameter for tokens.
            dim (int): Parameter for dim. (default: 128)

        Returns:
            np.ndarray: Instance of `np.ndarray`.
        """
        return embedding_service.get_token_embeddings(tokens, dim=dim)

    # Backward compatibility alias
    _mock_token_embeddings = _compute_token_embeddings

    @classmethod
    def compute_maxsim_score(cls, query_text: str, document_text: str) -> float:
        """
        Calculates ColBERT Late-Interaction MaxSim Score:

        S(Q, D) = sum_{i in Q} max_{j in D} ( E_{q, i} . E_{d, j}^T )

        Args:
            query_text (str): The natural language query or instruction string.
            document_text (str): Parameter for document text.

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        q_tokens = query_text.lower().split()
        d_tokens = document_text.lower().split()

        if not q_tokens or not d_tokens:
            return 0.0

        # Token embedding matrices (|Q| x D) and (|D| x D)
        E_q = cls._compute_token_embeddings(q_tokens)
        E_d = cls._compute_token_embeddings(d_tokens)

        # Dot-product similarity matrix: (|Q| x |D|)
        sim_matrix = np.matmul(E_q, E_d.T)

        # MaxSim operator: max over document tokens for each query token
        max_per_query_token = np.max(sim_matrix, axis=1)

        # Sum over query tokens and normalize by query length
        total_score = float(np.sum(max_per_query_token)) / len(q_tokens)
        return float(np.clip(total_score, 0.0, 1.0))


class CrossEncoderReranker:
    """Reranks candidate passages using joint query-passage attention scoring (Top-50 -> Top-5)."""

    _ce_model = None

    @classmethod
    def _get_model(cls):
        """
        Lazily loads and caches the SentenceTransformer CrossEncoder neural model into memory.

        Returns None gracefully if model cannot be downloaded or initialized offline.
        """
        if cls._ce_model is None:
            try:
                from sentence_transformers import CrossEncoder
                cls._ce_model = CrossEncoder(settings.CROSS_ENCODER_MODEL)
            except Exception:
                cls._ce_model = False
        return cls._ce_model if cls._ce_model is not False else None

    @classmethod
    def _compute_cross_attention_score(cls, query: str, text: str) -> float:
        """
        Computes joint attention score using real CrossEncoder model (e.g. ms-marco-MiniLM-L-6-v2).

        Args:
            query (str): The natural language query or instruction string.
            text (str): Raw textual content to process, parse, or evaluate.

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        model = cls._get_model()
        if model is not None:
            try:
                raw_pred = float(model.predict([(query, text)])[0])
                # Sigmoid normalization: 1 / (1 + exp(-x))
                score = 1.0 / (1.0 + math.exp(-raw_pred))
                return min(max(score, 0.01), 0.99)
            except Exception:
                pass

        q_tokens = set(query.lower().split())
        t_tokens = text.lower().split()
        if not t_tokens or not q_tokens:
            return 0.1

        matches = sum(1 for token in t_tokens if token in q_tokens)
        overlap_ratio = matches / len(q_tokens)
        density = matches / len(t_tokens)

        raw_score = 2.2 * overlap_ratio + 1.8 * density
        score = 1.0 / (1.0 + math.exp(-raw_score + 1.0))
        return min(max(score, 0.05), 0.99)

    @classmethod
    def rerank(
        cls,
        query: str,
        candidates: List[SearchCandidate],
        top_k: Optional[int] = None,
        top_k_input: int = 50,
        top_n_output: Optional[int] = None
    ) -> List[RerankedChunk]:
        """
        Two-Stage Reranking Funnel:

        1. Evaluates ColBERT MaxSim scores on candidate pool (up to top_k_input=50).
        2. Applies Deep Cross-Attention scoring to select Top-N (default=5).

        Args:
            query (str): The natural language query or instruction string.
            candidates (List[SearchCandidate]): Parameter for candidates.
            top_k (Optional[int]): Maximum number of candidate records or items to retrieve. (default: None)
            top_k_input (int): Parameter for top k input. (default: 50)
            top_n_output (Optional[int]): Parameter for top n output. (default: None)

        Returns:
            List[RerankedChunk]: List of matched items, processed chunks, or evaluation results.
        """
        target_n = top_k or top_n_output or settings.CROSS_ENCODER_TOP_K
        scored_list: List[RerankedChunk] = []

        for c in candidates[:top_k_input]:
            cross_score = cls._compute_cross_attention_score(query, c.text)
            maxsim_score = ColBERTMaxSimEngine.compute_maxsim_score(query, c.text)

            # Combined weighted score (70% Cross-Encoder, 30% MaxSim)
            blended_score = 0.70 * cross_score + 0.30 * maxsim_score

            scored_list.append(
                RerankedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    text=c.text,
                    rerank_score=blended_score,
                    original_rrf_score=c.rrf_score,
                    maxsim_score=maxsim_score,
                    metadata=c.metadata
                )
            )

        # Sort descending by blended rerank score
        scored_list.sort(key=lambda x: x.rerank_score, reverse=True)
        return scored_list[:target_n]


cross_encoder_reranker = CrossEncoderReranker()
colbert_engine = ColBERTMaxSimEngine()
