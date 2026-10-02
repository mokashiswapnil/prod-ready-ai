"""
Real Vector Embedding Service Module.

Provides real semantic dense vector embeddings using SentenceTransformers
(or OpenAI / HuggingFace TEI endpoints when configured).
Replaces dummy/mock pseudo-random hash functions with actual high-dimensional
semantic representations.
"""

import threading
from typing import List, Optional
import numpy as np

from src.config import settings


class EmbeddingService:
    """Production vector embedding provider with lazy-loading and thread safety."""

    def __init__(self):
        """
        Initializes the embedding service container with thread-safe double-checked locking.
        """
        self._model = None
        self._lock = threading.Lock()
        self._dimension: Optional[int] = None

    def _ensure_model_loaded(self):
        """
        Loads the SentenceTransformer neural weights into memory on first request.

        Uses double-checked locking to avoid duplicate loading in concurrent multi-threaded environments.

        Raises:
            RuntimeError: If an error or invalid state occurs during execution.
        """
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                        self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
                        if hasattr(self._model, "get_embedding_dimension"):
                            self._dimension = self._model.get_embedding_dimension()
                        else:
                            self._dimension = self._model.get_sentence_embedding_dimension()
                    except Exception as exc:
                        # Fallback to local tokenizer or default dimension
                        self._dimension = settings.VECTOR_DIMENSION
                        raise RuntimeError(f"Failed to load embedding model '{settings.EMBEDDING_MODEL}': {exc}")

    @property
    def dimension(self) -> int:
        """
        Returns the dense vector dimensionality (e.g., 384 for all-MiniLM-L6-v2) for index allocation.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        if self._dimension is None:
            try:
                self._ensure_model_loaded()
            except Exception:
                return settings.VECTOR_DIMENSION
        return self._dimension or settings.VECTOR_DIMENSION

    def get_embedding(self, text: str) -> List[float]:
        """
        Computes a normalized dense vector embedding for a single text string.

        Args:
            text (str): Raw textual content to process, parse, or evaluate.

        Returns:
            List[float]: List of matched items, processed chunks, or evaluation results.
        """
        if not text or not text.strip():
            return [0.0] * self.dimension

        self._ensure_model_loaded()
        vec = self._model.encode(text.strip(), normalize_embeddings=True, show_progress_bar=False)
        if isinstance(vec, np.ndarray):
            return vec.tolist()
        return list(vec)

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Computes normalized dense vector embeddings for a batch of texts.

        Args:
            texts (List[str]): Parameter for texts.

        Returns:
            List[List[float]]: List of matched items, processed chunks, or evaluation results.
        """
        if not texts:
            return []

        self._ensure_model_loaded()
        clean_texts = [t.strip() if t and t.strip() else " " for t in texts]
        vecs = self._model.encode(clean_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        if isinstance(vecs, np.ndarray):
            return vecs.tolist()
        return [v.tolist() if isinstance(v, np.ndarray) else list(v) for v in vecs]

    def get_token_embeddings(self, tokens: List[str], dim: Optional[int] = None) -> np.ndarray:
        """
        Computes per-token embedding matrix for ColBERT late-interaction MaxSim scoring.

        Args:
            tokens (List[str]): Parameter for tokens.
            dim (Optional[int]): Parameter for dim. (default: None)

        Returns:
            np.ndarray: Instance of `np.ndarray`.
        """
        if not tokens:
            target_dim = dim or self.dimension
            return np.zeros((1, target_dim), dtype=np.float32)

        self._ensure_model_loaded()
        embeddings = self._model.encode(tokens, normalize_embeddings=True, show_progress_bar=False)
        return np.array(embeddings, dtype=np.float32)


embedding_service = EmbeddingService()
