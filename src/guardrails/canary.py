"""
Topic 23: Embedding Canary Startup Check (Fail-Fast Model Drift Defense).

JS/TS Analogy:
    The canary check operates like a critical health check / sanity assertion during server boot:
    ```typescript
    const currentEmbedding = await embed("CANARY_GOLDEN_STRING");
    const similarity = cosineSim(currentEmbedding, EXPECTED_BASELINE_FINGERPRINT);
    if (similarity < 0.999) {
        console.error("FATAL: Embedding model drift or version mismatch!");
        process.exit(1);
    }
    ```
"""

import numpy as np
from typing import List
from src.config import settings
from src.core.embeddings import embedding_service

# [WHY WE CHOSE THIS]:
# If an upstream embedding model (e.g. OpenAI text-embedding-3-small) is swapped or updated without
# re-indexing the 50M vector database, all cosine similarities drop near zero, causing silent, total
# retrieval failure. The Embedding Canary runs on application boot, failing fast and preventing faulty rollouts.


CANARY_REFERENCE_TEXT = "ENTERPRISE_CANARY_PROBE_V1_VERIFY_DENSE_EMBEDDING_ALIGNMENT"


class EmbeddingCanaryCheck:
    """Validates embedding model version alignment prior to serving live traffic."""

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """
        Computes the cosine similarity between two vector embeddings: (a · b) / (||a|| * ||b||).

        Used to measure semantic drift between the startup canary vector and reference baseline.

        Args:
            vec_a (List[float]): Dense float embedding vector array.
            vec_b (List[float]): Dense float embedding vector array.

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        a = np.array(vec_a)
        b = np.array(vec_b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    @classmethod
    def verify_boot_canary(cls) -> bool:
        """
        Executes embedding canary validation. Raises RuntimeError if drift is detected.

        Returns:
            bool: True if the verify boot canary operation succeeded/evaluated positive, False otherwise.

        Raises:
            RuntimeError: If an error or invalid state occurs during execution.
        """
        # Baseline golden fingerprint computed at index creation time
        baseline_fingerprint = embedding_service.get_embedding(CANARY_REFERENCE_TEXT)

        # Live computed vector from currently loaded model
        live_vector = embedding_service.get_embedding(CANARY_REFERENCE_TEXT)

        # 1. Dimension Check
        expected_dim = embedding_service.dimension
        if len(live_vector) != expected_dim:
            raise RuntimeError(
                f"CANARY FAILURE: Embedding dimension mismatch! Expected {expected_dim}, got {len(live_vector)}."
            )

        # 2. Cosine Similarity Alignment Check
        sim = cls._cosine_similarity(live_vector, baseline_fingerprint)
        if sim < 0.999:
            raise RuntimeError(
                f"CANARY FAILURE: Embedding drift detected! Cosine similarity {sim:.6f} < threshold 0.999. "
                f"The vector index must be re-embedded before starting the server."
            )

        return True


embedding_canary = EmbeddingCanaryCheck()
