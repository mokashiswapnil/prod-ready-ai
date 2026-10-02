"""
Long-Context Evaluator: Logic Gate for RAG vs. Full-Context Stuffing.

JS/TS Analogy:
    The Long-Context Evaluator functions like a conditional cost/latency router:
    ```typescript
    export function shouldBypassRAG(docTokenCount: number, isMultiDocCorpus: boolean): LongContextDecision {
        if (!isMultiDocCorpus && docTokenCount <= 30000) {
            return { bypassRAG: true, strategy: 'FULL_CONTEXT_STUFFING', reason: 'Single bounded document < 30k tokens' };
        }
        return { bypassRAG: false, strategy: 'HYBRID_RAG_PIPELINE', reason: 'Unbounded multi-doc corpus or > 30k tokens' };
    }
    ```
"""

from enum import Enum
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field

# [WHY WE CHOSE THIS]:
# Modern foundation LLMs (Gemini 1.5 Pro, Claude 3.5 Sonnet, GPT-4o) support 128k-2M context windows.
# When a user attaches a single document <30k tokens (e.g., a single contract or quarterly report),
# chunking and vector retrieval inherently destroy cross-paragraph coherence, table layout, and global narrative.
# In contrast, for unbounded multi-million-token enterprise corpora, stuffing is economically and computationally impossible.
# The Long-Context Evaluator dynamically switches between Full-Context Stuffing and Hybrid RAG.


class ContextStrategy(str, Enum):
    """Execution strategy determining whether to stuff whole document or invoke hybrid RAG."""
    FULL_CONTEXT_STUFFING = "FULL_CONTEXT_STUFFING"  # Single bounded document < 30k tokens
    HYBRID_RAG_PIPELINE = "HYBRID_RAG_PIPELINE"      # Multi-document or > 30k tokens


class LongContextDecision(BaseModel):
    """Decision envelope indicating whether to bypass RAG based on token volume and doc count."""
    strategy: ContextStrategy
    bypass_rag: bool
    estimated_token_count: int
    reasoning: str


class LongContextEvaluator:
    """Evaluates input corpus bounds and decides whether to bypass RAG in favor of full context injection."""

    TOKEN_THRESHOLD_LIMIT: int = 30000  # 30k token threshold for single document stuffing

    @staticmethod
    def estimate_token_count(text: str) -> int:
        """
        Heuristic token estimator (avg ~4 characters per token in English).

        Args:
            text (str): Raw textual content to process, parse, or evaluate.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        return max(1, len(text) // 4)

    @classmethod
    def evaluate(
        cls,
        document_text: Optional[str] = None,
        is_multi_doc_corpus: bool = True,
        explicit_token_count: Optional[int] = None
    ) -> LongContextDecision:
        """
        Determines whether RAG should be bypassed.

        Bypass RAG = True ONLY if:
        1. Query targets a single standalone document (is_multi_doc_corpus = False)
        2. Document size is strictly <= 30k tokens

        Args:
            document_text (Optional[str]): Parameter for document text. (default: None)
            is_multi_doc_corpus (bool): Parameter for is multi doc corpus. (default: True)
            explicit_token_count (Optional[int]): Parameter for explicit token count. (default: None)

        Returns:
            LongContextDecision: Instance of `LongContextDecision`.
        """
        token_count = explicit_token_count or (cls.estimate_token_count(document_text) if document_text else 0)

        # Condition: Single bounded document < 30k tokens
        if not is_multi_doc_corpus and document_text and token_count <= cls.TOKEN_THRESHOLD_LIMIT:
            return LongContextDecision(
                strategy=ContextStrategy.FULL_CONTEXT_STUFFING,
                bypass_rag=True,
                estimated_token_count=token_count,
                reasoning=(
                    f"Document size ({token_count} tokens) is within the 30k-token single-doc threshold. "
                    f"Bypassing RAG preserves document coherence, table layouts, and avoids chunk boundary artifacts."
                )
            )

        return LongContextDecision(
            strategy=ContextStrategy.HYBRID_RAG_PIPELINE,
            bypass_rag=False,
            estimated_token_count=token_count,
            reasoning=(
                f"Corpus is multi-document or exceeds 30k tokens ({token_count} tokens). "
                f"Routing through Hybrid Retrieval (Dense + BM25 RRF + GraphRAG) to bound prompt cost and latency."
            )
        )


long_context_evaluator = LongContextEvaluator()
