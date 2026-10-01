"""
Topic 11: Contextual Retrieval (Anthropic Contextual Retrieval Pattern).

JS/TS Analogy:
    Prepending contextual metadata to chunks is like string template tagging and enrichment:
    ```typescript
    const contextualChunk = `[Document: ${docTitle} | Section: ${sectionName} | Context: ${situationSummary}]\n${rawChunk}`;
    ```
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel

# [WHY WE CHOSE THIS]:
# Standard chunking slices documents indiscriminately, losing document-level context (e.g. "it grew 15%" -> which company? which quarter?).
# Prepending a 50-token contextual situation header prior to embedding and BM25 indexing dramatically
# elevates retrieval precision without requiring costly whole-document embeddings.


class ContextualChunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    chunk_index: int
    raw_text: str
    contextual_header: str
    full_searchable_text: str
    metadata: Dict[str, Any] = {}


from src.core.llm import llm_service


class ContextualRetrievalProcessor:
    """Generates situation headers and constructs contextual chunks for indexing."""

    @staticmethod
    def generate_situation_header(
        doc_title: str,
        doc_summary: str,
        section_name: str = "General",
        raw_chunk: Optional[str] = None,
        use_llm: bool = False
    ) -> str:
        """
        Creates a concise ~50 token header embedding the document's broader narrative.
        Executes Anthropic Contextual Retrieval pattern via LLM when requested or available,
        with deterministic template fallback.
        """
        if use_llm and raw_chunk:
            prompt = (
                f"<document>\nTitle: {doc_title}\nSummary: {doc_summary}\n</document>\n\n"
                f"Here is the chunk we want to situate within the whole document:\n"
                f"<chunk>\n{raw_chunk}\n</chunk>\n\n"
                f"Please give a short, concise contextual description of 1-2 sentences situated in this document."
            )
            llm_header = llm_service.generate(
                prompt=prompt,
                system_instruction="You are an expert at situating text chunks in whole document context.",
                max_tokens=60
            )
            if llm_header and len(llm_header.strip()) > 10:
                return f"[Document: {doc_title} | Section: {section_name} | Context: {llm_header.strip()}]"

        header = f"[Document: {doc_title} | Context: {doc_summary} | Section: {section_name}]"
        return header

    @classmethod
    def enrich_chunk(
        cls,
        chunk_id: str,
        doc_id: str,
        tenant_id: str,
        chunk_index: int,
        raw_text: str,
        doc_title: str,
        doc_summary: str,
        section_name: str = "General",
        metadata: Dict[str, Any] = None,
        use_llm: bool = False
    ) -> ContextualChunk:
        """Enriches raw text with situational context before vector and sparse tokenization."""
        header = cls.generate_situation_header(
            doc_title=doc_title,
            doc_summary=doc_summary,
            section_name=section_name,
            raw_chunk=raw_text,
            use_llm=use_llm
        )
        full_text = f"{header}\n{raw_text}"
        return ContextualChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            tenant_id=tenant_id,
            chunk_index=chunk_index,
            raw_text=raw_text,
            contextual_header=header,
            full_searchable_text=full_text,
            metadata=metadata or {}
        )


# =============================================================================
# STEP 5: MULTI-STRATEGY CHUNKING ENGINES
# [WHY CHOSEN]: Decouple the "search unit" (small, precise vector) from the
# "context unit" (large, coherent parent chunk) to eliminate semantic boundary cuts.
# =============================================================================

class ParentChildChunk(BaseModel):
    """
    Leaf vector (128 tokens) mapped to parent context block (512 tokens).
    JS/TS Analogy: Nested relationship `{ leafId: string, parentId: string, parentContext: string }`
    """
    leaf_id: str
    parent_id: str
    doc_id: str
    tenant_id: str
    leaf_text: str
    parent_text: str
    metadata: Dict[str, Any] = {}


class SentenceWindowChunk(BaseModel):
    """
    Single-sentence vector with sliding positional window (+/- k sentences).
    JS/TS Analogy: Array sliding window `sentences.slice(Math.max(0, i-k), i+k+1).join(' ')`
    """
    window_id: str
    center_sentence: str
    surrounding_window_text: str
    doc_id: str
    tenant_id: str
    position_idx: int


class MultiStrategyChunkingEngine:
    """
    Implements 4 concrete chunking paradigms:
    1. Semantic Chunking (cosine distance threshold between consecutive sentences)
    2. Parent-Child / Hierarchical Chunking (128-token leaf mapped to 512-token parent)
    3. Sentence-Window Retrieval (single-sentence vectors with sliding positional window +/- k)
    4. Contextual Retrieval (prepend 50-token situational summary headers)
    """

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Splits document text into clean sentences."""
        import re
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
        return sentences

    @classmethod
    def semantic_chunking(
        cls,
        text: str,
        doc_id: str,
        tenant_id: str,
        distance_threshold: float = 0.35
    ) -> List[Dict[str, Any]]:
        """
        1. Semantic Chunking:
        Computes cosine distance between consecutive sentences. When distance exceeds
        threshold, creates a chunk boundary, preserving thematic coherence.
        """
        import hashlib
        import numpy as np
        sentences = cls._split_sentences(text)
        if not sentences:
            return []

        from src.core.embeddings import embedding_service
        embs = [np.array(embedding_service.get_embedding(s)) for s in sentences]

        chunks: List[Dict[str, Any]] = []
        current_chunk_sentences = [sentences[0]]

        for i in range(1, len(sentences)):
            cosine_sim = float(np.dot(embs[i - 1], embs[i]))
            cosine_dist = 1.0 - cosine_sim

            if cosine_dist > distance_threshold:
                # Semantic boundary cut
                chunk_text = " ".join(current_chunk_sentences)
                chunks.append({
                    "chunk_id": f"{doc_id}_sem_{len(chunks)}",
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "strategy": "SEMANTIC_CHUNKING",
                    "text": chunk_text,
                    "sentence_count": len(current_chunk_sentences)
                })
                current_chunk_sentences = [sentences[i]]
            else:
                current_chunk_sentences.append(sentences[i])

        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunks.append({
                "chunk_id": f"{doc_id}_sem_{len(chunks)}",
                "doc_id": doc_id,
                "tenant_id": tenant_id,
                "strategy": "SEMANTIC_CHUNKING",
                "text": chunk_text,
                "sentence_count": len(current_chunk_sentences)
            })

        return chunks

    @classmethod
    def parent_child_chunking(
        cls,
        text: str,
        doc_id: str,
        tenant_id: str,
        parent_size_tokens: int = 512,
        leaf_size_tokens: int = 128
    ) -> List[ParentChildChunk]:
        """
        2. Parent-Child / Hierarchical Chunking:
        Generates 128-token leaf vectors mapped to 512-token parent context blocks.
        The search targets the leaf vector; generation receives the parent block.
        """
        words = text.split()
        parent_words = parent_size_tokens
        leaf_words = leaf_size_tokens

        results: List[ParentChildChunk] = []

        # Divide into parent blocks
        for p_idx, p_start in enumerate(range(0, len(words), parent_words)):
            parent_text = " ".join(words[p_start:p_start + parent_words])
            parent_id = f"{doc_id}_parent_{p_idx}"

            # Divide parent into leaf chunks
            p_slice = words[p_start:p_start + parent_words]
            for l_idx, l_start in enumerate(range(0, len(p_slice), leaf_words)):
                leaf_text = " ".join(p_slice[l_start:l_start + leaf_words])
                leaf_id = f"{parent_id}_leaf_{l_idx}"
                results.append(ParentChildChunk(
                    leaf_id=leaf_id,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    tenant_id=tenant_id,
                    leaf_text=leaf_text,
                    parent_text=parent_text,
                    metadata={"parent_id": parent_id, "leaf_index": l_idx}
                ))

        return results

    @classmethod
    def sentence_window_chunking(
        cls,
        text: str,
        doc_id: str,
        tenant_id: str,
        k: int = 2
    ) -> List[SentenceWindowChunk]:
        """
        3. Sentence-Window Retrieval:
        Single-sentence vectors with sliding positional window +/- k surrounding sentences.
        Retrieval searches the center sentence; prompt injection receives the surrounding context.
        """
        sentences = cls._split_sentences(text)
        results: List[SentenceWindowChunk] = []

        for idx, sentence in enumerate(sentences):
            start = max(0, idx - k)
            end = min(len(sentences), idx + k + 1)
            window_text = " ".join(sentences[start:end])

            results.append(SentenceWindowChunk(
                window_id=f"{doc_id}_win_{idx}",
                center_sentence=sentence,
                surrounding_window_text=window_text,
                doc_id=doc_id,
                tenant_id=tenant_id,
                position_idx=idx
            ))

        return results


chunking_engine = MultiStrategyChunkingEngine()

