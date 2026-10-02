"""
Topic 11: Contextual Retrieval (Anthropic Contextual Retrieval Pattern).

JS/TS Analogy:
    Prepending contextual metadata to chunks is like string template tagging and enrichment:
    ```typescript
    const contextualChunk = `[Document: ${docTitle} | Section: ${sectionName} | Context: ${situationSummary}]\n${rawChunk}`;
    ```
"""

from enum import Enum
from typing import Dict, Any, List, Optional
from pydantic import BaseModel

# [WHY WE CHOSE THIS]:
# Standard chunking slices documents indiscriminately, losing document-level context (e.g. "it grew 15%" -> which company? which quarter?).
# Prepending a 50-token contextual situation header prior to embedding and BM25 indexing dramatically
# elevates retrieval precision without requiring costly whole-document embeddings.


class ContextualChunk(BaseModel):
    """Enriched document chunk containing raw text, prepended situation header, and composite text."""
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

        Args:
            doc_title (str): Parameter for doc title.
            doc_summary (str): Parameter for doc summary.
            section_name (str): Parameter for section name. (default: 'General')
            raw_chunk (Optional[str]): Parameter for raw chunk. (default: None)
            use_llm (bool): Parameter for use llm. (default: False)

        Returns:
            str: Output string or serialized payload.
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
        """
        Enriches raw text with situational context before vector and sparse tokenization.

        Args:
            chunk_id (str): Unique identifier for the document or chunk entity.
            doc_id (str): Unique identifier for the document or chunk entity.
            tenant_id (str): Unique multi-tenant isolation identifier.
            chunk_index (int): Parameter for chunk index.
            raw_text (str): Parameter for raw text.
            doc_title (str): Parameter for doc title.
            doc_summary (str): Parameter for doc summary.
            section_name (str): Parameter for section name. (default: 'General')
            metadata (Dict[str, Any]): Arbitrary metadata dictionary associated with the payload or document. (default: None)
            use_llm (bool): Parameter for use llm. (default: False)

        Returns:
            ContextualChunk: Instance of `ContextualChunk`.
        """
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


class DocumentTypeClassifier:
    """
    Production Document Classifier: Automatically determines document genre & structure
    using multi-signal heuristics (MIME/extension, regex syntax signatures, lexical density).
    """

    LEGAL_PATTERNS = [
        r"(?i)\b(?:this agreement|by and between|in witness whereof|parties hereto|indemnification|governing law)\b",
        r"(?i)\bsection\s+\d+\.\d+\b",
        r"(?i)\b(?:non-disclosure|confidentiality|intellectual property rights|severability|force majeure)\b",
    ]

    API_SPEC_PATTERNS = [
        r"(?i)\b(?:GET|POST|PUT|DELETE|PATCH)\s+/[a-zA-Z0-9_\-\./{}]+\b",
        r"(?i)\b(?:HTTP/1\.[01]|HTTP/2|Status Code:\s*\d{3}|application/json|OpenAPI|Swagger)\b",
        r"(?i)\b(?:request parameters|response payload|curl\s+-[X|H]|Bearer\s+[A-Za-z0-9_-]+)\b",
    ]

    FAQ_PATTERNS = [
        r"(?i)(?:^|\n)\s*(?:Q:|Question\s*\d*:|FAQ|Frequently Asked Questions)",
        r"(?i)(?:^|\n)\s*(?:A:|Answer\s*\d*:)",
        r"(?i)\b(?:how do i|how can i|what is the process for|troubleshooting guide)\b",
    ]

    GLOSSARY_PATTERNS = [
        r"(?i)(?:^|\n)\s*[-*]\s*\*\*[A-Za-z0-9_\s]+\*\*:\s+",
        r"(?i)\b(?:definitions|glossary of terms|acronyms and abbreviations)\b",
    ]

    @classmethod
    def classify(
        cls,
        text: str = "",
        filename: Optional[str] = None,
        explicit_type: Optional[str] = None
    ) -> str:
        """
        Multi-tier classifier:

        1. Explicit user metadata (if specified and != 'general' or 'auto')
        2. Filename & extension signatures
        3. Lexical regex patterns on first 3,000 characters
        4. Default to 'general' (processed by Semantic Chunking)

        Args:
            text (str): Raw textual content to process, parse, or evaluate. (default: '')
            filename (Optional[str]): Parameter for filename. (default: None)
            explicit_type (Optional[str]): Parameter for explicit type. (default: None)

        Returns:
            str: Output string or serialized payload.
        """
        import re
        if explicit_type and explicit_type.strip().lower() not in ["", "general", "auto"]:
            return explicit_type.strip().lower()

        # Tier 1: Filename & Extension inspection
        if filename:
            fn_lower = filename.lower()
            if any(fn_lower.endswith(ext) for ext in [".py", ".ts", ".js", ".go", ".java", ".sql", ".proto", ".yaml", ".yml", ".json"]):
                return "api"
            if any(kw in fn_lower for kw in ["contract", "nda", "msa", "sla", "terms", "agreement", "policy"]):
                return "contract"
            if any(kw in fn_lower for kw in ["faq", "qa", "troubleshooting", "checklist"]):
                return "faq"
            if any(kw in fn_lower for kw in ["spec", "rfc", "architecture", "api", "openapi", "swagger"]):
                return "spec"

        # Tier 2: Structural regex inspection on document header/body
        sample = text[:3000] if text else ""
        if not sample:
            return "general"

        if sum(bool(re.search(pat, sample)) for pat in cls.LEGAL_PATTERNS) >= 1:
            return "contract"
        if sum(bool(re.search(pat, sample)) for pat in cls.API_SPEC_PATTERNS) >= 1:
            return "spec"
        if sum(bool(re.search(pat, sample)) for pat in cls.FAQ_PATTERNS) >= 1:
            return "faq"
        if any(re.search(pat, sample) for pat in cls.GLOSSARY_PATTERNS):
            return "glossary"

        return "general"


doc_classifier = DocumentTypeClassifier()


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
        """
        Splits document text into clean sentences.

        Args:
            text (str): Raw textual content to process, parse, or evaluate.

        Returns:
            List[str]: List of matched items, processed chunks, or evaluation results.
        """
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

        Args:
            text (str): Raw textual content to process, parse, or evaluate.
            doc_id (str): Unique identifier for the document or chunk entity.
            tenant_id (str): Unique multi-tenant isolation identifier.
            distance_threshold (float): Parameter for distance threshold. (default: 0.35)

        Returns:
            List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.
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

        Args:
            text (str): Raw textual content to process, parse, or evaluate.
            doc_id (str): Unique identifier for the document or chunk entity.
            tenant_id (str): Unique multi-tenant isolation identifier.
            parent_size_tokens (int): Parameter for parent size tokens. (default: 512)
            leaf_size_tokens (int): Parameter for leaf size tokens. (default: 128)

        Returns:
            List[ParentChildChunk]: List of matched items, processed chunks, or evaluation results.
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

        Args:
            text (str): Raw textual content to process, parse, or evaluate.
            doc_id (str): Unique identifier for the document or chunk entity.
            tenant_id (str): Unique multi-tenant isolation identifier.
            k (int): Maximum number of candidate records or items to retrieve. (default: 2)

        Returns:
            List[SentenceWindowChunk]: List of matched items, processed chunks, or evaluation results.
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

    @classmethod
    def select_strategy(
        cls,
        doc_type: str = "general",
        text: str = "",
        filename: Optional[str] = None
    ) -> str:
        """
        Decision Gate: Automatically determines whether to use Parent-Child,

        Sentence-Window, or Semantic Chunking based on document structure & genre:
        1. PARENT_CHILD: Structured technical specs, legal contracts, API docs, regulatory compliance, RFCs.
        2. SENTENCE_WINDOW: FAQ knowledge bases, tabular definitions, glossaries, troubleshooting checklists.
        3. SEMANTIC: Narrative articles, blogs, transcripts, post-mortems, general documentation.

        Args:
            doc_type (str): Parameter for doc type. (default: 'general')
            text (str): Raw textual content to process, parse, or evaluate. (default: '')
            filename (Optional[str]): Parameter for filename. (default: None)

        Returns:
            str: Output string or serialized payload.
        """
        # If doc_type is general/auto, infer from filename or content
        if not doc_type or doc_type.lower() in ["general", "auto"]:
            doc_type = DocumentTypeClassifier.classify(text=text, filename=filename, explicit_type=doc_type)

        doc_type_lower = (doc_type or "").lower()
        if any(t in doc_type_lower for t in ["spec", "contract", "legal", "api", "architecture", "rfc", "policy", "code"]):
            return "PARENT_CHILD"
        if any(t in doc_type_lower for t in ["faq", "qa", "glossary", "troubleshooting", "checklist"]):
            return "SENTENCE_WINDOW"
        return "SEMANTIC"

    @classmethod
    def chunk_document(
        cls,
        text: str,
        doc_id: str,
        tenant_id: str,
        doc_type: str = "general",
        strategy: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Unified dispatch: routes the document through the designated or automatically selected chunking strategy.

        Args:
            text (str): Raw textual content to process, parse, or evaluate.
            doc_id (str): Unique identifier for the document or chunk entity.
            tenant_id (str): Unique multi-tenant isolation identifier.
            doc_type (str): Parameter for doc type. (default: 'general')
            strategy (Optional[str]): Parameter for strategy. (default: None)

        Returns:
            List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.
        """
        selected = strategy or cls.select_strategy(doc_type=doc_type, text=text)
        if selected == "PARENT_CHILD":
            pc_chunks = cls.parent_child_chunking(text, doc_id, tenant_id)
            return [
                {
                    "chunk_id": c.leaf_id,
                    "doc_id": c.doc_id,
                    "tenant_id": c.tenant_id,
                    "strategy": "PARENT_CHILD",
                    "text": c.leaf_text,
                    "parent_context": c.parent_text,
                    "metadata": c.metadata
                }
                for c in pc_chunks
            ]
        elif selected == "SENTENCE_WINDOW":
            win_chunks = cls.sentence_window_chunking(text, doc_id, tenant_id)
            return [
                {
                    "chunk_id": c.window_id,
                    "doc_id": c.doc_id,
                    "tenant_id": c.tenant_id,
                    "strategy": "SENTENCE_WINDOW",
                    "text": c.center_sentence,
                    "surrounding_context": c.surrounding_window_text,
                    "metadata": {"position_idx": c.position_idx}
                }
                for c in win_chunks
            ]
        else:
            return cls.semantic_chunking(text, doc_id, tenant_id)


chunking_engine = MultiStrategyChunkingEngine()

