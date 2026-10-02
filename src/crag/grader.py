"""
Topic 9: Corrective RAG (CRAG) - Document Relevance Grader.

JS/TS Analogy:
    Document grading functions like a predicate validator or filter-map pass with structured schema output:
    ```typescript
    interface GradeOutput {
        isRelevant: boolean;
        confidenceScore: number;
        reasoning: string;
    }
    const grade = await llm.structuredOutput<GradeOutput>(gradeSchema, { query, document });
    ```
"""

from typing import List
from pydantic import BaseModel, Field

# [WHY WE CHOSE THIS]:
# Standard RAG blindfolds the generator by passing raw retrieved chunks directly to the prompt.
# If retrieval returns irrelevant or adversarial distractors, the LLM hallucinates or gives misleading answers.
# CRAG introduces a self-reflective grading layer before synthesis to evaluate document fidelity.


class ChunkRelevanceGrade(BaseModel):
    """Evaluation verdict scoring the factual relevance and key facts extracted from a retrieved chunk."""
    chunk_id: str
    is_relevant: bool = Field(description="True if chunk contains factual signal addressing the query")
    confidence: float = Field(description="Confidence score [0.0 - 1.0]")
    key_facts_extracted: List[str] = Field(default_factory=list, description="Noise-filtered key factual sentences")
    reasoning: str = ""


class DocumentRelevanceGrader:
    """Evaluates retrieved document quality and strips extraneous noise sentences."""

    @classmethod
    def grade_chunk(cls, query: str, chunk_id: str, text: str) -> ChunkRelevanceGrade:
        """
        Grades a single chunk for relevance against the user's intent.

        In production, executes a fast structured-output model (e.g. GPT-4o-mini or Gemini 1.5 Flash).

        Args:
            query (str): The natural language query or instruction string.
            chunk_id (str): Unique identifier for the document or chunk entity.
            text (str): Raw textual content to process, parse, or evaluate.

        Returns:
            ChunkRelevanceGrade: Instance of `ChunkRelevanceGrade`.
        """
        q_words = set(query.lower().split())
        sentences = [s.strip() for s in text.split(".") if s.strip()]

        matching_sentences = []
        for sentence in sentences:
            s_words = set(sentence.lower().split())
            if len(q_words.intersection(s_words)) >= 1:
                matching_sentences.append(sentence)

        overlap = len(matching_sentences) / max(len(sentences), 1)

        if overlap >= 0.3 or any(w in text.lower() for w in q_words if len(w) > 4):
            return ChunkRelevanceGrade(
                chunk_id=chunk_id,
                is_relevant=True,
                confidence=min(0.6 + (overlap * 0.4), 0.98),
                key_facts_extracted=matching_sentences if matching_sentences else sentences[:2],
                reasoning="Chunk contains direct semantic and lexical overlap with query requirements."
            )
        else:
            return ChunkRelevanceGrade(
                chunk_id=chunk_id,
                is_relevant=False,
                confidence=0.85,
                key_facts_extracted=[],
                reasoning="Irrelevant distractor chunk with no factual alignment to query intent."
            )


crag_grader = DocumentRelevanceGrader()
