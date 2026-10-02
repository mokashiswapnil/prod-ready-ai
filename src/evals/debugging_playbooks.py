"""
Topic 23: Production Debugging Playbooks & Evaluation Bias Neutralizers.

JS/TS Analogy:
    Think of these playbooks as architectural runbooks and diagnostic middleware:
    ```typescript
    // Diagnosing eval degradation patterns and applying automated mitigations
    const normalizedScore = applyLengthPenalty(rawJudgeScore, responseLength);
    const debiasedScore = runSwapTest(candidateA, candidateB);
    ```
"""

from typing import Dict, Any, Tuple, List
from pydantic import BaseModel

# [WHY WE CHOSE THIS]:
# GenAI architectures encounter unique failure modes that traditional APM tools miss.
# Embedding these diagnostic playbooks directly in the codebase ensures engineering teams can
# systematically identify and remediate accuracy regressions, prompt over-constraint, and LLM-judge biases.


class DebuggingPlaybookRegistry:
    """
    Production Diagnostic Runbooks for GenAI Engineers.
    """

    # -------------------------------------------------------------------------
    # PLAYBOOK 1: RESOLVING "FAITHFULNESS UP, RELEVANCY DOWN"
    # -------------------------------------------------------------------------
    """
    Symptom:
        Faithfulness metric rises to 0.98, but Answer Relevancy drops to 0.70.
    Root Cause:
        "Over-Constrained Prompt Syndrome". The system prompt contains too many defensive
        negative rules (e.g., "Do NOT assume anything", "Refuse unless 100% explicit",
        "Say 'I don't know' if any detail is ambiguous"). The LLM produces completely faithful
        yet evasive, unhelpful responses that fail to address the user's practical question.
    Remediation Steps:
        1. Replace rigid negative constraints with explicit Positive Guidance few-shots.
        2. Soften refusal criteria to allow reasonable inferences when explicitly grounded.
        3. Introduce hybrid generation modes: (Strict Extraction Mode vs. Guided Synthesis Mode).
    """
    @staticmethod
    def remediate_overconstrained_prompt(system_prompt: str) -> str:
        """
        Removes aggressive refusal patterns and injects helpful grounded synthesis instructions.

        Args:
            system_prompt (str): Parameter for system prompt.

        Returns:
            str: Output string or serialized payload.
        """
        relaxed = system_prompt.replace(
            "Refuse to answer unless the document explicitly states the exact string",
            "Synthesize an answer using the grounded facts provided, clearly citing the source passages"
        )
        return relaxed

    # -------------------------------------------------------------------------
    # PLAYBOOK 2: DIAGNOSING "HIGH FAITHFULNESS BUT WRONG ANSWER"
    # -------------------------------------------------------------------------
    """
    Symptom:
        Eval metrics show 0.96 Faithfulness, yet the user reports an incorrect answer in production.
    Root Cause:
        "Premise Mismatch / Outdated Document". The LLM faithfully summarized the retrieved context,
        but the retrieved document itself was obsolete (e.g. 2022 Pricing vs 2026 Pricing).
    Remediation Steps:
        1. Enable Recency Timestamp Decay in Hybrid RRF search:
           Score_decayed = RRF_Score * exp(-lambda * (t_now - doc_created_at))
        2. Set dynamic TTL filters in Qdrant payload queries.
        3. Enforce dual-version deduplication during Kafka batch ingestion.
    """
    @staticmethod
    def apply_recency_decay(base_score: float, age_in_days: float, decay_rate: float = 0.005) -> float:
        """
        Applies exponential recency decay to search scores: Score_decayed = Score * exp(-decay_rate * days).

        Prevents obsolete documents from outranking newer versions in time-sensitive RAG domains.

        Args:
            base_score (float): Parameter for base score.
            age_in_days (float): Parameter for age in days.
            decay_rate (float): Parameter for decay rate. (default: 0.005)

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        import math
        return base_score * math.exp(-decay_rate * age_in_days)

    # -------------------------------------------------------------------------
    # PLAYBOOK 3: NEUTRALIZING LLM-JUDGE VERBOSITY & POSITION BIASES
    # -------------------------------------------------------------------------
    """
    Symptom:
        LLM-as-a-Judge evaluations consistently favor longer answers (Verbosity Bias) or whichever
        model is presented first in pairwise comparisons (Position Bias).
    Remediation Steps:
        1. Swap Test (Pairwise Debias): Evaluate (Model A vs Model B) AND (Model B vs Model A).
           If judgment flips, discard score as ambiguous.
        2. Length Normalization: Penalize verbose responses that don't add net factual entropy.
    """
    @classmethod
    def execute_swap_test(
        cls,
        eval_fn,
        query: str,
        response_a: str,
        response_b: str
    ) -> Tuple[str, bool]:
        """
        Executes symmetric swap test to neutralize LLM judge position bias.

        Returns (winning_model, is_consistent).

        Args:
            eval_fn (Any): Parameter for eval fn.
            query (str): The natural language query or instruction string.
            response_a (str): Parameter for response a.
            response_b (str): Parameter for response b.

        Returns:
            Tuple[str, bool]: True if the execute swap test operation succeeded/evaluated positive, False otherwise.
        """
        # Run comparison in order (A, B)
        winner_order_1 = eval_fn(query, first=response_a, second=response_b)
        # Run comparison in swapped order (B, A)
        winner_order_2 = eval_fn(query, first=response_b, second=response_a)

        # Check consistency
        if winner_order_1 == "first" and winner_order_2 == "second":
            return "A", True
        elif winner_order_1 == "second" and winner_order_2 == "first":
            return "B", True
        else:
            # Position bias detected (e.g., both times picked 'first')
            return "TIE_OR_BIASED", False


playbook_registry = DebuggingPlaybookRegistry()
