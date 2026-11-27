"""
High-Stakes Multi-Candidate Consensus & Majority Vote Engine.
Provides majority-voting and confidence-weighted self-consistency for
critical decision nodes (SQL generation, destructive routing, remediation plans).
"""

import logging
from collections import Counter
from typing import Any, Callable, Coroutine, Dict, List, Optional, TypeVar
from pydantic import BaseModel, Field

from gateway.router import llm_gateway

logger = logging.getLogger("gateway.consensus")

T = TypeVar("T")


class ConsensusResult(BaseModel):
    consensus_value: str
    agreement_ratio: float
    total_candidates: int
    candidate_distribution: Dict[str, int]
    is_unanimous: bool
    confidence_passed: bool
    fallback_invoked: bool = False


class ConsensusFailureException(Exception):
    """Raised when consensus agreement ratio falls below the required threshold."""
    def __init__(self, message: str, distribution: Dict[str, int], threshold: float):
        super().__init__(message)
        self.distribution = distribution
        self.threshold = threshold


class HighStakesConsensusEngine:
    """Evaluates self-consistency across multiple sampled generations."""

    @classmethod
    async def majority_vote(
        cls,
        candidates: List[str],
        agreement_threshold: float = 0.60
    ) -> ConsensusResult:
        """
        Computes majority vote among candidate strings.
        Normalizes whitespace and casing for canonical comparison.
        """
        if not candidates:
            raise ValueError("Candidates list cannot be empty for consensus voting.")

        normalized_map: Dict[str, str] = {}
        normalized_counts: Counter = Counter()

        for cand in candidates:
            norm = cand.strip().lower()
            normalized_counts[norm] += 1
            if norm not in normalized_map:
                normalized_map[norm] = cand.strip()

        most_common_norm, top_count = normalized_counts.most_common(1)[0]
        total = len(candidates)
        ratio = top_count / total
        is_unanimous = top_count == total
        passed = ratio >= agreement_threshold

        result = ConsensusResult(
            consensus_value=normalized_map[most_common_norm],
            agreement_ratio=round(ratio, 4),
            total_candidates=total,
            candidate_distribution=dict(normalized_counts),
            is_unanimous=is_unanimous,
            confidence_passed=passed,
            fallback_invoked=False
        )

        if not passed:
            logger.warning(
                f"[CONSENSUS LOW CONFIDENCE] Top candidate has {ratio*100:.1f}% agreement "
                f"(threshold: {agreement_threshold*100:.1f}%). Distribution: {dict(normalized_counts)}"
            )

        return result

    @classmethod
    async def sample_and_vote(
        cls,
        prompt: str,
        n_samples: int = 3,
        agreement_threshold: float = 0.60,
        tenant_id: str = "default",
        force_frontier_on_tie: bool = True
    ) -> ConsensusResult:
        """
        Generates N candidate outputs, performs majority voting, and optionally falls back
        to a frontier reasoning model if consensus confidence is weak.
        """
        messages = [
            {"role": "system", "content": "You are a deterministic logic node. Return concise, canonical output."},
            {"role": "user", "content": prompt}
        ]

        candidates = []
        for i in range(n_samples):
            # Vary temperature slightly for diverse self-consistency sampling
            temp = 0.2 + (i * 0.15)
            res = await llm_gateway.generate(
                messages=messages,
                temperature=temp,
                tenant_id=tenant_id
            )
            candidates.append(res.get("content", ""))

        vote_res = await cls.majority_vote(candidates, agreement_threshold=agreement_threshold)

        # If confidence failed and frontier fallback is enabled, resolve tie-break via frontier model
        if not vote_res.confidence_passed and force_frontier_on_tie:
            logger.info("Consensus below threshold. Resolving via frontier model fallback.")
            frontier_res = await llm_gateway.generate(
                messages=messages,
                temperature=0.0,
                force_frontier=True,
                tenant_id=tenant_id
            )
            frontier_val = frontier_res.get("content", "").strip()
            return ConsensusResult(
                consensus_value=frontier_val,
                agreement_ratio=1.0,
                total_candidates=n_samples,
                candidate_distribution={"frontier_override": 1},
                is_unanimous=False,
                confidence_passed=True,
                fallback_invoked=True
            )

        return vote_res


consensus_engine = HighStakesConsensusEngine()
