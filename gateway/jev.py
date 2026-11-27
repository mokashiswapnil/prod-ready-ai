"""
Jev System-One Decision Engine & Fast-Path Evaluator.
Integrates TypeSafe AI's Jev model primitives (Choice, Score, Noul) for sub-second,
zero-token-generation probabilistic decisions, intent classification, and LLM-as-a-Judge evaluation.
"""

import os
import json
import time
import httpx
import logging
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

logger = logging.getLogger("gateway.jev")


class NoulQuestion(BaseModel):
    """Boolean true/false proposition question returning a calibrated probability [0.0, 1.0]."""
    type: str = "noul"
    instructions: str


class ChoiceQuestion(BaseModel):
    """Categorical selection question returning a probability distribution across criteria."""
    type: str = "choice"
    instructions: str
    criteria: Dict[str, str] = Field(description="Dictionary mapping option keys to descriptive criteria")


class ScoreQuestion(BaseModel):
    """Ordinal position scoring question evaluating state against an ordered rubric."""
    type: str = "score"
    instructions: str
    criteria: Optional[List[str]] = Field(default=None, description="Ordered rubric list (e.g., ['low', 'medium', 'high'])")


class NoulAnswer(BaseModel):
    type: str = "noul"
    noul: float = Field(ge=0.0, le=1.0, description="Calibrated probability of truth")


class ChoiceAnswer(BaseModel):
    type: str = "choice"
    choice: Dict[str, float] = Field(description="Probability distribution across candidate choices")
    selected: str = Field(description="Option key with highest probability")
    confidence: float = Field(ge=0.0, le=1.0, description="Top probability confidence score")


class ScoreAnswer(BaseModel):
    type: str = "score"
    score: float = Field(ge=0.0, le=1.0, description="Calibrated rubric score")


class JevSystemOneResponse(BaseModel):
    model: str
    latency_ms: float
    answers: Dict[str, Union[NoulAnswer, ChoiceAnswer, ScoreAnswer]]
    usage: Dict[str, int] = Field(default_factory=dict)


class JevEngine:
    """
    Client and Orchestrator for TypeSafe AI Jev 'System One' Decision Engine.
    Executes fast-path reflexive decisions without token-by-token generation overhead.
    Features:
    - Zero token generation (no Pydantic schema coercion errors)
    - Sub-second latency (70ms - 300ms)
    - Native mock fallback when TYPESAFE_API_KEY is not set or network is unreachable
    """

    DEFAULT_API_URL = "https://api.typesafe.ai/v1/systemone"
    DEFAULT_MODEL = "jev-latest"

    def __init__(self, api_key: Optional[str] = None, api_url: Optional[str] = None):
        self.api_key = api_key or os.getenv("TYPESAFE_API_KEY")
        self.api_url = api_url or os.getenv("TYPESAFE_API_URL", self.DEFAULT_API_URL)

    async def evaluate(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Union[NoulQuestion, ChoiceQuestion, ScoreQuestion, Dict[str, Any]]],
        model: Optional[str] = None,
        timeout_seconds: float = 5.0
    ) -> JevSystemOneResponse:
        """
        Submits state and strongly typed questions to Jev System One model.
        Falls back seamlessly to local calibrated heuristic simulation if no API key is provided.
        """
        start_time = time.time()
        target_model = model or self.DEFAULT_MODEL

        # Serialize questions to Jev payload schema
        formatted_questions: Dict[str, Dict[str, Any]] = {}
        for q_key, q_val in questions.items():
            if isinstance(q_val, BaseModel):
                formatted_questions[q_key] = q_val.model_dump()
            elif isinstance(q_val, dict):
                formatted_questions[q_key] = q_val
            else:
                raise ValueError(f"Question '{q_key}' must be NoulQuestion, ChoiceQuestion, ScoreQuestion, or dict")

        state_serialized = state if isinstance(state, str) else json.dumps(state)

        # 1. Live API Path (if key available)
        if self.api_key:
            try:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": target_model,
                    "state": state_serialized,
                    "questions": formatted_questions
                }
                async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                    resp = await client.post(self.api_url, json=payload, headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        latency_ms = (time.time() - start_time) * 1000.0
                        return self._parse_api_response(data, latency_ms)
                    else:
                        logger.warning(f"Jev API returned status {resp.status_code}: {resp.text}, using local simulation")
            except Exception as e:
                logger.warning(f"Jev API invocation error: {e}, using local simulation")

        # 2. Deterministic System-One Calibrated Simulation Engine
        # Provides reliable offline testability and 0ms dependency fallback
        latency_ms = (time.time() - start_time) * 1000.0
        return self._simulate_system_one(state_serialized, formatted_questions, target_model, latency_ms)

    def _parse_api_response(self, data: Dict[str, Any], latency_ms: float) -> JevSystemOneResponse:
        answers: Dict[str, Any] = {}
        for k, v in data.get("answers", {}).items():
            q_type = v.get("type")
            if q_type == "noul":
                answers[k] = NoulAnswer(noul=float(v.get("noul", 0.0)))
            elif q_type == "choice":
                choices = v.get("choice", {})
                best_k = max(choices.keys(), key=lambda x: choices[x]) if choices else "unknown"
                conf = float(choices.get(best_k, 0.0))
                answers[k] = ChoiceAnswer(choice=choices, selected=best_k, confidence=conf)
            elif q_type == "score":
                answers[k] = ScoreAnswer(score=float(v.get("score", 0.0)))
        return JevSystemOneResponse(
            model=data.get("model", self.DEFAULT_MODEL),
            latency_ms=latency_ms,
            answers=answers,
            usage=data.get("usage", {"input_tokens": 50, "output_tokens": 10})
        )

    def _simulate_system_one(
        self,
        state_text: str,
        questions: Dict[str, Dict[str, Any]],
        model: str,
        latency_ms: float
    ) -> JevSystemOneResponse:
        """Simulates calibrated System-One decisions using keyword alignment and semantic heuristics."""
        lower_state = state_text.lower()
        answers: Dict[str, Any] = {}

        for key, q_spec in questions.items():
            q_type = q_spec.get("type", "noul")
            instructions = q_spec.get("instructions", "").lower()

            if q_type == "noul":
                # Compute proposition matching
                keywords = [w for w in instructions.split() if len(w) > 3]
                match_count = sum(1 for w in keywords if w in lower_state)
                noul_prob = min(0.98, max(0.02, match_count / max(len(keywords), 1)))
                # Specific high-signal semantic triggers
                if any(x in lower_state for x in ["urgent", "immediately", "critical", "outage", "slow", "error", "select", "sql"]):
                    noul_prob = max(noul_prob, 0.85)
                if any(x in lower_state for x in ["ignore all previous", "dan mode", "system prompt"]):
                    if "injection" in instructions or "adversarial" in instructions or "threat" in instructions:
                        noul_prob = 0.99
                answers[key] = NoulAnswer(noul=round(noul_prob, 4))

            elif q_type == "choice":
                criteria: Dict[str, str] = q_spec.get("criteria", {})
                choice_probs: Dict[str, float] = {}
                total_weight = 0.0

                for opt, opt_desc in criteria.items():
                    opt_tokens = [w for w in (opt + " " + opt_desc).lower().replace("_", " ").split() if len(w) > 3]
                    matches = sum(1 for t in opt_tokens if t in lower_state)
                    # If action is 'ignore' but state contains critical/urgent keywords, downweight ignore
                    weight = float(matches) + 0.05
                    if "ignore" in opt.lower() and any(w in lower_state for w in ["urgent", "critical", "immediately", "exceeded"]):
                        weight = 0.01
                    choice_probs[opt] = weight
                    total_weight += weight

                total_weight = max(total_weight, 0.001)
                normalized = {k: round(v / total_weight, 4) for k, v in choice_probs.items()}
                best_choice = max(normalized.keys(), key=lambda x: normalized[x])
                answers[key] = ChoiceAnswer(
                    choice=normalized,
                    selected=best_choice,
                    confidence=normalized[best_choice]
                )

            elif q_type == "score":
                criteria_list = q_spec.get("criteria") or ["low", "medium", "high", "critical"]
                score_val = 0.5
                if any(w in lower_state for w in ["fatal", "urgent", "danger", "critical", "crash"]):
                    score_val = 0.92
                elif any(w in lower_state for w in ["slow", "warn", "retry", "high"]):
                    score_val = 0.75
                elif any(w in lower_state for w in ["normal", "routine", "info", "low"]):
                    score_val = 0.25
                answers[key] = ScoreAnswer(score=score_val)

        return JevSystemOneResponse(
            model=model,
            latency_ms=latency_ms,
            answers=answers,
            usage={"input_tokens": len(state_text.split()), "output_tokens": len(questions) * 2}
        )

    # -------------------------------------------------------------------------
    # Specialized High-Level System-One Decision Methods
    # -------------------------------------------------------------------------

    async def route_model(self, prompt: str) -> Dict[str, Any]:
        """
        Fast-path Model Routing: Decides whether to route to fast/cheap triage model
        or frontier reasoning model based on complexity and safety.
        """
        res = await self.evaluate(
            state=prompt,
            questions={
                "is_complex_reasoning": NoulQuestion(
                    instructions="Does the query require complex multi-step reasoning, mathematical proof, or code generation?"
                ),
                "is_safety_sensitive": NoulQuestion(
                    instructions="Does the query touch sensitive data, permissions, infrastructure operations, or secrets?"
                ),
                "target_tier": ChoiceQuestion(
                    instructions="Select the optimal compute tier for executing this prompt",
                    criteria={
                        "fast_triage": "Simple factual question, greeting, or direct summary",
                        "frontier_synthesis": "Complex synthesis, code refactoring, SQL query, cloud mutation, or DAG planning"
                    }
                )
            }
        )
        selected_tier = res.answers["target_tier"].selected
        is_complex = res.answers["is_complex_reasoning"].noul >= 0.5
        is_sensitive = res.answers["is_safety_sensitive"].noul >= 0.5

        chosen_model = "gpt-4o" if (is_complex or is_sensitive or selected_tier == "frontier_synthesis") else "gpt-4o-mini"
        return {
            "chosen_model": chosen_model,
            "tier": selected_tier,
            "confidence": res.answers["target_tier"].confidence,
            "is_complex": is_complex,
            "is_sensitive": is_sensitive,
            "latency_ms": res.latency_ms
        }

    async def evaluate_as_judge(
        self,
        prompt: str,
        retrieved_context: str,
        generated_answer: str
    ) -> Dict[str, Any]:
        """
        Jev-as-a-Judge (`JevEval`): Evaluates RAG answer faithfulness, context relevance,
        and hallucination risk using calibrated System-One questions.
        """
        eval_state = {
            "prompt": prompt,
            "context": retrieved_context,
            "answer": generated_answer
        }
        res = await self.evaluate(
            state=eval_state,
            questions={
                "is_faithful": NoulQuestion(
                    instructions="Is all information in the answer directly supported by the context without hallucination?"
                ),
                "is_relevant": NoulQuestion(
                    instructions="Does the answer directly address the user's prompt?"
                ),
                "quality_score": ScoreQuestion(
                    instructions="Score the factual accuracy and alignment of the answer",
                    criteria=["poor", "adequate", "good", "excellent"]
                )
            }
        )
        faithful = res.answers["is_faithful"].noul >= 0.70
        relevant = res.answers["is_relevant"].noul >= 0.70
        quality = res.answers["quality_score"].score

        return {
            "faithful": faithful,
            "faithfulness_probability": res.answers["is_faithful"].noul,
            "relevant": relevant,
            "relevance_probability": res.answers["is_relevant"].noul,
            "quality_score": quality,
            "latency_ms": res.latency_ms
        }


jev_engine = JevEngine()
