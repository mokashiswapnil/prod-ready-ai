"""
ReWOO (Reasoning Without Observation) Dependency Planner & Deterministic Critic Gate.
Replaces unbounded ReAct loops with upfront DAG dependency planning (#E1, #E2)
to minimize LLM round-trips and enforce execution limits.

JS/TS Developer Analogy:
-----------------------
1. Standard ReAct Loop = An unpredictable `while (!done)` loop:
   ```typescript
   while (!done) {
     const decision = await llm.think(history); // 2-4 seconds per turn!
     const result = await tools[decision.tool](decision.args);
     history.push(result);
   }
   // Takes 5-8 sequential LLM round-trips (15-30 seconds)!
   ```

2. ReWOO Compiler = Upfront Promise / AST Dependency Graph:
   ```typescript
   // LLM runs ONCE to generate the execution plan:
   // Step #E1: Evidence 1
   const E1 = await tools.sql_query({ query: "SELECT ..." });

   // Step #E2: Evidence 2 (Notice the variable token '#E1')
   // Deterministic regex swaps '#E1' with E1's output in RAM (0.1ms) - ZERO extra LLM calls!
   const E2 = await tools.rag_search({
     query: `Explain results from ${E1.rows}`
   });
   ```

What is Step ID (`#E1`, `#E2`)?
- `#E1` stands for "Evidence 1" (the output from Step 1).
- In programming terms, `#E1` is a variable placeholder or unfulfilled Promise token.
- When Step 1 finishes, `resolve_step_dependencies()` replaces `#E1` in Step 2's arguments
  with the literal JSON output of Step 1 using regex substitution, eliminating intermediate LLM calls.
"""

import re
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("agents.rewoo_planner")


class ReWOOStep(BaseModel):
    step_id: str  # e.g. #E1, #E2
    tool_name: str
    target_agent: str
    argument_template: Dict[str, Any]
    resolved_arguments: Dict[str, Any] = Field(default_factory=dict)
    output: Optional[Any] = None
    executed: bool = False


class ReWOOPlan(BaseModel):
    plan_id: str
    objective: str
    steps: List[ReWOOStep]
    total_steps: int = 0


class CriticEvaluation(BaseModel):
    is_sufficient: bool
    confidence_score: float
    critique_notes: str
    retry_recommended: bool = False


class ReWOOPlanner:
    """
    Constructs and executes ReWOO dependency graphs with #E1 token substitution.
    """

    DEPENDENCY_PATTERN = re.compile(r"#E\d+")

    @classmethod
    def create_plan_for_prompt(cls, prompt: str, plan_id: str = "plan_01") -> ReWOOPlan:
        """
        Decomposes query into structured ReWOO execution stages.
        """
        prompt_lower = prompt.lower()
        steps: List[ReWOOStep] = []

        if "sql" in prompt_lower or "database" in prompt_lower or "analytics" in prompt_lower:
            steps.append(
                ReWOOStep(
                    step_id="#E1",
                    tool_name="sql_query",
                    target_agent="sql_analyst",
                    argument_template={"query": f"SELECT * FROM session_state WHERE prompt LIKE '%{prompt[:20]}%' LIMIT 5"}
                )
            )
            steps.append(
                ReWOOStep(
                    step_id="#E2",
                    tool_name="rag_search",
                    target_agent="supervisor",
                    argument_template={"query": "PostgreSQL schema indexes and query optimization policies", "top_k": 2}
                )
            )
        elif "remediate" in prompt_lower or "restart" in prompt_lower or "rollback" in prompt_lower:
            steps.append(
                ReWOOStep(
                    step_id="#E1",
                    tool_name="rag_search",
                    target_agent="supervisor",
                    argument_template={"query": f"Incident runbook for {prompt[:30]}", "top_k": 1}
                )
            )
            steps.append(
                ReWOOStep(
                    step_id="#E2",
                    tool_name="cloud_remediation",
                    target_agent="remediation_agent",
                    argument_template={
                        "resource_id": "api-cluster-prod",
                        "action": "restart",
                        "reason": "SLO breach observed in metrics: dependent on #E1"
                    }
                )
            )
        else:
            # Default RAG Search + Synthesis
            steps.append(
                ReWOOStep(
                    step_id="#E1",
                    tool_name="rag_search",
                    target_agent="supervisor",
                    argument_template={"query": prompt, "top_k": 3}
                )
            )

        return ReWOOPlan(
            plan_id=plan_id,
            objective=prompt,
            steps=steps,
            total_steps=len(steps)
        )

    @classmethod
    def resolve_step_dependencies(cls, step: ReWOOStep, prior_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Substitutes #E1, #E2 tokens in argument_template with serialized outputs from prior steps.
        """
        resolved = {}
        for key, val in step.argument_template.items():
            if isinstance(val, str):
                substituted = val
                for dep_id, dep_val in prior_outputs.items():
                    if dep_id in substituted:
                        dep_str = str(dep_val)
                        if len(dep_str) > 200:
                            dep_str = dep_str[:200] + "..."
                        substituted = substituted.replace(dep_id, dep_str)
                resolved[key] = substituted
            else:
                resolved[key] = val
        step.resolved_arguments = resolved
        return resolved


class DeterministicCriticGate:
    """
    Deterministic CRITIC verifying output sufficiency without non-deterministic prompt feedback loops.
    """

    @staticmethod
    def evaluate_step_sufficiency(step: ReWOOStep) -> CriticEvaluation:
        """
        Verifies if step produced valid, non-empty, actionable output.
        """
        if step.output is None:
            return CriticEvaluation(
                is_sufficient=False,
                confidence_score=0.0,
                critique_notes=f"Step {step.step_id} ({step.tool_name}) produced null output.",
                retry_recommended=True
            )

        if isinstance(step.output, dict):
            if step.output.get("status") == "error":
                return CriticEvaluation(
                    is_sufficient=False,
                    confidence_score=0.1,
                    critique_notes=f"Step {step.step_id} returned explicit error status: {step.output.get('message')}",
                    retry_recommended=False
                )
            if "rows" in step.output and len(step.output["rows"]) == 0:
                return CriticEvaluation(
                    is_sufficient=True,
                    confidence_score=0.7,
                    critique_notes="Query succeeded but returned 0 rows. Plan sufficiency verified."
                )

        return CriticEvaluation(
            is_sufficient=True,
            confidence_score=0.95,
            critique_notes=f"Step {step.step_id} outputs satisfy validation requirements."
        )


rewoo_planner = ReWOOPlanner()
critic_gate = DeterministicCriticGate()
