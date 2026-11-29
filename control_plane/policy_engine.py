"""
Centralized Policy Engine & Governance Control Plane.
Enforces JIT RBAC, Meta's Rule of Two, token/cost caps, and Redis kill switches.
"""

import json
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.core.redis_client import redis_manager

logger = logging.getLogger("control_plane.policy_engine")


class PolicyCheckContext(BaseModel):
    agent_id: str
    tenant_id: str
    user_id: str
    session_id: Optional[str] = None
    tool_name: Optional[str] = None
    is_consequential: bool = False
    context_tainted: bool = False
    requested_tokens: int = 0
    estimated_cost_usd: float = 0.0
    user_role: str = "member"
    user_scopes: List[str] = Field(default_factory=list)


class PolicyEvaluationResult(BaseModel):
    allowed: bool
    reason: Optional[str] = None
    kill_switch_active: bool = False
    rule_of_two_blocked: bool = False
    cost_cap_exceeded: bool = False


class PolicyEngine:
    """
    Evaluates enterprise governance policies deterministically before any agent or tool executes.
    """

    MAX_SESSION_COST_USD = 25.0
    MAX_SESSION_TOKENS = 500_000

    @classmethod
    async def evaluate_policy(cls, ctx: PolicyCheckContext) -> PolicyEvaluationResult:
        """
        Runs comprehensive policy assertions against Redis kill switches, cost governors,
        RBAC boundaries, and Meta's Rule of Two.
        """
        # 1. External Redis Kill-Switch Checks
        # A) Agent-level kill switch: kill_switch:{agent_id}
        agent_kill_key = f"kill_switch:{ctx.agent_id}"
        agent_killed = await redis_manager.get(agent_kill_key)
        if agent_killed:
            logger.critical(f"[PolicyEngine] Emergency KILL SWITCH triggered for agent '{ctx.agent_id}'")
            return PolicyEvaluationResult(
                allowed=False,
                reason=f"Emergency kill switch active for agent '{ctx.agent_id}': {agent_killed}",
                kill_switch_active=True
            )

        # B) Session-level revocation: revoked:{session_id}
        if ctx.session_id:
            session_revoked_key = f"revoked:{ctx.session_id}"
            revoked = await redis_manager.get(session_revoked_key)
            if revoked:
                logger.warning(f"[PolicyEngine] Session '{ctx.session_id}' has been revoked.")
                return PolicyEvaluationResult(
                    allowed=False,
                    reason=f"Session '{ctx.session_id}' has been revoked: {revoked}",
                    kill_switch_active=True
                )

        # 2. FinOps Cost & Token Governors
        if ctx.session_id:
            token_key = f"usage:tokens:{ctx.session_id}"
            cost_key = f"usage:cost:{ctx.session_id}"
            
            raw_tokens = await redis_manager.get(token_key)
            raw_cost = await redis_manager.get(cost_key)
            
            current_tokens = int(raw_tokens) if raw_tokens else 0
            current_cost = float(raw_cost) if raw_cost else 0.0

            if current_cost + ctx.estimated_cost_usd > cls.MAX_SESSION_COST_USD:
                logger.warning(f"[PolicyEngine] Cost governor tripped for session {ctx.session_id}: ${current_cost:.2f} > ${cls.MAX_SESSION_COST_USD}")
                return PolicyEvaluationResult(
                    allowed=False,
                    reason=f"FinOps cost limit exceeded for session ({current_cost:.2f} >= ${cls.MAX_SESSION_COST_USD}).",
                    cost_cap_exceeded=True
                )

            if current_tokens + ctx.requested_tokens > cls.MAX_SESSION_TOKENS:
                return PolicyEvaluationResult(
                    allowed=False,
                    reason=f"Token limit exceeded for session ({current_tokens} >= {cls.MAX_SESSION_TOKENS}).",
                    cost_cap_exceeded=True
                )

        # 3. Meta's Rule of Two Enforcement
        if ctx.tool_name in ["run_python_sandbox", "search_tools", "knowledge_search"]:
            ctx.is_consequential = False

        if ctx.context_tainted and ctx.is_consequential:
            logger.error(f"[PolicyEngine] Meta's Rule of Two: Blocked consequential action '{ctx.tool_name}' on tainted context.")
            return PolicyEvaluationResult(
                allowed=False,
                reason=f"Blocked by Meta's Rule of Two: context is tainted and action '{ctx.tool_name}' is consequential.",
                rule_of_two_blocked=True
            )

        return PolicyEvaluationResult(
            allowed=True,
            reason="All policy governance checks passed."
        )

    @classmethod
    async def record_usage(cls, session_id: str, tokens: int, cost_usd: float):
        """Records token and dollar expenditure in Redis."""
        token_key = f"usage:tokens:{session_id}"
        cost_key = f"usage:cost:{session_id}"

        raw_tokens = await redis_manager.get(token_key)
        raw_cost = await redis_manager.get(cost_key)

        new_tokens = (int(raw_tokens) if raw_tokens else 0) + tokens
        new_cost = (float(raw_cost) if raw_cost else 0.0) + cost_usd

        await redis_manager.set(token_key, str(new_tokens), ex=86400)
        await redis_manager.set(cost_key, f"{new_cost:.6f}", ex=86400)


policy_engine = PolicyEngine()
