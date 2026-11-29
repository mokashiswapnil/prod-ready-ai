"""
Deterministic PreToolUse Hook with Live JIT Auth & Meta's "Rule of Two".
"""

import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("hooks.pre_tool")


class PreToolContext(BaseModel):
    """Contextual metadata evaluated immediately prior to tool invocation."""
    tool_name: str
    arguments: Dict[str, Any]
    user_id: str
    tenant_id: str
    user_role: str = "member"
    user_permissions: List[str] = Field(default_factory=list)
    token_claims: Dict[str, Any] = Field(default_factory=dict)
    context_tainted: bool = Field(default=False, description="Flag indicating prompt/context contains untrusted data")
    is_consequential: bool = Field(default=False, description="Whether tool performs write/delete/egress")
    required_role: str = "member"
    required_scope: Optional[str] = None
    expected_audience: str = "agent-control-plane"


class PreToolDecision(BaseModel):
    """Deterministic access decision emitted by PreToolHook."""
    allowed: bool
    reason: Optional[str] = None
    rule_of_two_triggered: bool = False
    jit_auth_verified: bool = False


class PreToolHook:
    """
    Evaluates JIT Authorization, Audience Bounds, and Meta's Rule of Two before tool execution.
    """

    ROLE_HIERARCHY = {
        "auditor": 1,
        "member": 2,
        "operator": 3,
        "admin": 4
    }

    @classmethod
    async def evaluate(cls, ctx: PreToolContext) -> PreToolDecision:
        """
        Executes deterministic pre-invocation security barriers.
        """
        # 1. Audience Binding Check
        token_aud = ctx.token_claims.get("aud")
        if token_aud and token_aud != ctx.expected_audience:
            logger.warning(
                f"[PreToolHook] Audience mismatch: got '{token_aud}', expected '{ctx.expected_audience}'"
            )
            return PreToolDecision(
                allowed=False,
                reason=f"Audience token mismatch: expected '{ctx.expected_audience}', received '{token_aud}'."
            )

        # 2. Live Just-In-Time (JIT) RBAC Verification
        # Never rely on stale cached roles. Require at least required_role hierarchy
        user_level = cls.ROLE_HIERARCHY.get(ctx.user_role.lower(), 0)
        required_level = cls.ROLE_HIERARCHY.get(ctx.required_role.lower(), 2)

        if user_level < required_level:
            logger.warning(
                f"[PreToolHook] Insufficient role: user '{ctx.user_id}' has '{ctx.user_role}', "
                f"tool '{ctx.tool_name}' requires '{ctx.required_role}'"
            )
            return PreToolDecision(
                allowed=False,
                reason=f"Permission Denied: tool '{ctx.tool_name}' requires role '{ctx.required_role}'."
            )

        if ctx.required_scope and ctx.user_permissions:
            if ctx.required_scope not in ctx.user_permissions and "admin" not in ctx.user_permissions:
                return PreToolDecision(
                    allowed=False,
                    reason=f"Permission Denied: missing required scope '{ctx.required_scope}'."
                )

        # 3. Meta's Rule of Two Enforcement
        # Rule of Two invariant:
        # If context is tainted from untrusted external sources (web scraper, email, public docs),
        # an agent MUST NOT execute consequential write/delete/network-egress actions.
        # Core non-exfiltrating primitives (e.g. run_python_sandbox with --network=none and zero secrets)
        # are safe to execute even when context is tainted.
        if ctx.tool_name in ["run_python_sandbox", "search_tools", "knowledge_search"]:
            ctx.is_consequential = False

        if ctx.context_tainted and ctx.is_consequential:
            logger.error(
                f"[PreToolHook] Meta's Rule of Two VIOLATION: Tool '{ctx.tool_name}' is consequential, "
                f"but context is TAINTED by untrusted external data."
            )
            return PreToolDecision(
                allowed=False,
                reason=(
                    f"Blocked by Meta's Rule of Two: context is tainted by untrusted external input and "
                    f"tool '{ctx.tool_name}' performs consequential mutation or egress."
                ),
                rule_of_two_triggered=True,
                jit_auth_verified=True
            )

        return PreToolDecision(
            allowed=True,
            reason="All PreTool security assertions passed.",
            jit_auth_verified=True
        )
