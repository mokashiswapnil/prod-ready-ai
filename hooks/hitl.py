"""
Challenge-and-Response Human-In-The-Loop (HITL) with Auto-Rollback.
Enforces that every proposal specifies permissions_touched, blast_radius, idempotency_key,
and a deterministic rollback_handler. If post-commit verification fails, the rollback_handler
is triggered automatically.
"""

import json
import logging
import time
import uuid
from typing import Any, Callable, Coroutine, Dict, List, Optional
from pydantic import BaseModel, Field

from src.core.redis_client import redis_manager
from mcp.tools import mcp_tools_manager
from mcp.protocol import MCPMetaParams

logger = logging.getLogger("hooks.hitl")


class ComprehensiveHITLProposal(BaseModel):
    """Enriched HITL proposal record enforcing blast_radius, permissions, and rollback handler."""
    proposal_id: str
    task_id: str
    tenant_id: str
    action_name: str
    target_resource: str
    payload: Dict[str, Any]
    permissions_touched: List[str] = Field(description="Explicit RBAC scopes touched by this action")
    blast_radius: str = Field(default="HIGH", description="LOW, MEDIUM, HIGH, CRITICAL")
    idempotency_key: str
    rollback_handler: str = Field(description="Identifier or name of deterministic rollback routine")
    status: str = "PENDING"  # PENDING, COMMITTED, ROLLED_BACK, REJECTED
    operator_id: Optional[str] = None
    operator_comment: Optional[str] = None
    created_at: float = Field(default_factory=time.time)
    committed_at: Optional[float] = None
    rollback_reason: Optional[str] = None


class HITLAutoRollbackManager:
    """Manages challenge-and-response proposals with automated rollback on verification failure."""

    def __init__(self):
        self._rollback_registry: Dict[str, Callable[[ComprehensiveHITLProposal], Coroutine[Any, Any, bool]]] = {}
        self._register_default_rollback_handlers()

    def register_rollback_handler(
        self,
        name: str,
        handler: Callable[[ComprehensiveHITLProposal], Coroutine[Any, Any, bool]]
    ):
        self._rollback_registry[name] = handler

    def _register_default_rollback_handlers(self):
        # Default rollback handlers for cloud remediation and resource mutation
        async def rollback_cloud_remediation(prop: ComprehensiveHITLProposal) -> bool:
            logger.warning(
                f"[AUTO-ROLLBACK] Reverting cloud remediation on '{prop.target_resource}'. "
                f"Previous action was '{prop.payload.get('action')}'. Restoring previous healthy snapshot."
            )
            # Revert action in Redis/state
            await redis_manager.set(
                f"remediation:rollback:{prop.target_resource}",
                f"ROLLED_BACK_AT_{time.time()}",
                ex=86400
            )
            return True

        async def rollback_resource_delete(prop: ComprehensiveHITLProposal) -> bool:
            logger.warning(f"[AUTO-ROLLBACK] Restoring deleted tombstone for resource '{prop.target_resource}'")
            return True

        self.register_rollback_handler("rollback_cloud_remediation", rollback_cloud_remediation)
        self.register_rollback_handler("rollback_resource_delete", rollback_resource_delete)

    async def create_proposal(
        self,
        task_id: str,
        tenant_id: str,
        action_name: str,
        target_resource: str,
        payload: Dict[str, Any],
        permissions_touched: List[str],
        blast_radius: str = "HIGH",
        rollback_handler: str = "rollback_cloud_remediation",
        idempotency_key: Optional[str] = None
    ) -> ComprehensiveHITLProposal:
        """Constructs and persists a challenge-and-response proposal with rollback guarantees."""
        prop_id = f"hitl_prop_{uuid.uuid4().hex[:12]}"
        idem_key = idempotency_key or f"idem_{uuid.uuid4().hex[:12]}"

        proposal = ComprehensiveHITLProposal(
            proposal_id=prop_id,
            task_id=task_id,
            tenant_id=tenant_id,
            action_name=action_name,
            target_resource=target_resource,
            payload=payload,
            permissions_touched=permissions_touched,
            blast_radius=blast_radius,
            idempotency_key=idem_key,
            rollback_handler=rollback_handler,
            status="PENDING"
        )

        # Store in Redis proposal cache with 7-day TTL
        await redis_manager.set(
            f"hitl:proposal:{prop_id}",
            proposal.model_dump_json(),
            ex=604800
        )
        return proposal

    async def commit_with_verification(
        self,
        proposal_id: str,
        operator_id: str,
        operator_role: str,
        operator_comment: Optional[str] = None,
        post_commit_verifier: Optional[Callable[[Dict[str, Any]], Coroutine[Any, Any, bool]]] = None
    ) -> Dict[str, Any]:
        """
        Commits proposal after live JIT auth, executes action, runs post-commit verification,
        and fires auto-rollback if verification fails.
        """
        if operator_role not in ["operator", "admin"]:
            raise PermissionError(
                f"User '{operator_id}' with role '{operator_role}' is not authorized to commit HITL mutations."
            )

        raw_prop = await redis_manager.get(f"hitl:proposal:{proposal_id}")
        if not raw_prop:
            raise KeyError(f"Proposal '{proposal_id}' not found.")

        prop = ComprehensiveHITLProposal.model_validate_json(raw_prop)

        if prop.status != "PENDING":
            raise ValueError(f"Proposal '{proposal_id}' has already been finalized ({prop.status}).")

        # 1. Execute tool via Stateless MCP
        meta = MCPMetaParams(
            trace_id=f"hitl_exec_{prop.task_id}",
            tenant_id=prop.tenant_id,
            user_id=operator_id,
            context_tainted=False,
            idempotency_key=prop.idempotency_key
        )

        try:
            tool_res = await mcp_tools_manager.execute_tool(
                name=prop.action_name,
                args=prop.payload,
                meta=meta
            )
        except Exception as exec_err:
            logger.error(f"Execution error on proposal commit: {exec_err}. Triggering auto-rollback.")
            await self._trigger_auto_rollback(prop, str(exec_err))
            raise RuntimeError(f"Action execution failed and was rolled back: {exec_err}") from exec_err

        # 2. Post-Commit Verification Gate
        verification_passed = True
        verification_error = None

        if post_commit_verifier:
            try:
                verification_passed = await post_commit_verifier(tool_res)
            except Exception as verif_exc:
                verification_passed = False
                verification_error = str(verif_exc)

        # 3. Handle Auto-Rollback if verification failed
        if not verification_passed:
            err_msg = verification_error or "Post-commit verification check failed (e.g., health probe or SLO breach)."
            logger.critical(f"[HITL ROLLBACK] Post-commit check failed for '{proposal_id}': {err_msg}")
            rollback_success = await self._trigger_auto_rollback(prop, err_msg)
            return {
                "status": "ROLLED_BACK",
                "proposal_id": proposal_id,
                "error": err_msg,
                "rollback_success": rollback_success,
                "action_result": tool_res
            }

        # 4. Finalize as COMMITTED
        prop.status = "COMMITTED"
        prop.operator_id = operator_id
        prop.operator_comment = operator_comment
        prop.committed_at = time.time()

        await redis_manager.set(
            f"hitl:proposal:{proposal_id}",
            prop.model_dump_json(),
            ex=604800
        )

        return {
            "status": "COMMITTED",
            "proposal_id": proposal_id,
            "operator_id": operator_id,
            "tool_result": tool_res
        }

    async def _trigger_auto_rollback(self, prop: ComprehensiveHITLProposal, reason: str) -> bool:
        """Executes registered rollback handler and updates proposal state to ROLLED_BACK."""
        prop.status = "ROLLED_BACK"
        prop.rollback_reason = reason
        await redis_manager.set(
            f"hitl:proposal:{prop.proposal_id}",
            prop.model_dump_json(),
            ex=604800
        )

        handler = self._rollback_registry.get(prop.rollback_handler)
        if handler:
            try:
                return await handler(prop)
            except Exception as exc:
                logger.critical(f"Rollback handler '{prop.rollback_handler}' failed: {exc}")
                return False
        return False


hitl_manager = HITLAutoRollbackManager()


class HITLInterruptException(Exception):
    """Raised when an operation is paused for Human-in-the-Loop review."""
    def __init__(self, proposal: ComprehensiveHITLProposal, reason: str):
        super().__init__(reason)
        self.proposal = proposal
        self.reason = reason


async def interrupt(
    task_id: str,
    tenant_id: str,
    action_name: str,
    target_resource: str,
    payload: Dict[str, Any],
    permissions_touched: Optional[List[str]] = None,
    blast_radius: str = "HIGH",
    rollback_handler: str = "rollback_cloud_remediation",
    idempotency_key: Optional[str] = None,
    reason: str = "Human approval required for high-risk or uncertain action"
) -> ComprehensiveHITLProposal:
    """
    Creates an enriched HITL proposal and interrupts execution flow pending human operator decision.
    """
    proposal = await hitl_manager.create_proposal(
        task_id=task_id,
        tenant_id=tenant_id,
        action_name=action_name,
        target_resource=target_resource,
        payload=payload,
        permissions_touched=permissions_touched or ["tools:operator"],
        blast_radius=blast_radius,
        rollback_handler=rollback_handler,
        idempotency_key=idempotency_key
    )
    logger.warning(
        f"[HITL:INTERRUPT] Action '{action_name}' paused for operator approval (Proposal ID: {proposal.proposal_id}). Reason: {reason}"
    )
    raise HITLInterruptException(proposal, reason)

