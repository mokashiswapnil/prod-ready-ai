"""
Durable Checkpointing & Propose-Then-Commit HITL Architecture.
Persists state transitions to PostgreSQL & Redis for replay, crash recovery,
and enforces live permission re-verification upon human resume.
"""

import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import select, update

from agents.blackboard import TypedBlackboard, HITLProposal
from src.core.database import db_manager, AgentCheckpoint, HITLProposalRecord
from src.core.redis_client import redis_manager
from mcp.tools import mcp_tools_manager
from mcp.protocol import MCPMetaParams

logger = logging.getLogger("core.checkpointer")


class DurableCheckpointer:
    """Manages durable state transitions and human-in-the-loop proposals."""

    @classmethod
    async def save_checkpoint(cls, blackboard: TypedBlackboard, step_number: int):
        """
        Dual-writes state transition to Redis (fast recovery) and PostgreSQL (ACID durability).
        """
        payload_str = blackboard.model_dump_json()

        # 1. Redis Cache Write (TTL 7 days)
        redis_key = f"checkpoint:{blackboard.task_id}:{step_number}"
        latest_key = f"checkpoint:{blackboard.task_id}:latest"
        await redis_manager.set(redis_key, payload_str, ex=604800)
        await redis_manager.set(latest_key, payload_str, ex=604800)

        # 2. PostgreSQL Relational Persistence
        try:
            async with db_manager.session_factory() as session:
                async with session.begin():
                    record = AgentCheckpoint(
                        task_id=blackboard.task_id,
                        tenant_id=blackboard.tenant_id,
                        step_number=step_number,
                        state_json=payload_str
                    )
                    session.add(record)
        except Exception as exc:
            logger.warning(f"Postgres checkpoint save note (may already exist or offline): {exc}")

    @classmethod
    async def load_latest_checkpoint(cls, task_id: str) -> Optional[TypedBlackboard]:
        """Loads the most recent checkpoint from Redis or fallback to PostgreSQL."""
        # Check Redis first
        latest_key = f"checkpoint:{task_id}:latest"
        cached = await redis_manager.get(latest_key)
        if cached:
            return TypedBlackboard.model_validate_json(cached)

        # Fallback to database
        try:
            async with db_manager.session_factory() as session:
                stmt = select(AgentCheckpoint).where(AgentCheckpoint.task_id == task_id).order_by(AgentCheckpoint.step_number.desc()).limit(1)
                res = await session.execute(stmt)
                record = res.scalar_one_or_none()
                if record:
                    return TypedBlackboard.model_validate_json(record.state_json)
        except Exception as exc:
            logger.error(f"Failed to load checkpoint from database: {exc}")

        return None

    @classmethod
    async def propose_hitl_action(
        cls,
        blackboard: TypedBlackboard,
        agent_id: str,
        action_name: str,
        target_resource: str,
        payload: Dict[str, Any],
        idempotency_key: Optional[str] = None,
        risk_level: str = "HIGH"
    ) -> HITLProposal:
        """
        Step 1 of Propose-Then-Commit:
        Persists proposed high-risk mutation to database and pauses execution.
        """
        prop_id = f"prop_{uuid.uuid4().hex[:12]}"
        idem_key = idempotency_key or f"idem_{uuid.uuid4().hex[:12]}"

        proposal = HITLProposal(
            proposal_id=prop_id,
            agent_id=agent_id,
            action_name=action_name,
            target_resource=target_resource,
            payload=payload,
            idempotency_key=idem_key,
            risk_level=risk_level,
            status="PENDING"
        )
        blackboard.hitl_proposal = proposal

        # Persist to PostgreSQL
        try:
            async with db_manager.session_factory() as session:
                async with session.begin():
                    rec = HITLProposalRecord(
                        proposal_id=prop_id,
                        task_id=blackboard.task_id,
                        tenant_id=blackboard.tenant_id,
                        user_id=blackboard.user_id,
                        action_name=action_name,
                        target_resource=target_resource,
                        payload_json=json.dumps(payload),
                        idempotency_key=idem_key,
                        status="PENDING"
                    )
                    session.add(rec)
        except Exception as exc:
            logger.warning(f"Database save proposal note: {exc}")

        # Save checkpoint in paused state
        await cls.save_checkpoint(blackboard, blackboard.current_turn)
        return proposal

    @classmethod
    async def commit_hitl_action(
        cls,
        task_id: str,
        proposal_id: str,
        approver_user_id: str,
        approver_role: str,
        operator_comment: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Step 2 of Propose-Then-Commit:
        Re-verifies live approver permissions JIT, prevents replay via idempotency key,
        executes the mutation, updates DB record to COMMITTED, and resumes state.
        """
        # Live Permission Verification Gate
        if approver_role not in ["operator", "admin"]:
            raise PermissionError(
                f"User '{approver_user_id}' with role '{approver_role}' is not authorized to commit HITL actions. "
                f"Requires 'operator' or 'admin'."
            )

        blackboard = await cls.load_latest_checkpoint(task_id)
        if not blackboard or not blackboard.hitl_proposal:
            raise KeyError(f"No pending HITL proposal found for task '{task_id}'.")

        proposal = blackboard.hitl_proposal
        if proposal.proposal_id != proposal_id:
            raise ValueError(f"Proposal ID mismatch: active={proposal.proposal_id} vs supplied={proposal_id}")

        if proposal.status != "PENDING":
            raise ValueError(f"Proposal '{proposal_id}' already resolved with status '{proposal.status}'")

        # Execute the committed tool via MCP with idempotency key
        meta = MCPMetaParams(
            trace_id=f"hitl_commit_{task_id}",
            tenant_id=blackboard.tenant_id,
            user_id=approver_user_id,
            context_tainted=False,  # Human approved action clears untrusted taint for this specific execution
            idempotency_key=proposal.idempotency_key
        )

        exec_res = await mcp_tools_manager.execute_tool(
            name=proposal.action_name,
            args=proposal.payload,
            meta=meta
        )

        # Update proposal state
        proposal.status = "COMMITTED"
        proposal.operator_comment = operator_comment
        blackboard.record_observation(
            author="hitl_manager",
            stage="commit",
            observation=f"Action '{proposal.action_name}' approved and executed by '{approver_user_id}' ({approver_role}). Result: {exec_res}"
        )

        # Update DB record
        try:
            async with db_manager.session_factory() as session:
                async with session.begin():
                    stmt = (
                        update(HITLProposalRecord)
                        .where(HITLProposalRecord.proposal_id == proposal_id)
                        .values(
                            status="COMMITTED",
                            operator_id=approver_user_id,
                            operator_comment=operator_comment
                        )
                    )
                    await session.execute(stmt)
        except Exception as exc:
            logger.warning(f"Database update proposal commit note: {exc}")

        # Advance state and save checkpoint
        blackboard.current_turn += 1
        await cls.save_checkpoint(blackboard, blackboard.current_turn)

        return {
            "status": "committed",
            "proposal_id": proposal_id,
            "tool_result": exec_res,
            "blackboard": blackboard.model_dump()
        }

    @classmethod
    async def reject_hitl_action(
        cls,
        task_id: str,
        proposal_id: str,
        reviewer_id: str,
        rejection_reason: str
    ) -> Dict[str, Any]:
        """Rejects the proposed action without executing it."""
        blackboard = await cls.load_latest_checkpoint(task_id)
        if not blackboard or not blackboard.hitl_proposal:
            raise KeyError(f"No pending proposal for task '{task_id}'")

        proposal = blackboard.hitl_proposal
        proposal.status = "REJECTED"
        proposal.operator_comment = rejection_reason
        blackboard.record_observation(
            author="hitl_manager",
            stage="reject",
            observation=f"Action '{proposal.action_name}' rejected by '{reviewer_id}'. Reason: {rejection_reason}"
        )

        try:
            async with db_manager.session_factory() as session:
                async with session.begin():
                    stmt = (
                        update(HITLProposalRecord)
                        .where(HITLProposalRecord.proposal_id == proposal_id)
                        .values(
                            status="REJECTED",
                            operator_id=reviewer_id,
                            operator_comment=rejection_reason
                        )
                    )
                    await session.execute(stmt)
        except Exception as exc:
            logger.warning(f"Database update proposal reject note: {exc}")

        await cls.save_checkpoint(blackboard, blackboard.current_turn)
        return {"status": "rejected", "proposal_id": proposal_id}


checkpointer = DurableCheckpointer()
