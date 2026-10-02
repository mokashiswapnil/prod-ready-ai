"""
Module 6: Agent State Machine, Graph Transitions & Human-in-the-Loop (HITL) Checkpoints.

JS/TS Analogy:
    The State Machine operates like an XState or Redux state machine with async suspension:
    ```typescript
    if (tool.isDestructive) {
        await redis.set(`hitl:${taskId}`, JSON.stringify(state));
        return { status: 'PAUSED_WAITING_FOR_HUMAN', taskId };
    }
    ```
"""

import uuid
from typing import Dict, Any, Optional, Tuple
from pydantic import BaseModel

from src.agents.contracts import AgentState, AgentStep, AgentRole, ToolExecutionRequest, ToolExecutionResponse
from src.agents.tool_gateway import tool_gateway
from src.core.redis_client import redis_manager
from src.core.observability import obs_service

# [WHY WE CHOSE THIS]:
# Fully autonomous agents with destructive tool access (DROP, DELETE, REFUND, EMAIL) will eventually
# suffer from hallucinations or prompt jailbreaks leading to irreversible catastrophic data mutations.
# The HITL State Machine serializes execution context to Redis/PostgreSQL and blocks execution until
# a human operator explicitly signs off via an authorized webhook/API call.


class StateMachineResult(BaseModel):
    """Result of state transition check indicating whether to proceed or pause for human approval."""
    state: AgentState
    requires_human_approval: bool = False
    approval_prompt: Optional[str] = None


class AgentStateMachine:
    """Manages agent step progression, destructive tool interception, and HITL pausing."""

    @classmethod
    async def create_state(
        cls,
        task_id: Optional[str],
        tenant_id: str,
        user_id: str,
        original_prompt: str,
        plan: Optional[list] = None
    ) -> AgentState:
        """
        Initializes an execution state envelope for a multi-agent workflow.

        Sets step counters, security identifiers, and default planning stages for the agent loop.

        Args:
            task_id (Optional[str]): Unique identifier for the long-running asynchronous agent workflow.
            tenant_id (str): Unique multi-tenant isolation identifier.
            user_id (str): Unique identifier of the executing user/principal.
            original_prompt (str): The natural language query or instruction string.
            plan (Optional[list]): Sequential list of high-level workflow steps to be executed. (default: None)

        Returns:
            AgentState: Instance of `AgentState`.
        """
        t_id = task_id or f"task_{uuid.uuid4().hex[:12]}"
        return AgentState(
            task_id=t_id,
            tenant_id=tenant_id,
            user_id=user_id,
            original_prompt=original_prompt,
            current_step=0,
            max_steps=5,
            plan=plan or ["Analyze query", "Execute retrieval/tools", "Synthesize final response"]
        )

    @classmethod
    async def execute_step_or_pause_hitl(
        cls,
        state: AgentState,
        worker_role: AgentRole,
        thought: str,
        tool_req: Optional[ToolExecutionRequest],
        trace_id: Optional[str] = None
    ) -> StateMachineResult:
        """
        Executes a planned step or intercepts if the tool is destructive.

        Args:
            state (AgentState): The state graph data model maintaining memory, steps, and history.
            worker_role (AgentRole): Target agent role designated to execute the action.
            thought (str): Internal reasoning / chain-of-thought rationale of the agent.
            tool_req (Optional[ToolExecutionRequest]): Encapsulated tool execution request with arguments and permissions.
            trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            StateMachineResult: Instance of `StateMachineResult`.
        """
        state.current_step += 1

        # Check if tool is destructive -> Pause for HITL
        if tool_req and (tool_req.is_destructive or tool_gateway.is_destructive(tool_req.tool_name)):
            state.is_paused_for_hitl = True
            state.hitl_pending_tool = tool_req
            
            # Serialize state snapshot to Redis
            await redis_manager.save_hitl_checkpoint(
                task_id=state.task_id,
                state_payload=state.model_dump(),
                ttl_seconds=86400
            )

            if trace_id:
                obs_service.log_score(
                    trace_id=trace_id,
                    name="hitl_checkpoint_triggered",
                    value=1.0,
                    comment=f"Paused for tool: {tool_req.tool_name}"
                )

            approval_msg = (
                f"ACTION PAUSED: The agent is attempting to run a destructive action '{tool_req.tool_name}' "
                f"with parameters {tool_req.arguments}. Please approve or reject to continue."
            )

            return StateMachineResult(
                state=state,
                requires_human_approval=True,
                approval_prompt=approval_msg
            )

        # Non-destructive tool execution
        tool_resp: Optional[ToolExecutionResponse] = None
        obs = "Step executed without tool call."

        if tool_req:
            tool_resp = await tool_gateway.execute(tool_req)
            obs = str(tool_resp.result) if tool_resp.success else f"Error: {tool_resp.error_message}"

        step_record = AgentStep(
            step_number=state.current_step,
            worker_role=worker_role,
            thought=thought,
            tool_request=tool_req,
            tool_response=tool_resp,
            observation=obs
        )
        state.steps_history.append(step_record)

        return StateMachineResult(state=state, requires_human_approval=False)

    @classmethod
    async def resume_hitl(
        cls,
        task_id: str,
        approved: bool,
        operator_notes: Optional[str] = None
    ) -> AgentState:
        """
        Resumes execution from a saved checkpoint after human review.

        Args:
            task_id (str): Unique identifier for the long-running asynchronous agent workflow.
            approved (bool): Boolean flag indicating whether human operator approved the pending action.
            operator_notes (Optional[str]): Optional human supervisor commentary or rejection rationale. (default: None)

        Returns:
            AgentState: Instance of `AgentState`.

        Raises:
            ValueError: If an error or invalid state occurs during execution.
        """
        checkpoint = await redis_manager.get_hitl_checkpoint(task_id)
        if not checkpoint:
            raise ValueError(f"No pending HITL checkpoint found for task ID '{task_id}'.")

        state = AgentState(**checkpoint)

        if not approved:
            # Human rejected
            state.is_paused_for_hitl = False
            state.steps_history.append(AgentStep(
                step_number=state.current_step + 1,
                worker_role=AgentRole.SUPERVISOR,
                thought="Human supervisor rejected destructive tool call.",
                observation=f"Rejected by operator. Reason: {operator_notes or 'Operation aborted by security policy.'}"
            ))
            state.final_output = f"Operation cancelled: {operator_notes or 'Human operator denied approval.'}"
            state.is_completed = True
            await redis_manager.clear_hitl_checkpoint(task_id)
            return state

        # Human approved -> execute pending destructive tool
        pending_tool = state.hitl_pending_tool
        tool_resp = await tool_gateway.execute(pending_tool)

        state.steps_history.append(AgentStep(
            step_number=state.current_step + 1,
            worker_role=AgentRole.ACTION_WORKER,
            thought="Human supervisor approved destructive operation. Executing tool now.",
            tool_request=pending_tool,
            tool_response=tool_resp,
            observation=str(tool_resp.result) if tool_resp.success else f"Error: {tool_resp.error_message}"
        ))

        state.is_paused_for_hitl = False
        state.hitl_pending_tool = None
        state.final_output = f"Action successfully executed post-approval: {tool_resp.result}"
        state.is_completed = True

        await redis_manager.clear_hitl_checkpoint(task_id)
        return state

    @classmethod
    async def check_long_horizon_handoff(
        cls,
        state: AgentState,
        elapsed_seconds: float,
        timeout_threshold: float = 15.0
    ) -> Tuple[bool, Optional[str]]:
        """
        Step 9: Long-Horizon Async Hand-Off (Prevents 504 Gateway Timeouts).

        If an agent workflow exceeds 15 seconds, serializes state to Redis/Postgres and
        returns an HTTP 202 Accepted job_id descriptor for asynchronous polling.
        JS/TS Analogy:
        `if (Date.now() - startTime > 15000) return res.status(202).json({ jobId, status: 'QUEUED' })`

        Args:
            state (AgentState): The state graph data model maintaining memory, steps, and history.
            elapsed_seconds (float): Time elapsed in seconds since the agent execution started.
            timeout_threshold (float): Maximum duration before asynchronous hand-off is triggered. (default: 15.0)

        Returns:
            Tuple[bool, Optional[str]]: True if the check long horizon handoff operation succeeded/evaluated positive, False otherwise.
        """
        if elapsed_seconds >= timeout_threshold and not state.is_completed:
            job_id = f"job_async_{state.task_id}"
            await redis_manager.save_hitl_checkpoint(
                task_id=job_id,
                state_payload=state.model_dump(),
                ttl_seconds=86400
            )
            return True, job_id
        return False, None


state_machine = AgentStateMachine()

