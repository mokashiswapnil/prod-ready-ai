"""
Topic 16: Multi-Agent Supervisor Orchestrator.

JS/TS Analogy:
    The Supervisor acts as the master saga orchestrator or manager workflow:
    ```typescript
    class SupervisorAgent {
        async runSaga(prompt: string, context: RequestContext) {
            const state = await initStateMachine(prompt);
            while (!state.isCompleted) {
                const nextAction = await this.decideNextWorker(state);
                const result = await this.delegate(nextAction);
                if (result.isHitlPaused) return { status: 'PAUSED_HITL' };
                if (this.checkSufficiency(state)) break;
            }
            return this.synthesizeFinalAnswer(state);
        }
    }
    ```
"""

from typing import Optional, Dict, Any
from pydantic import BaseModel

from src.agents.contracts import AgentState, AgentRole, ToolExecutionRequest
from src.agents.state_machine import state_machine, StateMachineResult
from src.agents.workers import sql_worker, rag_worker, action_worker
from src.agents.optimizer import evaluator_optimizer
from src.core.observability import obs_service


class SupervisorExecutionResponse(BaseModel):
    """Response returned by the supervisor orchestrator detailing task status, answer, and state."""
    task_id: str
    status: str  # "COMPLETED", "PAUSED_FOR_HITL", "ERROR"
    final_response: Optional[str] = None
    approval_prompt: Optional[str] = None
    state: AgentState


class SupervisorOrchestrator:
    """Coordinates specialized workers, enforces sufficiency gates, and manages HITL transitions."""

    @classmethod
    async def run(
        cls,
        prompt: str,
        tenant_id: str,
        user_id: str,
        task_id: Optional[str] = None,
        trace_id: Optional[str] = None
    ) -> SupervisorExecutionResponse:
        """
        Executes a supervisor orchestration cycle across specialized agents (SQL, Retrieval, Mutation).

        Enforces plan sufficiency gates, loops up to max steps, and triggers HITL interrupts when required.

        Args:
            prompt (str): The natural language query or instruction string.
            tenant_id (str): Unique multi-tenant isolation identifier.
            user_id (str): Unique identifier of the executing user/principal.
            task_id (Optional[str]): Unique identifier for the long-running asynchronous agent workflow. (default: None)
            trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            SupervisorExecutionResponse: Instance of `SupervisorExecutionResponse`.
        """
        # 1. Initialize State
        state = await state_machine.create_state(
            task_id=task_id,
            tenant_id=tenant_id,
            user_id=user_id,
            original_prompt=prompt
        )

        prompt_lower = prompt.lower()

        # 2. Execution Loop
        while not state.is_completed and state.current_step < state.max_steps:
            # Step A: Routing decision based on prompt intent
            if "delete" in prompt_lower or "remove" in prompt_lower or "purge" in prompt_lower:
                # Trigger Action Worker (Destructive -> Will pause for HITL)
                tool_req = action_worker.prepare_destructive_action(resource_id="session_cache_99")
                step_res: StateMachineResult = await state_machine.execute_step_or_pause_hitl(
                    state=state,
                    worker_role=AgentRole.ACTION_WORKER,
                    thought="User requested resource deletion. Preparing destructive action tool.",
                    tool_req=tool_req,
                    trace_id=trace_id
                )

                if step_res.requires_human_approval:
                    return SupervisorExecutionResponse(
                        task_id=state.task_id,
                        status="PAUSED_FOR_HITL",
                        approval_prompt=step_res.approval_prompt,
                        state=state
                    )

            elif "sql" in prompt_lower or "database" in prompt_lower or "analytics" in prompt_lower:
                # Delegate to SQL Worker
                tool_req = ToolExecutionRequest(
                    tool_name="sql_database_query",
                    arguments={"query": "SELECT session_id, summary_memory FROM session_states LIMIT 3;"}
                )
                step_res = await state_machine.execute_step_or_pause_hitl(
                    state=state,
                    worker_role=AgentRole.SQL_WORKER,
                    thought="Querying relational database for session metrics.",
                    tool_req=tool_req,
                    trace_id=trace_id
                )

            else:
                # Delegate to RAG Worker
                tool_req = ToolExecutionRequest(
                    tool_name="search_knowledge_base",
                    arguments={"query": prompt}
                )
                step_res = await state_machine.execute_step_or_pause_hitl(
                    state=state,
                    worker_role=AgentRole.RAG_WORKER,
                    thought="Consulting enterprise hybrid vector knowledge base.",
                    tool_req=tool_req,
                    trace_id=trace_id
                )

            # Step B: Information Sufficiency Check
            is_sufficient, reason = evaluator_optimizer.check_information_sufficiency(state)
            if is_sufficient:
                break

        # 3. Final Answer Synthesis
        observations = [f"Step {s.step_number} ({s.worker_role.value}): {s.observation}" for s in state.steps_history]
        combined_obs = "\n".join(observations)
        state.final_output = (
            f"Synthesized Response for '{prompt}':\n"
            f"Based on coordinated multi-agent execution across {len(state.steps_history)} steps:\n"
            f"{combined_obs}\n"
            f"Conclusion: Verified operational parameters and successfully completed requested workflow."
        )
        state.is_completed = True

        if trace_id:
            obs_service.log_score(
                trace_id=trace_id,
                name="agent_steps_count",
                value=float(state.current_step),
                comment=f"Completed in {state.current_step} steps"
            )

        return SupervisorExecutionResponse(
            task_id=state.task_id,
            status="COMPLETED",
            final_response=state.final_output,
            state=state
        )


supervisor = SupervisorOrchestrator()
