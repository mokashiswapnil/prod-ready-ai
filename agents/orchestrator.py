"""
Production Multi-Agent Orchestrator.
Coordinates GitOps agent manifests, Typed Blackboard, Policy Engine,
ReWOO dependency planning, Durable Checkpointing, and Lifecycle Hooks.
"""

import logging
import uuid
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

from agents.blackboard import TypedBlackboard, HITLProposal
from agents.rewoo_planner import rewoo_planner, critic_gate, ReWOOPlan, ReWOOStep
from control_plane import manifest_registry, policy_engine, PolicyCheckContext
from core.checkpointer import checkpointer
from hooks.lifecycle import lifecycle_pipeline, HookExecutionException
from hooks.pre_tool import PreToolContext
from mcp.tools import mcp_tools_manager
from mcp.protocol import MCPMetaParams
from gateway.router import llm_gateway
from skills.loader import skills_loader

logger = logging.getLogger("agents.orchestrator")


class OrchestrationResult(BaseModel):
    task_id: str
    status: str  # "COMPLETED", "PAUSED_FOR_HITL", "BLOCKED_BY_POLICY", "ERROR"
    final_response: Optional[str] = None
    approval_prompt: Optional[str] = None
    proposal: Optional[HITLProposal] = None
    blackboard: Dict[str, Any]


class MultiAgentOrchestrator:
    """Enterprise multi-agent control loop."""

    @classmethod
    async def run(
        cls,
        prompt: str,
        tenant_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_role: str = "member",
        context_tainted: bool = False,
        trace_id: Optional[str] = None
    ) -> OrchestrationResult:
        """
        Executes bounded, durable, multi-agent plan execution.
        """
        t_id = task_id or f"task_{uuid.uuid4().hex[:12]}"
        s_id = session_id or f"sess_{uuid.uuid4().hex[:12]}"

        # 1. Initialize Typed Blackboard State
        blackboard = TypedBlackboard(
            task_id=t_id,
            tenant_id=tenant_id,
            user_id=user_id,
            user_role=user_role,
            session_id=s_id,
            original_prompt=prompt,
            context_tainted=context_tainted,
            max_turns=8,
            max_handoffs=3
        )
        await checkpointer.save_checkpoint(blackboard, step_number=0)

        # 2. Decompose prompt with ReWOO upfront dependency planning
        plan: ReWOOPlan = rewoo_planner.create_plan_for_prompt(prompt, plan_id=f"plan_{t_id}")
        prior_outputs: Dict[str, Any] = {}

        # 3. Execution Loop
        for step in plan.steps:
            blackboard.current_turn += 1

            # Bounding Check
            if blackboard.current_turn > blackboard.max_turns:
                logger.warning(f"Task '{t_id}' reached max turns cap ({blackboard.max_turns}).")
                break

            # Check if agent handoff occurred
            if step.target_agent != blackboard.active_agent:
                blackboard.handoff_count += 1
                blackboard.active_agent = step.target_agent
                if blackboard.handoff_count > blackboard.max_handoffs:
                    logger.warning(f"Task '{t_id}' exceeded max agent handoffs cap.")
                    break

            # Load target agent manifest
            manifest = manifest_registry.get_manifest(step.target_agent)
            if not manifest:
                manifest = manifest_registry.get_manifest("supervisor")

            # Progressive Disclosure Level 2: Ingest subscribed skills if configured
            if manifest and manifest.subscribed_skills:
                for skill_name in manifest.subscribed_skills:
                    try:
                        sop = skills_loader.get_skill_instructions(skill_name, user_role=user_role)
                        if not any(f"Ingested SOP for '{skill_name}'" in e.observation for e in blackboard.scratchpad):
                            blackboard.record_observation(
                                author=step.target_agent,
                                stage="skill_disclosure",
                                observation=f"Ingested SOP for '{skill_name}': Progressive Disclosure Level 2 active."
                            )
                    except Exception as skill_err:
                        logger.warning(f"Could not load subscribed skill '{skill_name}': {skill_err}")

            # 4. Policy Engine Evaluation (Redis Kill-Switch, Cost Cap, Rule of Two)
            tool_def = mcp_tools_manager.get_tool(step.tool_name)
            is_consequential = tool_def.is_mutating if tool_def else False

            policy_res = await policy_engine.evaluate_policy(
                PolicyCheckContext(
                    agent_id=step.target_agent,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    session_id=s_id,
                    tool_name=step.tool_name,
                    is_consequential=is_consequential,
                    context_tainted=blackboard.context_tainted,
                    requested_tokens=250,
                    estimated_cost_usd=0.005,
                    user_role=user_role
                )
            )

            if not policy_res.allowed:
                blackboard.record_observation(
                    author="policy_engine",
                    stage="policy_check",
                    observation=f"Policy violation: {policy_res.reason}"
                )
                await checkpointer.save_checkpoint(blackboard, blackboard.current_turn)
                return OrchestrationResult(
                    task_id=t_id,
                    status="BLOCKED_BY_POLICY",
                    final_response=f"Operation halted: {policy_res.reason}",
                    blackboard=blackboard.model_dump()
                )

            # 5. Check HITL Propose-Then-Commit Gate
            # High-risk mutating tools require operator signoff before commit
            if is_consequential:
                resolved_args = rewoo_planner.resolve_step_dependencies(step, prior_outputs)
                proposal = await checkpointer.propose_hitl_action(
                    blackboard=blackboard,
                    agent_id=step.target_agent,
                    action_name=step.tool_name,
                    target_resource=resolved_args.get("resource_id", "default_resource"),
                    payload=resolved_args,
                    risk_level=manifest.hitl_threshold if manifest else "HIGH"
                )
                return OrchestrationResult(
                    task_id=t_id,
                    status="PAUSED_FOR_HITL",
                    approval_prompt=(
                        f"Action '{step.tool_name}' requires human approval. "
                        f"Resource: {proposal.target_resource}. Proposal ID: {proposal.proposal_id}."
                    ),
                    proposal=proposal,
                    blackboard=blackboard.model_dump()
                )

            # 6. Resolve Step Dependencies (#E1, #E2)
            resolved_args = rewoo_planner.resolve_step_dependencies(step, prior_outputs)

            # 7. Execute Tool with Deterministic Lifecycle Hooks
            meta = MCPMetaParams(
                trace_id=trace_id or f"trace_{t_id}",
                tenant_id=tenant_id,
                user_id=user_id,
                context_tainted=blackboard.context_tainted
            )

            pre_ctx = PreToolContext(
                tool_name=step.tool_name,
                arguments=resolved_args,
                user_id=user_id,
                tenant_id=tenant_id,
                user_role=user_role,
                context_tainted=blackboard.context_tainted,
                is_consequential=is_consequential,
                required_role="member"
            )

            async def tool_handler(t_name: str, args: Dict[str, Any]):
                return await mcp_tools_manager.execute_tool(t_name, args, meta)

            try:
                hook_res = await lifecycle_pipeline.execute_with_hooks(
                    tool_name=step.tool_name,
                    arguments=resolved_args,
                    handler=tool_handler,
                    pre_context=pre_ctx
                )
                step.output = hook_res.output
                step.executed = True
                prior_outputs[step.step_id] = hook_res.output

                # Record observation onto Typed Blackboard
                blackboard.record_observation(
                    author=step.target_agent,
                    stage=step.step_id,
                    observation=str(hook_res.output),
                    data_ref=hook_res.post_result.reference_id if hook_res.post_result else None
                )

                # Route data to specialist scope
                if step.tool_name == "search_tools" and isinstance(hook_res.output, dict):
                    discovered = hook_res.output.get("tools", [])
                    new_names = [t["name"] for t in discovered if isinstance(t, dict) and "name" in t]
                    blackboard.add_loaded_tools(new_names)
                elif step.tool_name == "sql_query":
                    blackboard.sql.queries_generated.append(resolved_args.get("query", ""))
                    if isinstance(hook_res.output, dict) and "rows" in hook_res.output:
                        blackboard.sql.query_results.extend(hook_res.output["rows"])
                elif step.tool_name == "rag_search":
                    blackboard.rag.search_queries.append(resolved_args.get("query", ""))

            except HookExecutionException as hook_err:
                logger.error(f"Lifecycle hook blocked step {step.step_id}: {hook_err}")
                blackboard.record_observation(
                    author="lifecycle_hook",
                    stage=step.step_id,
                    observation=f"Security hook blocked execution: {hook_err}"
                )
                break

            # 8. Deterministic Critic Gate
            critic_eval = critic_gate.evaluate_step_sufficiency(step)
            if not critic_eval.is_sufficient:
                logger.warning(f"Critic Gate rejected step {step.step_id}: {critic_eval.critique_notes}")

            # 9. Durable Checkpoint Save
            await checkpointer.save_checkpoint(blackboard, step_number=blackboard.current_turn)

        # 10. Final Response Synthesis
        blackboard.is_completed = True
        catalog_meta = skills_loader.get_catalog_prompt_metadata()
        synthesis_prompt = [
            {"role": "system", "content": f"Synthesize the findings from the blackboard into a cohesive enterprise answer.\n\n{catalog_meta}"},
            {"role": "user", "content": f"Query: {prompt}\nObservations: {[e.observation for e in blackboard.scratchpad]}"}
        ]
        llm_res = await llm_gateway.generate(
            messages=synthesis_prompt,
            temperature=0.2,
            tenant_id=tenant_id,
            trace_id=trace_id
        )
        final_answer = llm_res.get("content", "Task successfully completed.")
        blackboard.final_synthesis = final_answer
        await checkpointer.save_checkpoint(blackboard, step_number=blackboard.current_turn)

        return OrchestrationResult(
            task_id=t_id,
            status="COMPLETED",
            final_response=final_answer,
            blackboard=blackboard.model_dump()
        )


multi_agent_orchestrator = MultiAgentOrchestrator()
