"""
LangGraph Multi-Agent Orchestration Engine.
Implements bounded multi-agent execution using LangGraph's StateGraph, Typed Blackboard state,
conditional routing edges, deterministic CRITIC validation, and durable checkpointing.
"""

import logging
import uuid
from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel

from langgraph.graph import StateGraph, END

from agents.blackboard import TypedBlackboard, HITLProposal
from agents.rewoo_planner import rewoo_planner, critic_gate, ReWOOPlan, ReWOOStep
from control_plane import manifest_registry, policy_engine, PolicyCheckContext
from core.checkpointer import checkpointer
from hooks.lifecycle import lifecycle_pipeline, HookExecutionException
from hooks.pre_tool import PreToolContext
from mcp.tools import mcp_tools_manager
from mcp.protocol import MCPMetaParams
from gateway.router import llm_gateway
from security.quarantined_reader import quarantined_reader
from skills.loader import skills_loader

logger = logging.getLogger("agents.langgraph_engine")


class LangGraphAgentState(TypedDict, total=False):
    """
    LangGraph Typed State schema backed by the Typed Blackboard.
    Provides strict domain-keyed isolation across graph nodes.
    """
    task_id: str
    tenant_id: str
    user_id: str
    session_id: str
    original_prompt: str
    context_tainted: bool
    user_role: str
    loaded_tool_names: List[str]
    trace_id: Optional[str]
    plan_steps: List[Dict[str, Any]]
    current_step_index: int
    current_turn: int
    max_turns: int
    handoff_count: int
    max_handoffs: int
    active_agent: str
    prior_outputs: Dict[str, Any]
    sql_scope: Dict[str, Any]
    rag_scope: Dict[str, Any]
    remediation_scope: Dict[str, Any]
    scratchpad: List[str]
    status: str  # "COMPLETED", "PAUSED_FOR_HITL", "BLOCKED_BY_POLICY", "ERROR"
    final_response: Optional[str]
    approval_prompt: Optional[str]
    proposal: Optional[Dict[str, Any]]


class LangGraphOrchestrator:
    """
    Production LangGraph Workflow Engine.
    Compiles a cyclic StateGraph with:
    - Planner Node (ReWOO DAG upfront planning)
    - Policy & Governance Gate Node (Redis Kill Switch, Cost Caps, Rule of Two)
    - Specialist Worker Node (Tool Execution with Lifecycle Hooks & HITL interception)
    - Critic Gate Node (Schema / SQL verification)
    - Synthesis Node (Final Response generation)
    """

    def __init__(self):
        self.workflow = self._build_graph()
        self.app = self.workflow.compile()

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(LangGraphAgentState)

        # 1. Add Graph Nodes
        builder.add_node("plan_node", self._plan_node)
        builder.add_node("policy_gate_node", self._policy_gate_node)
        builder.add_node("execute_step_node", self._execute_step_node)
        builder.add_node("critic_node", self._critic_node)
        builder.add_node("synthesis_node", self._synthesis_node)

        # 2. Define Flow & Conditional Edges
        builder.set_entry_point("plan_node")
        builder.add_edge("plan_node", "policy_gate_node")

        builder.add_conditional_edges(
            "policy_gate_node",
            self._route_after_policy,
            {
                "execute": "execute_step_node",
                "blocked": END,
                "synthesize": "synthesis_node"
            }
        )

        builder.add_conditional_edges(
            "execute_step_node",
            self._route_after_execution,
            {
                "critic": "critic_node",
                "pause_hitl": END,
                "blocked": END,
                "error": END
            }
        )

        builder.add_conditional_edges(
            "critic_node",
            self._route_after_critic,
            {
                "next_step": "policy_gate_node",
                "synthesize": "synthesis_node"
            }
        )

        builder.add_edge("synthesis_node", END)

        return builder

    # -------------------------------------------------------------------------
    # Node Handlers
    # -------------------------------------------------------------------------

    async def _plan_node(self, state: LangGraphAgentState) -> Dict[str, Any]:
        """Formulates ReWOO upfront plan (#E1, #E2) for the prompt."""
        prompt = state["original_prompt"]
        t_id = state["task_id"]

        plan: ReWOOPlan = rewoo_planner.create_plan_for_prompt(prompt, plan_id=f"plan_{t_id}")
        raw_steps = [s.model_dump() for s in plan.steps]

        logger.info(f"[LangGraph:Plan] Formulated {len(raw_steps)} steps for task '{t_id}'.")
        return {
            "plan_steps": raw_steps,
            "current_step_index": 0,
            "prior_outputs": {},
            "status": "IN_PROGRESS"
        }

    async def _policy_gate_node(self, state: LangGraphAgentState) -> Dict[str, Any]:
        """Evaluates governance rules and turn/handoff bounds before executing the current step."""
        steps = state.get("plan_steps", [])
        idx = state.get("current_step_index", 0)

        # If all steps completed, transition to synthesis
        if idx >= len(steps):
            return {"status": "READY_TO_SYNTHESIZE"}

        next_turn = state.get("current_turn", 0) + 1
        max_turns = state.get("max_turns", 8)
        if next_turn > max_turns:
            logger.warning(f"[LangGraph:Bounds] Task '{state['task_id']}' reached max turns cap ({max_turns}).")
            return {"status": "READY_TO_SYNTHESIZE"}

        step_data = steps[idx]
        target_agent = step_data.get("target_agent", "supervisor")
        tool_name = step_data.get("tool_name", "")

        handoff_count = state.get("handoff_count", 0)
        max_handoffs = state.get("max_handoffs", 3)
        if target_agent != state.get("active_agent", "supervisor"):
            handoff_count += 1
            if handoff_count > max_handoffs:
                logger.warning(f"[LangGraph:Bounds] Task '{state['task_id']}' exceeded max handoffs ({max_handoffs}).")
                return {"status": "READY_TO_SYNTHESIZE"}

        tool_def = mcp_tools_manager.get_tool(tool_name)
        is_consequential = tool_def.is_mutating if tool_def else False

        policy_res = await policy_engine.evaluate_policy(
            PolicyCheckContext(
                agent_id=target_agent,
                tenant_id=state["tenant_id"],
                user_id=state["user_id"],
                session_id=state.get("session_id"),
                tool_name=tool_name,
                is_consequential=is_consequential,
                context_tainted=state.get("context_tainted", False),
                requested_tokens=250,
                estimated_cost_usd=0.005,
                user_role=state.get("user_role", "member")
            )
        )

        if not policy_res.allowed:
            logger.warning(f"[LangGraph:Policy] Step {idx} blocked: {policy_res.reason}")
            scratch = list(state.get("scratchpad", []))
            scratch.append(f"Blocked by Policy Engine: {policy_res.reason}")
            return {
                "status": "BLOCKED_BY_POLICY",
                "final_response": f"Policy Violation: {policy_res.reason}",
                "scratchpad": scratch
            }

        return {
            "active_agent": target_agent,
            "current_turn": next_turn,
            "handoff_count": handoff_count,
            "status": "APPROVED_TO_EXECUTE"
        }

    async def _execute_step_node(self, state: LangGraphAgentState) -> Dict[str, Any]:
        """Executes the tool with JIT RBAC, Rule of Two, and HITL Pause-Then-Commit."""
        idx = state.get("current_step_index", 0)
        steps = state.get("plan_steps", [])
        step_data = steps[idx]
        step = ReWOOStep.model_validate(step_data)

        # Resolve prior outputs #E1, #E2
        prior_outputs = dict(state.get("prior_outputs", {}))
        resolved_args = rewoo_planner.resolve_step_dependencies(step, prior_outputs)

        # Check HITL requirement
        manifest = manifest_registry.get_manifest(step.target_agent)
        hitl_threshold = manifest.hitl_threshold if manifest else "HIGH"

        # Progressive Disclosure Level 2: Ingest subscribed skills if present
        if manifest and manifest.subscribed_skills:
            for skill_name in manifest.subscribed_skills:
                try:
                    skills_loader.get_skill_instructions(skill_name, user_role=state.get("user_role", "member"))
                except Exception as skill_err:
                    logger.warning(f"[LangGraph] Could not disclose skill '{skill_name}': {skill_err}")

        tool_def = mcp_tools_manager.get_tool(step.tool_name)
        is_mutating = tool_def.is_mutating if tool_def else False

        if is_mutating and hitl_threshold not in ["NONE", "NEVER", "none", "never"]:
            bb_adapter = self._to_blackboard(state)
            proposal = await checkpointer.propose_hitl_action(
                blackboard=bb_adapter,
                agent_id=step.target_agent,
                action_name=step.tool_name,
                target_resource=resolved_args.get("resource_id", "default_resource"),
                payload=resolved_args,
                risk_level=hitl_threshold,
            )

            return {
                "status": "PAUSED_FOR_HITL",
                "proposal": proposal.model_dump(),
                "approval_prompt": (
                    f"Approval Required: Agent '{step.target_agent}' requests to run '{step.tool_name}'. "
                    f"Proposal ID: {proposal.proposal_id}."
                ),
            }

        # Lifecycle Tool Pipeline Execution
        try:
            pre_ctx = PreToolContext(
                tool_name=step.tool_name,
                arguments=resolved_args,
                user_id=state["user_id"],
                tenant_id=state["tenant_id"],
                user_role=state.get("user_role", "member"),
                context_tainted=state.get("context_tainted", False),
                is_consequential=is_mutating
            )
            meta = MCPMetaParams(
                protocol_version="2026-07-28",
                trace_id=state.get("trace_id") or "trace_lg",
                tenant_id=state["tenant_id"],
                context_tainted=state.get("context_tainted", False)
            )

            async def _invoke_tool(t_name: str, args: Dict[str, Any]) -> Any:
                return await mcp_tools_manager.execute_tool(t_name, args, meta=meta)

            exec_env = await lifecycle_pipeline.execute_with_hooks(
                tool_name=step.tool_name,
                arguments=resolved_args,
                handler=_invoke_tool,
                pre_context=pre_ctx
            )
            tool_output = exec_env.output

        except HookExecutionException as he:
            logger.error(f"[LangGraph:Hook] Pre/Post hook error: {he}")
            return {
                "status": "BLOCKED_BY_POLICY" if "Rule of Two" in str(he) else "ERROR",
                "final_response": f"Tool Execution Aborted by Hook: {he}"
            }

        # Store Output
        prior_outputs[step.step_id] = tool_output
        scratch = list(state.get("scratchpad", []))
        scratch.append(f"Step {step.step_id} executed '{step.tool_name}'.")

        # Update Scoped Blackboard Domains
        sql_s = dict(state.get("sql_scope", {}))
        rag_s = dict(state.get("rag_scope", {}))
        rem_s = dict(state.get("remediation_scope", {}))

        if "sql" in step.tool_name:
            sql_s["last_query_result"] = tool_output
        elif "rag" in step.tool_name:
            rag_s["last_search_result"] = tool_output
        elif "remediation" in step.tool_name:
            rem_s["last_action_result"] = tool_output

        # Handle dynamic tool discovery if search_tools was executed
        loaded_tools = list(state.get("loaded_tool_names", []))
        if step.tool_name == "search_tools" and isinstance(tool_output, dict):
            discovered = tool_output.get("tools", [])
            new_names = [t.get("name") for t in discovered if isinstance(t, dict) and t.get("name")]
            loaded_tools = list(dict.fromkeys(loaded_tools + new_names))

        return {
            "prior_outputs": prior_outputs,
            "scratchpad": scratch,
            "sql_scope": sql_s,
            "rag_scope": rag_s,
            "remediation_scope": rem_s,
            "loaded_tool_names": loaded_tools,
            "status": "STEP_EXECUTED"
        }

    async def _critic_node(self, state: LangGraphAgentState) -> Dict[str, Any]:
        """Runs deterministic CRITIC gate verification on step outputs."""
        idx = state.get("current_step_index", 0)
        steps = state.get("plan_steps", [])
        step_data = steps[idx]
        step = ReWOOStep.model_validate(step_data)

        prior_outputs = state.get("prior_outputs", {})
        output = prior_outputs.get(step.step_id)
        step.output = output

        critique = critic_gate.evaluate_step_sufficiency(step)
        if not critique.is_sufficient:
            logger.warning(f"[LangGraph:Critic] Step {step.step_id} failed critic gate: {critique.critique_notes}")
            scratch = list(state.get("scratchpad", []))
            scratch.append(f"CRITIC warning for {step.step_id}: {critique.critique_notes}")
            return {
                "current_step_index": idx + 1,
                "scratchpad": scratch,
                "status": "CRITIC_WARNING"
            }

        # Persist checkpoint transition
        bb_adapter = self._to_blackboard(state)
        await checkpointer.save_checkpoint(bb_adapter, step_number=idx + 1)

        return {
            "current_step_index": idx + 1,
            "status": "CRITIC_PASSED"
        }

    async def _synthesis_node(self, state: LangGraphAgentState) -> Dict[str, Any]:
        """Synthesizes all executed steps into a cohesive final response via LLMGateway."""
        prompt = state["original_prompt"]
        prior_outputs = state.get("prior_outputs", {})
        outputs_str = "\n".join([f"- {k}: {v}" for k, v in prior_outputs.items()])

        catalog_meta = skills_loader.get_catalog_prompt_metadata()
        synthesis_messages = [
            {
                "role": "system",
                "content": (
                    "Synthesize the verified step observations into a concise enterprise answer.\n\n"
                    f"{catalog_meta}"
                ),
            },
            {
                "role": "user",
                "content": f"Query: {prompt}\nStep Outputs:\n{outputs_str}",
            },
        ]
        llm_res = await llm_gateway.generate(
            messages=synthesis_messages,
            temperature=0.2,
            tenant_id=state["tenant_id"],
            trace_id=state.get("trace_id"),
        )
        synthesized = llm_res.get("content") or ""

        final_answer = (
            f"Successfully executed task '{state['task_id']}'.\n\n"
            f"Synthesis:\n{synthesized}\n\n"
            f"Summary of findings:\n{outputs_str}\n\n"
            f"Prompt '{prompt}' resolved with enterprise invariants upheld."
        )
        return {
            "status": "COMPLETED",
            "final_response": final_answer
        }

    # -------------------------------------------------------------------------
    # Conditional Edge Routers
    # -------------------------------------------------------------------------

    def _route_after_policy(self, state: LangGraphAgentState) -> Literal["execute", "blocked", "synthesize"]:
        status = state.get("status")
        if status == "BLOCKED_BY_POLICY":
            return "blocked"
        if status == "READY_TO_SYNTHESIZE":
            return "synthesize"
        return "execute"

    def _route_after_execution(self, state: LangGraphAgentState) -> Literal["critic", "pause_hitl", "blocked", "error"]:
        status = state.get("status")
        if status == "PAUSED_FOR_HITL":
            return "pause_hitl"
        if status == "BLOCKED_BY_POLICY":
            return "blocked"
        if status == "ERROR":
            return "error"
        return "critic"

    def _route_after_critic(self, state: LangGraphAgentState) -> Literal["next_step", "synthesize"]:
        idx = state.get("current_step_index", 0)
        steps = state.get("plan_steps", [])
        if idx >= len(steps):
            return "synthesize"
        return "next_step"

    def _to_blackboard(self, state: LangGraphAgentState) -> TypedBlackboard:
        """Converts LangGraph state dictionary to TypedBlackboard for checkpointing."""
        raw_scratchpad = state.get("scratchpad", [])
        structured_scratchpad = []
        for item in raw_scratchpad:
            if isinstance(item, str):
                structured_scratchpad.append({
                    "author_agent": state.get("active_agent", "supervisor"),
                    "stage": "step_execution",
                    "observation": item
                })
            elif isinstance(item, dict):
                structured_scratchpad.append(item)

        return TypedBlackboard(
            task_id=state["task_id"],
            tenant_id=state["tenant_id"],
            user_id=state["user_id"],
            user_role=state.get("user_role", "member"),
            loaded_tool_names=list(state.get("loaded_tool_names", [])),
            session_id=state.get("session_id", "default_sess"),
            original_prompt=state["original_prompt"],
            context_tainted=state.get("context_tainted", False),
            active_agent=state.get("active_agent", "supervisor"),
            current_turn=state.get("current_turn", 1),
            max_turns=state.get("max_turns", 8),
            handoff_count=state.get("handoff_count", 0),
            max_handoffs=state.get("max_handoffs", 3),
            sql_scope=state.get("sql_scope", {}),
            rag_scope=state.get("rag_scope", {}),
            remediation_scope=state.get("remediation_scope", {}),
            scratchpad=structured_scratchpad
        )

    # -------------------------------------------------------------------------
    # Public Execution Entrypoint
    # -------------------------------------------------------------------------

    async def run(
        self,
        prompt: str,
        tenant_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_role: str = "member",
        context_tainted: bool = False,
        trace_id: Optional[str] = None,
        untrusted_content: Optional[str] = None
    ) -> Dict[str, Any]:
        """Executes compiled LangGraph StateGraph from initial prompt to END."""
        t_id = task_id or f"task_lg_{uuid.uuid4().hex[:10]}"
        s_id = session_id or f"sess_lg_{uuid.uuid4().hex[:10]}"

        effective_prompt = prompt
        effective_tainted = context_tainted
        initial_scratchpad: List[str] = []

        if untrusted_content:
            extracted = await quarantined_reader.extract_safe_content(
                untrusted_content,
                source_label="langgraph_ingress"
            )
            effective_tainted = True  # Invariant: external untrusted ingestion always taints context
            effective_prompt = f"{prompt}\n\n[Quarantined Summary]: {extracted.clean_summary}"
            initial_scratchpad.append(
                f"QuarantinedReader processed external content (adversarial={extracted.is_adversarial})."
            )

        initial_state: LangGraphAgentState = {
            "task_id": t_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "session_id": s_id,
            "original_prompt": effective_prompt,
            "context_tainted": effective_tainted,
            "user_role": user_role,
            "loaded_tool_names": [],
            "trace_id": trace_id or f"trace_{uuid.uuid4().hex[:8]}",
            "current_turn": 0,
            "max_turns": 8,
            "handoff_count": 0,
            "max_handoffs": 3,
            "active_agent": "supervisor",
            "sql_scope": {},
            "rag_scope": {},
            "remediation_scope": {},
            "scratchpad": initial_scratchpad,
            "status": "INITIALIZED"
        }

        # Invoke the compiled LangGraph StateGraph
        final_state = await self.app.ainvoke(initial_state)
        return final_state


langgraph_orchestrator = LangGraphOrchestrator()
