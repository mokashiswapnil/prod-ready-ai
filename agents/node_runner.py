"""
Universal LLM Invocation Node Runner with Dynamic Tool Binding & JIT RBAC.
Starts every run with CORE_TOOLS + state["loaded_tool_names"] and re-verifies live RBAC per turn.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from agents.state import BlackboardState, deduplicate_tool_names
from control_plane.policy_engine import policy_engine, PolicyCheckContext
from control_plane import manifest_registry
from mcp.tools import mcp_tools_manager
from mcp.protocol import MCPMetaParams
from skills.loader import skills_loader

logger = logging.getLogger("agents.node_runner")

# Universal core primitives always available at run initiation
CORE_TOOLS: List[str] = [
    "run_python_sandbox",
    "search_tools",
    "knowledge_search",
    "escalate_to_human"
]


class LLMNodeRunner:
    """
    Orchestrates turn-level LLM invocations with dynamic tool discovery and live RBAC binding.
    """

    @classmethod
    def build_system_prompt(
        cls,
        base_prompt: str = "You are an enterprise AI assistant.",
        agent_id: Optional[str] = None,
        user_role: str = "member"
    ) -> str:
        """
        Constructs system prompt with Progressive Disclosure Level 1 & 2.
        Level 1: Lightweight catalog of all available domain skills.
        Level 2: Full SOP instructions for any subscribed skills of the agent.
        """
        parts = [base_prompt]
        catalog = skills_loader.get_catalog_prompt_metadata()
        parts.append(catalog)

        if agent_id:
            manifest = manifest_registry.get_manifest(agent_id)
            if manifest and manifest.subscribed_skills:
                for skill_name in manifest.subscribed_skills:
                    try:
                        sop = skills_loader.get_skill_instructions(skill_name, user_role=user_role)
                        parts.append(f"\n### Active Subscribed Skill SOP ({skill_name}):\n{sop}")
                    except Exception as exc:
                        logger.warning(f"Failed to load subscribed skill '{skill_name}': {exc}")

        return "\n\n".join(parts)

    @classmethod
    def get_candidate_tools(
        cls,
        state: Optional[BlackboardState] = None,
        loaded_tools: Optional[List[str]] = None
    ) -> List[str]:
        """
        Calculates active candidate tools: CORE_TOOLS + loaded_tool_names (deduplicated).
        """
        if loaded_tools is None:
            if isinstance(state, dict):
                loaded_tools = state.get("loaded_tool_names", []) or []
            elif isinstance(state, list):
                loaded_tools = state
            else:
                loaded_tools = []
        return deduplicate_tool_names(CORE_TOOLS, loaded_tools)

    @classmethod
    async def filter_tools_by_live_rbac(
        cls,
        candidate_tool_names: List[str],
        state: BlackboardState
    ) -> List[Dict[str, Any]]:
        """
        Re-verifies live RBAC via control_plane/policy_engine.py on every turn
        before binding schemas to the LLM context.
        """
        tenant_id = state.get("tenant_id", "default_tenant")
        user_id = state.get("user_id", "default_user")
        session_id = state.get("session_id", "default_session")
        user_role = state.get("user_role", "member")
        context_tainted = state.get("context_tainted", False)

        authorized_tools: List[Dict[str, Any]] = []

        for tool_name in candidate_tool_names:
            tool_def = mcp_tools_manager.get_tool(tool_name)
            if not tool_def:
                continue

            policy_res = await policy_engine.evaluate_policy(
                PolicyCheckContext(
                    agent_id="node_runner",
                    tenant_id=tenant_id,
                    user_id=user_id,
                    session_id=session_id,
                    tool_name=tool_name,
                    is_consequential=tool_def.is_mutating,
                    context_tainted=context_tainted,
                    user_role=user_role
                )
            )

            if policy_res.allowed:
                authorized_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool_def.name,
                        "description": tool_def.description,
                        "parameters": tool_def.input_schema
                    }
                })
            else:
                logger.info(
                    f"[NodeRunner:RBAC] Tool '{tool_name}' blocked by policy for role '{user_role}': {policy_res.reason}"
                )

        return authorized_tools

    @classmethod
    async def execute_tool_with_state_delta(
        cls,
        tool_name: str,
        arguments: Dict[str, Any],
        state: Optional[BlackboardState] = None,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        user_role: Optional[str] = None,
        context_tainted: Optional[bool] = None,
        trace_id: Optional[str] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Executes tool and extracts state delta.
        Whenever 'search_tools' executes, extracts newly discovered tool names
        and returns them in {"loaded_tool_names": new_names} so they are immediately callable on the next turn.
        """
        st = state or {}
        t_id = tenant_id or st.get("tenant_id", "default_tenant")
        u_id = user_id or st.get("user_id", "default_user")
        tainted = context_tainted if context_tainted is not None else st.get("context_tainted", False)
        tr_id = trace_id or st.get("trace_id", "trace_node")

        meta = MCPMetaParams(
            trace_id=tr_id,
            tenant_id=t_id,
            user_id=u_id,
            context_tainted=tainted
        )

        result = await mcp_tools_manager.execute_tool(tool_name, arguments, meta)

        state_delta: Dict[str, Any] = {}

        if tool_name == "search_tools" and isinstance(result, dict):
            discovered = result.get("tools", [])
            new_tool_names = [t["name"] for t in discovered if isinstance(t, dict) and "name" in t]
            if new_tool_names:
                state_delta["loaded_tool_names"] = new_tool_names
                logger.info(
                    f"[NodeRunner] Discovered {len(new_tool_names)} new tools: {new_tool_names}. Emitting state delta."
                )

        return result, state_delta


node_runner = LLMNodeRunner()
