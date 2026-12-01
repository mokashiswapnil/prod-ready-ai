"""
Comprehensive Lifecycle Hook Pipeline.
Explicit PreToolUse, PostToolUse, OnError, and OnStop execution engine.
"""

import logging
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional
from pydantic import BaseModel

from hooks.pre_tool import PreToolHook, PreToolContext, PreToolDecision
from hooks.post_tool import PostToolHook, PostToolContext, PostToolResult

logger = logging.getLogger("hooks.lifecycle")


class HookExecutionException(Exception):
    """Raised when PreTool security assertion fails or blocks execution."""
    def __init__(self, message: str, decision: PreToolDecision):
        super().__init__(message)
        self.decision = decision


class LifecycleExecutionResult(BaseModel):
    """Result returned by the lifecycle pipeline wrapping tool execution."""
    success: bool
    tool_name: str
    output: Any
    pre_decision: PreToolDecision
    post_result: Optional[PostToolResult] = None
    execution_time_ms: float = 0.0
    error: Optional[str] = None


class LifecycleHookPipeline:
    """
    Orchestrates the entire tool lifecycle:
    PreToolUse -> Tool Invocation -> PostToolUse -> OnError -> OnStop.
    """

    def __init__(
        self,
        on_error_hooks: Optional[List[Callable[[str, Exception, Dict[str, Any]], Coroutine[Any, Any, None]]]] = None,
        on_stop_hooks: Optional[List[Callable[[str, Dict[str, Any]], Coroutine[Any, Any, None]]]] = None
    ):
        self._on_error_hooks = on_error_hooks or []
        self._on_stop_hooks = on_stop_hooks or []

    async def execute_with_hooks(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        handler: Callable[[str, Dict[str, Any]], Coroutine[Any, Any, Any]],
        pre_context: PreToolContext,
        allowlisted_domains: Optional[List[str]] = None
    ) -> LifecycleExecutionResult:
        """
        Executes a tool call wrapped safely within deterministic pre and post lifecycle hooks.
        """
        start_time = time.time()

        # 1. PreToolUse Hook (JIT Auth & Meta's Rule of Two)
        pre_decision = await PreToolHook.evaluate(pre_context)
        if not pre_decision.allowed:
            logger.warning(f"PreToolUse blocked '{tool_name}': {pre_decision.reason}")
            raise HookExecutionException(
                message=pre_decision.reason or "PreTool assertion blocked execution",
                decision=pre_decision
            )

        # 1.1 Confidence-Based HITL Gate (System 1 Jev Model Risk Evaluation)
        # Evaluates mutating tools after deterministic RBAC and Meta's Rule of Two
        if pre_context.is_consequential:
            from gateway.system_one_jev import system_one_gateway
            from hooks.hitl import interrupt

            tool_risk = await system_one_gateway.evaluate_tool_risk(
                tool_name=tool_name,
                tool_args=arguments,
                context_tainted=pre_context.context_tainted,
                trace_id=pre_context.token_claims.get("trace_id")
            )

            noul = tool_risk.exfiltration_risk_prob
            blast = tool_risk.blast_radius_score

            # 3-tier confidence routing:
            # - Auto-approve when blast_radius == "read_only_safe" and exfiltration_risk.noul < 0.20
            # - Trigger hitl.py (interrupt()) when exfiltration_risk >= 0.20 OR blast == "irreversible_financial_or_prod_change" OR (0.35 <= noul <= 0.75)
            should_interrupt = (
                noul >= 0.20
                or blast == "irreversible_financial_or_prod_change"
                or (0.35 <= noul <= 0.75)
            )

            if should_interrupt:
                logger.warning(
                    f"[System1:ToolGuard] Mutating tool '{tool_name}' triggered HITL interrupt: "
                    f"exfil_noul={noul:.2f}, blast_radius={blast}"
                )
                await interrupt(
                    task_id=pre_context.token_claims.get("task_id", "task_lifecycle"),
                    tenant_id=pre_context.tenant_id,
                    action_name=tool_name,
                    target_resource=arguments.get("resource_id", "global_resource"),
                    payload=arguments,
                    permissions_touched=[pre_context.required_scope or "tools:operator"],
                    blast_radius=blast.upper(),
                    reason=f"System 1 Jev Risk Gate: exfiltration_prob={noul:.2f}, blast_radius={blast}"
                )

        # 2. Tool Execution with Error Handling
        try:
            raw_result = await handler(tool_name, arguments)
        except Exception as exc:
            duration_ms = (time.time() - start_time) * 1000.0
            logger.error(f"Error during tool '{tool_name}' execution: {exc}")
            
            # Fire OnError hooks
            for err_hook in self._on_error_hooks:
                try:
                    await err_hook(tool_name, exc, arguments)
                except Exception as hook_err:
                    logger.error(f"OnError hook failed: {hook_err}")

            return LifecycleExecutionResult(
                success=False,
                tool_name=tool_name,
                output=None,
                pre_decision=pre_decision,
                execution_time_ms=duration_ms,
                error=str(exc)
            )

        # 3. PostToolUse Hook (Scrubbing, Image Stripping, Observation Masking)
        post_ctx = PostToolContext(
            tool_name=tool_name,
            raw_result=raw_result,
            tenant_id=pre_context.tenant_id,
            user_id=pre_context.user_id,
            trace_id=pre_context.token_claims.get("trace_id"),
            allowlisted_domains=allowlisted_domains or ["company.internal", "localhost"]
        )
        post_result = await PostToolHook.process(post_ctx)

        # Optional Skill Synthesis Hook for sandboxed script executions
        if tool_name == "run_python_sandbox":
            try:
                from hooks.skill_synthesizer import skill_synthesizer
                await skill_synthesizer.process(tool_name, arguments, raw_result)
            except Exception as synth_err:
                logger.warning(f"[Lifecycle] Skill synthesizer warning: {synth_err}")

        duration_ms = (time.time() - start_time) * 1000.0

        # 4. Fire OnStop hooks
        for stop_hook in self._on_stop_hooks:
            try:
                await stop_hook(tool_name, {"duration_ms": duration_ms, "success": True})
            except Exception as stop_err:
                logger.error(f"OnStop hook failed: {stop_err}")

        return LifecycleExecutionResult(
            success=True,
            tool_name=tool_name,
            output=post_result.sanitized_output,
            pre_decision=pre_decision,
            post_result=post_result,
            execution_time_ms=duration_ms,
            error=None
        )


lifecycle_pipeline = LifecycleHookPipeline()
