"""
Safe Parallel Tool Execution Layer.
Executes multiple concurrent tool invocations using asyncio.gather with per-tool timeouts.
"""

import asyncio
import logging
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("gateway.parallel")


class ToolInvocation(BaseModel):
    """Specification of an individual tool call to execute concurrently."""
    tool_id: str
    tool_name: str
    arguments: Dict[str, Any]
    timeout_seconds: float = Field(default=10.0, description="Per-tool execution timeout cap")


class ToolExecutionEnvelope(BaseModel):
    """Safe execution result envelope containing outcome, latency, and sanitized outputs."""
    tool_id: str
    tool_name: str
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    timed_out: bool = False


class SafeParallelExecutor:
    """Executes multiple tool calls concurrently with isolated error boundaries and timeouts."""

    @staticmethod
    async def _execute_single(
        invocation: ToolInvocation,
        handler: Callable[[str, Dict[str, Any]], Coroutine[Any, Any, Any]]
    ) -> ToolExecutionEnvelope:
        start_time = time.time()
        try:
            result = await asyncio.wait_for(
                handler(invocation.tool_name, invocation.arguments),
                timeout=invocation.timeout_seconds
            )
            duration_ms = (time.time() - start_time) * 1000.0
            return ToolExecutionEnvelope(
                tool_id=invocation.tool_id,
                tool_name=invocation.tool_name,
                success=True,
                result=result,
                execution_time_ms=duration_ms,
                timed_out=False
            )
        except asyncio.TimeoutError:
            duration_ms = (time.time() - start_time) * 1000.0
            logger.warning(
                f"Tool '{invocation.tool_name}' ({invocation.tool_id}) timed out after {invocation.timeout_seconds}s"
            )
            return ToolExecutionEnvelope(
                tool_id=invocation.tool_id,
                tool_name=invocation.tool_name,
                success=False,
                error=f"Execution timed out after {invocation.timeout_seconds} seconds",
                execution_time_ms=duration_ms,
                timed_out=True
            )
        except Exception as exc:
            duration_ms = (time.time() - start_time) * 1000.0
            logger.error(f"Tool '{invocation.tool_name}' ({invocation.tool_id}) failed: {exc}", exc_info=True)
            return ToolExecutionEnvelope(
                tool_id=invocation.tool_id,
                tool_name=invocation.tool_name,
                success=False,
                error=str(exc),
                execution_time_ms=duration_ms,
                timed_out=False
            )

    @classmethod
    async def execute_parallel(
        cls,
        invocations: List[ToolInvocation],
        handler: Callable[[str, Dict[str, Any]], Coroutine[Any, Any, Any]]
    ) -> List[ToolExecutionEnvelope]:
        """
        Executes all invocations in parallel without cancelling peers if one fails.
        """
        if not invocations:
            return []

        tasks = [cls._execute_single(inv, handler) for inv in invocations]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        return list(results)
