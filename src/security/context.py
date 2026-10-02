"""
Request-Scoped Context Management.

JS/TS Analogy:
    `ContextVar` in Python is the direct counterpart to Node.js `AsyncLocalStorage`:
    ```typescript
    const requestContext = new AsyncLocalStorage<{ tenantId: string; userId: string }>();
    // Inside middleware:
    requestContext.run({ tenantId, userId }, () => next());
    // Inside any deep service function:
    const { tenantId } = requestContext.getStore()!;
    ```
"""

from contextvars import ContextVar
from typing import Optional
from pydantic import BaseModel


class RequestContext(BaseModel):
    """ContextVar model propagating tenant ID, user ID, role, and trace IDs across async coroutines."""
    tenant_id: str
    user_id: str
    user_role: str = "member"
    trace_id: Optional[str] = None
    session_id: Optional[str] = None


# [WHY WE CHOSE THIS]:
# ContextVars maintain execution-context state across concurrent asyncio coroutines without
# polluting function signatures with explicit tenant_id/user_id arguments (avoiding parameter drilling).
_request_context: ContextVar[Optional[RequestContext]] = ContextVar("request_context", default=None)


def set_current_context(ctx: RequestContext):
    """
    Sets the request-scoped context for the current async execution branch.

    Args:
        ctx (RequestContext): Parameter for ctx.
    """
    _request_context.set(ctx)


def get_current_context() -> RequestContext:
    """
    Retrieves the request-scoped context, throwing an error if accessed outside a request.

    Returns:
        RequestContext: Instance of `RequestContext`.

    Raises:
        RuntimeError: If an error or invalid state occurs during execution.
    """
    ctx = _request_context.get()
    if ctx is None:
        raise RuntimeError("No active RequestContext found. Ensure the request passed through Auth middleware.")
    return ctx
