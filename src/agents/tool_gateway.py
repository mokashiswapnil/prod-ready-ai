"""
Module 5: Tool Gateway & Tenant-Scoped Execution Layer.

JS/TS Analogy:
    The Tool Gateway is equivalent to a secured RPC dispatcher / middleware wrapper in TypeScript:
    ```typescript
    export async function executeTool(toolName: string, rawArgs: unknown, context: RequestContext): Promise<ToolResponse> {
        try {
            const schema = registry.getSchema(toolName);
            const validated = schema.parse(rawArgs);
            // Invariant: Override tenantId with trusted server context
            validated.tenantId = context.tenantId;
            const res = await registry.getHandler(toolName)(validated);
            return { success: true, result: res };
        } catch (err) {
            return { success: false, errorMessage: err.message }; // Non-crashing
        }
    }
    ```
"""

import time
from typing import Dict, Any, Callable, Coroutine, List, Optional
from pydantic import BaseModel, ValidationError

from src.agents.contracts import ToolExecutionRequest, ToolExecutionResponse, ToolDefinition
from src.security.context import get_current_context, RequestContext
from src.security.sanitizer import SecuritySanitizer

# [WHY WE CHOSE THIS]:
# LLMs are untrusted agents. Allowing an LLM to supply `tenant_id` in tool arguments creates
# instant cross-tenant privilege escalation (IDOR).
# The Tool Gateway intercepts all invocations, injects authenticated tenant context, sanitizes
# SQL inputs, and catches exceptions internally to prevent agent runtime crashes.


class ToolGateway:
    """Production gateway managing tool registry, input validation, and execution safety."""

    def __init__(self):
        """
        Initializes an empty tool gateway registry for tools and handlers.
        """
        self._registry: Dict[str, Dict[str, Any]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        schema: type[BaseModel],
        handler: Callable[..., Coroutine[Any, Any, Any]],
        is_destructive: bool = False,
        required_role: str = "member"
    ):
        """
        Registers a typed tool handler with schema and safety flags.

        Args:
            name (str): Parameter for name.
            description (str): Parameter for description.
            schema (type[BaseModel]): Parameter for schema.
            handler (Callable[..., Coroutine[Any, Any, Any]]): Parameter for handler.
            is_destructive (bool): Parameter for is destructive. (default: False)
            required_role (str): Parameter for required role. (default: 'member')
        """
        self._registry[name] = {
            "definition": ToolDefinition(
                name=name,
                description=description,
                parameters_schema=schema.model_json_schema(),
                is_destructive=is_destructive,
                required_role=required_role
            ),
            "schema": schema,
            "handler": handler,
            "is_destructive": is_destructive,
            "required_role": required_role
        }

    def get_tool_definitions(self) -> Dict[str, ToolDefinition]:
        """
        Returns a dictionary mapping tool names to their serializable JSON schemas.

        Returns:
            Dict[str, ToolDefinition]: Structured dictionary containing execution metadata or results.
        """
        return {k: v["definition"] for k, v in self._registry.items()}

    def retrieve_relevant_tools(self, query: str, top_k: int = 3) -> List[ToolDefinition]:
        """
        Step 8: Dynamic Tool Retrieval.

        If platform defines >20 tools, vector/lexical search tool descriptions to inject ONLY
        the top-3 relevant schemas into the prompt, preventing context bloat and tool distraction.
        JS/TS Analogy:
        `tools.filter(t => matchesIntent(query, t.description)).slice(0, topK)`

        Args:
            query (str): The natural language query or instruction string.
            top_k (int): Maximum number of candidate records or items to retrieve. (default: 3)

        Returns:
            List[ToolDefinition]: List of matched items, processed chunks, or evaluation results.
        """
        if len(self._registry) <= top_k:
            return list(self.get_tool_definitions().values())

        q_tokens = set(query.lower().split())
        scored_tools = []
        for name, meta in self._registry.items():
            desc = meta["definition"].description.lower()
            overlap = sum(1 for token in q_tokens if token in desc or token in name.lower())
            scored_tools.append((overlap, meta["definition"]))

        scored_tools.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored_tools[:top_k]]

    def is_destructive(self, tool_name: str) -> bool:
        """
        Checks if a registered tool is marked destructive, requiring Human-In-The-Loop approval.

        Args:
            tool_name (str): Parameter for tool name.

        Returns:
            bool: True if the is destructive operation succeeded/evaluated positive, False otherwise.
        """
        tool_entry = self._registry.get(tool_name)
        return tool_entry["is_destructive"] if tool_entry else False

    async def execute(self, request: ToolExecutionRequest) -> ToolExecutionResponse:
        """
        Executes a registered tool securely:

        1. Checks tool existence.
        2. Idempotency Key check: if provided, skips duplicate billing/mutations.
        3. Validates parameters against Pydantic schema.
        4. Enforces tenant injection from RequestContext (overriding LLM args).
        5. Validates SQL injection filters if applicable.
        6. Encapsulates all execution exceptions into graceful error responses.

        Args:
            request (ToolExecutionRequest): HTTP request object or incoming endpoint payload model.

        Returns:
            ToolExecutionResponse: Instance of `ToolExecutionResponse`.
        """
        start_time = time.time()
        tool_name = request.tool_name

        if tool_name not in self._registry:
            return ToolExecutionResponse(
                success=False,
                tool_name=tool_name,
                error_message=f"Tool '{tool_name}' is not registered in Gateway.",
                execution_time_ms=(time.time() - start_time) * 1000
            )

        # 1. Fetch authenticated context (never trust LLM args)
        try:
            ctx: RequestContext = get_current_context()
        except RuntimeError:
            ctx = RequestContext(tenant_id="default_tenant", user_id="system_user")

        # 2. Tool Idempotency Key Check (Step 8 requirement)
        # Prevents duplicate operations/billing during network retries
        if request.idempotency_key:
            from src.core.redis_client import redis_manager
            import json
            idemp_key = f"idempotency:{ctx.tenant_id}:{tool_name}:{request.idempotency_key}"
            cached_result = await redis_manager.client.get(idemp_key)
            if cached_result:
                try:
                    parsed_result = json.loads(cached_result)
                    return ToolExecutionResponse(
                        success=True,
                        tool_name=tool_name,
                        result=parsed_result,
                        execution_time_ms=(time.time() - start_time) * 1000,
                        cached_idempotent=True
                    )
                except Exception:
                    pass

        tool_meta = self._registry[tool_name]
        schema = tool_meta["schema"]
        handler = tool_meta["handler"]

        # 3. Schema Validation
        try:
            raw_args = dict(request.arguments)
            # CRITICAL SECURITY INVARIANT: Force tenant_id override from context
            raw_args["tenant_id"] = ctx.tenant_id

            validated_args = schema(**raw_args)
        except ValidationError as val_err:
            return ToolExecutionResponse(
                success=False,
                tool_name=tool_name,
                error_message=f"Schema validation failed: {str(val_err)}",
                execution_time_ms=(time.time() - start_time) * 1000
            )

        # 4. SQL Injection check if query attribute exists
        if hasattr(validated_args, "query") and isinstance(getattr(validated_args, "query"), str):
            if not SecuritySanitizer.validate_sql_input(getattr(validated_args, "query")):
                return ToolExecutionResponse(
                    success=False,
                    tool_name=tool_name,
                    error_message="Security Violation: Dangerous SQL injection syntax detected in query.",
                    execution_time_ms=(time.time() - start_time) * 1000
                )

        # 5. Safe Non-Crashing Execution
        try:
            result = await handler(validated_args)

            # Persist Idempotency result in Redis with 24hr TTL
            if request.idempotency_key:
                from src.core.redis_client import redis_manager
                import json
                idemp_key = f"idempotency:{ctx.tenant_id}:{tool_name}:{request.idempotency_key}"
                try:
                    await redis_manager.client.set(idemp_key, json.dumps(result), ex=86400)
                except Exception:
                    pass

            return ToolExecutionResponse(
                success=True,
                tool_name=tool_name,
                result=result,
                execution_time_ms=(time.time() - start_time) * 1000,
                cached_idempotent=False
            )
        except Exception as e:
            # Non-crashing error encapsulation
            return ToolExecutionResponse(
                success=False,
                tool_name=tool_name,
                error_message=f"Execution error in tool '{tool_name}': {str(e)}",
                execution_time_ms=(time.time() - start_time) * 1000
            )


tool_gateway = ToolGateway()
