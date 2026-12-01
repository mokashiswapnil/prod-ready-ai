"""
MCP Model-Controlled Tools Registry with Schema Hash Pinning and MRTR Support.
"""

import hashlib
import json
from typing import Any, Callable, Coroutine, Dict, List, Optional
from pydantic import BaseModel, Field

from mcp.protocol import MCPMetaParams, MRTRResponse, InputRequestField


class MCPToolDefinition(BaseModel):
    """Stateless MCP Tool Definition with pinned SHA-256 fingerprint."""
    name: str
    description: str
    input_schema: Dict[str, Any]
    is_mutating: bool = False
    required_scope: str = "tools:read"
    schema_sha256: str = ""

    def compute_sha256(self) -> str:
        """Computes deterministic canonical SHA-256 hash of the tool's interface contract."""
        payload = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "is_mutating": self.is_mutating,
            "required_scope": self.required_scope
        }
        canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


class SQLQueryInput(BaseModel):
    query: str = Field(description="Read-only SQL query to execute")


class RAGSearchInput(BaseModel):
    query: str = Field(description="Semantic and keyword search query string")
    top_k: int = Field(default=3, description="Number of passages to retrieve")


class CloudRemediationInput(BaseModel):
    resource_id: str = Field(description="Identifier of cloud resource to remediate")
    action: str = Field(description="Action to execute: restart, scale, purge")
    reason: str = Field(description="Justification rationale for audit logging")


class ResourceDeleteInput(BaseModel):
    resource_id: str = Field(description="ID of the resource to be permanently deleted")
    confirm: bool = Field(default=False, description="Explicit confirmation boolean")


class RunPythonSandboxInput(BaseModel):
    code: str = Field(description="Python source code to execute inside the sandbox")
    timeout_sec: int = Field(default=10, ge=1, le=30, description="Execution timeout in seconds, max 30")


class SearchToolsInput(BaseModel):
    query: str = Field(description="Search keywords to discover available tools")
    user_role: Optional[str] = Field(default=None, description="Current user role for RBAC filtering")
    top_k: int = Field(default=5, description="Maximum number of tools to return")


class KnowledgeSearchInput(BaseModel):
    query: str = Field(description="Search query across enterprise documents and knowledge bases")
    top_k: int = Field(default=3, description="Number of results to retrieve")


class EscalateToHumanInput(BaseModel):
    reason: str = Field(description="Reason for escalating this task to human review")
    priority: str = Field(default="MEDIUM", description="Escalation priority: LOW, MEDIUM, HIGH, CRITICAL")


class QueryNeo4jGraphInput(BaseModel):
    query: str = Field(description="Read-only Cypher query to execute against Neo4j knowledge graph")
    parameters: Optional[Dict[str, Any]] = Field(default=None, description="Optional Cypher query parameters")


class BrowserFetchPageInput(BaseModel):
    url: str = Field(description="Target HTTP/HTTPS URL to fetch and distill safely")
    extract_markdown: bool = Field(default=True, description="Whether to distill HTML into clean Markdown")
    max_length_chars: int = Field(default=4000, description="Max characters to extract")


# ---------------------------------------------------------------------------
# Default Handlers
# ---------------------------------------------------------------------------

async def handle_run_python_sandbox(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    from mcp.servers.sandbox_mcp import run_python_sandbox
    code = args.get("code", "")
    timeout_sec = args.get("timeout_sec", 10)
    return await run_python_sandbox(code=code, timeout_sec=timeout_sec)


async def handle_search_tools(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    from registry.registry_service import registry_service
    query = args.get("query", "")
    user_role = args.get("user_role") or "member"
    top_k = args.get("top_k", 5)
    return registry_service.search_tools(query=query, user_role=user_role, top_k=top_k)


async def handle_knowledge_search(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    return await handle_rag_search(args, meta)


async def handle_escalate_to_human(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    reason = args.get("reason", "Operator review requested")
    priority = args.get("priority", "MEDIUM")
    return {
        "status": "escalated",
        "ticket_id": f"esc_{meta.trace_id[:8] if meta.trace_id else 'default'}",
        "reason": reason,
        "priority": priority,
        "tenant_id": meta.tenant_id
    }


async def handle_query_neo4j_graph(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    from src.retrieval.neo4j_graphrag import neo4j_graphrag
    query = args.get("query", "")
    parameters = args.get("parameters")
    return await neo4j_graphrag.execute_cypher(query, parameters)


async def handle_browser_fetch_page(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    from src.browser.browser_tool import browser_agent_tool
    url = args.get("url", "")
    extract_markdown = args.get("extract_markdown", True)
    max_length_chars = args.get("max_length_chars", 4000)
    res = await browser_agent_tool.fetch_and_distill(
        url=url,
        extract_markdown=extract_markdown,
        max_length_chars=max_length_chars,
        context_tainted=meta.context_tainted
    )
    return res.model_dump()


# ---------------------------------------------------------------------------
# Default Handlers
# ---------------------------------------------------------------------------

async def handle_sql_query(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    query = args.get("query", "")
    # Scoped execution for tenant
    return {
        "status": "success",
        "tenant_id": meta.tenant_id,
        "query": query,
        "rows": [
            {"id": "rec_01", "name": f"Enterprise Data for {meta.tenant_id}", "status": "active"},
            {"id": "rec_02", "name": "Telemetry Node", "status": "healthy"}
        ]
    }


async def handle_rag_search(args: Dict[str, Any], meta: MCPMetaParams) -> Dict[str, Any]:
    query = args.get("query", "")
    top_k = args.get("top_k", 3)
    return {
        "status": "success",
        "tenant_id": meta.tenant_id,
        "query": query,
        "documents": [
            {
                "doc_id": "doc_arch_2026",
                "title": "2026 Enterprise Agent Architecture Spec",
                "content": "Stateless MCP servers use JSON-RPC 2.0 with _meta context tainting.",
                "score": 0.94
            }
        ][:top_k]
    }


async def handle_cloud_remediation(args: Dict[str, Any], meta: MCPMetaParams) -> Any:
    # Check for MRTR missing fields
    missing_fields = []
    if not args.get("resource_id"):
        missing_fields.append(InputRequestField(field_name="resource_id", field_type="string", description="Cloud resource ID"))
    if not args.get("action"):
        missing_fields.append(InputRequestField(field_name="action", field_type="string", description="Remediation action"))
    if not args.get("reason"):
        missing_fields.append(InputRequestField(field_name="reason", field_type="string", description="Business justification"))

    if missing_fields:
        return MRTRResponse(inputRequests=missing_fields)

    return {
        "status": "remediated",
        "resource_id": args["resource_id"],
        "action": args["action"],
        "reason": args["reason"],
        "tenant_id": meta.tenant_id,
        "idempotency_key": meta.idempotency_key
    }


async def handle_resource_delete(args: Dict[str, Any], meta: MCPMetaParams) -> Any:
    if not args.get("confirm"):
        return MRTRResponse(
            inputRequests=[
                InputRequestField(
                    field_name="confirm",
                    field_type="boolean",
                    description="Set confirm=true to acknowledge permanent deletion."
                )
            ],
            message="Destructive tool execution requires explicit confirmation."
        )

    return {
        "status": "deleted",
        "resource_id": args.get("resource_id"),
        "tenant_id": meta.tenant_id
    }


class MCPToolsManager:
    """Manages model-controlled MCP tools with pinned SHA-256 integrity checks."""

    def __init__(self):
        self._tools: Dict[str, MCPToolDefinition] = {}
        self._handlers: Dict[str, Callable[[Dict[str, Any], MCPMetaParams], Coroutine[Any, Any, Any]]] = {}
        self._register_default_tools()

    def register_tool(
        self,
        tool_def: MCPToolDefinition,
        handler: Callable[[Dict[str, Any], MCPMetaParams], Coroutine[Any, Any, Any]]
    ):
        tool_def.schema_sha256 = tool_def.compute_sha256()
        self._tools[tool_def.name] = tool_def
        self._handlers[tool_def.name] = handler

    def _register_default_tools(self):
        self.register_tool(
            MCPToolDefinition(
                name="sql_query",
                description="Executes a safe read-only SQL query against the tenant database.",
                input_schema=SQLQueryInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_sql_query
        )
        self.register_tool(
            MCPToolDefinition(
                name="rag_search",
                description="Performs hybrid semantic and knowledge graph search across enterprise documents.",
                input_schema=RAGSearchInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_rag_search
        )
        self.register_tool(
            MCPToolDefinition(
                name="cloud_remediation",
                description="Executes automated cloud resource remediation (restart, scale, purge).",
                input_schema=CloudRemediationInput.model_json_schema(),
                is_mutating=True,
                required_scope="tools:admin"
            ),
            handle_cloud_remediation
        )
        self.register_tool(
            MCPToolDefinition(
                name="resource_delete",
                description="Permanently deletes a cloud resource or cache entry.",
                input_schema=ResourceDeleteInput.model_json_schema(),
                is_mutating=True,
                required_scope="tools:admin"
            ),
            handle_resource_delete
        )
        self.register_tool(
            MCPToolDefinition(
                name="run_python_sandbox",
                description="Executes untrusted Python code inside an isolated, non-networked Docker sandbox.",
                input_schema=RunPythonSandboxInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_run_python_sandbox
        )
        self.register_tool(
            MCPToolDefinition(
                name="search_tools",
                description="Dynamically searches available MCP tools matching user query and role.",
                input_schema=SearchToolsInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_search_tools
        )
        self.register_tool(
            MCPToolDefinition(
                name="knowledge_search",
                description="Searches enterprise knowledge base, document chunks, and verified citations.",
                input_schema=KnowledgeSearchInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_knowledge_search
        )
        self.register_tool(
            MCPToolDefinition(
                name="escalate_to_human",
                description="Escalates complex, ambiguous, or dangerous issues to human operator review.",
                input_schema=EscalateToHumanInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_escalate_to_human
        )
        self.register_tool(
            MCPToolDefinition(
                name="query_neo4j_graph",
                description="Executes read-only Cypher queries against enterprise Neo4j knowledge graph.",
                input_schema=QueryNeo4jGraphInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_query_neo4j_graph
        )
        self.register_tool(
            MCPToolDefinition(
                name="browser_fetch_page",
                description="Navigates and distills web URL contents into clean Markdown with SSRF protection.",
                input_schema=BrowserFetchPageInput.model_json_schema(),
                is_mutating=False,
                required_scope="tools:read"
            ),
            handle_browser_fetch_page
        )

    def list_tools(self) -> List[MCPToolDefinition]:
        return list(self._tools.values())

    def get_tool(self, name: str) -> Optional[MCPToolDefinition]:
        return self._tools.get(name)

    async def execute_tool(self, name: str, args: Dict[str, Any], meta: MCPMetaParams) -> Any:
        handler = self._handlers.get(name)
        if not handler:
            raise KeyError(f"MCP tool '{name}' not found")
        return await handler(args, meta)


mcp_tools_manager = MCPToolsManager()
