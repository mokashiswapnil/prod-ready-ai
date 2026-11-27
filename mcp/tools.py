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
