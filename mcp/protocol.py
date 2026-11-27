"""
MCP JSON-RPC 2.0 Protocol Models (2026-07-28 Spec).
"""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class MCPMetaParams(BaseModel):
    """
    Mandatory metadata header required on every MCP invocation.
    Guarantees isolation across horizontal stateless worker nodes.
    """
    protocol_version: str = Field(default="2026-07-28", description="MCP Specification version")
    trace_id: str = Field(description="W3C traceparent or distributed trace identifier")
    tenant_id: str = Field(description="Tenant isolation boundary")
    user_id: Optional[str] = Field(default="system")
    context_tainted: bool = Field(default=False, description="Flag indicating context was influenced by untrusted input")
    idempotency_key: Optional[str] = Field(default=None, description="Client-generated key for mutating calls")


class InputRequestField(BaseModel):
    """Specification of missing required argument for Multi Round-Trip Requests (MRTR)."""
    field_name: str
    field_type: str
    description: str
    required: bool = True


class MRTRResponse(BaseModel):
    """
    Multi Round-Trip Request (MRTR) payload.
    Emitted when an agent needs additional scope, user authorization, or missing parameters.
    """
    resultType: str = "input_required"
    inputRequests: List[InputRequestField]
    message: str = "Additional arguments or permissions are required to execute this tool."


class JSONRPCRequest(BaseModel):
    """Stateless JSON-RPC 2.0 Request."""
    jsonrpc: str = Field(default="2.0")
    id: Union[str, int]
    method: str = Field(description="e.g. tools/call, tools/list, resources/read, resources/list, prompts/get")
    params: Dict[str, Any] = Field(default_factory=dict)


class JSONRPCError(BaseModel):
    """Stateless JSON-RPC 2.0 Error envelope."""
    code: int
    message: str
    data: Optional[Any] = None


class JSONRPCResponse(BaseModel):
    """Stateless JSON-RPC 2.0 Response."""
    jsonrpc: str = Field(default="2.0")
    id: Union[str, int]
    result: Optional[Any] = None
    error: Optional[JSONRPCError] = None
