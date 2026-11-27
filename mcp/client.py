"""
Stateless MCP Client with Dual-Era Fallback & MRTR Handling.
Conforms to 2026-07-28 Spec, handles MRTR input_required flows, and adapts
to legacy servers with X-Session-ID headers if needed.
"""

import httpx
import logging
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

from mcp.protocol import (
    JSONRPCRequest,
    JSONRPCResponse,
    MCPMetaParams,
    MRTRResponse,
)

logger = logging.getLogger("mcp.client")


class MCPClientResponse(BaseModel):
    success: bool
    data: Optional[Any] = None
    is_mrtr_input_required: bool = False
    mrtr_fields: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    legacy_mode_used: bool = False


class StatelessMCPClient:
    """Production client invoking Stateless MCP endpoints."""

    def __init__(self, endpoint_url: str = "http://localhost:8000/mcp", timeout_seconds: float = 15.0):
        self.endpoint_url = endpoint_url
        self.timeout_seconds = timeout_seconds

    async def discover(self) -> Dict[str, Any]:
        """Invokes server/discover to inspect capabilities and schema hashes."""
        req = JSONRPCRequest(
            id="disc_01",
            method="server/discover",
            params={}
        )
        res = await self._send_request(req)
        return res.data or {}

    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        meta: Optional[MCPMetaParams] = None,
        legacy_session_id: Optional[str] = None
    ) -> MCPClientResponse:
        """
        Calls a model-controlled tool. Uses 2026 _meta if provided,
        or falls back to legacy X-Session-ID headers if requested.
        """
        params: Dict[str, Any] = {
            "name": tool_name,
            "arguments": arguments
        }

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Mcp-Method": "tools/call",
            "Mcp-Name": tool_name
        }

        use_legacy = False
        if meta:
            params["_meta"] = meta.model_dump()
        elif legacy_session_id:
            use_legacy = True
            headers["X-Session-ID"] = legacy_session_id
            params["session_id"] = legacy_session_id

        req = JSONRPCRequest(
            id=f"call_{tool_name}",
            method="tools/call",
            params=params
        )

        return await self._send_request(req, headers=headers, legacy_mode_used=use_legacy)

    async def _send_request(
        self,
        rpc_req: JSONRPCRequest,
        headers: Optional[Dict[str, str]] = None,
        legacy_mode_used: bool = False
    ) -> MCPClientResponse:
        hdrs = headers or {"Content-Type": "application/json"}

        # Invariant: Never initiate server-to-client sampling
        if rpc_req.method.startswith("sampling"):
            raise ValueError("Forbidden: Sampling is disabled under Stateless MCP 2026-07-28 spec.")

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            try:
                resp = await client.post(self.endpoint_url, json=rpc_req.model_dump(), headers=hdrs)
                body = resp.json()
                rpc_resp = JSONRPCResponse.model_validate(body)

                if rpc_resp.error:
                    return MCPClientResponse(
                        success=False,
                        error=rpc_resp.error.message,
                        legacy_mode_used=legacy_mode_used
                    )

                result_data = rpc_resp.result
                # Check for MRTR
                if isinstance(result_data, dict) and result_data.get("resultType") == "input_required":
                    return MCPClientResponse(
                        success=True,
                        data=result_data,
                        is_mrtr_input_required=True,
                        mrtr_fields=result_data.get("inputRequests", []),
                        legacy_mode_used=legacy_mode_used
                    )

                return MCPClientResponse(
                    success=True,
                    data=result_data,
                    legacy_mode_used=legacy_mode_used
                )

            except Exception as exc:
                logger.error(f"MCP client invocation error: {exc}")
                return MCPClientResponse(
                    success=False,
                    error=str(exc),
                    legacy_mode_used=legacy_mode_used
                )


mcp_client = StatelessMCPClient()
