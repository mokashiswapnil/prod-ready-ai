"""
Stateless MCP Server (2026-07-28 Specification).
JSON-RPC 2.0 Endpoint with zero in-memory session state for horizontal autoscaling.
Enforces header inspection, metadata validation, server/discover, sampling rejection,
and dual-era legacy fallback adapter.
"""

import json
import logging
from typing import Any, Dict, Optional, Tuple
from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from pydantic import ValidationError

from mcp.protocol import (
    JSONRPCRequest,
    JSONRPCResponse,
    JSONRPCError,
    MCPMetaParams,
    MRTRResponse,
)
from mcp.tools import mcp_tools_manager
from mcp.resources import mcp_resources_manager
from mcp.prompts import mcp_prompts_manager
from src.core.redis_client import redis_manager

logger = logging.getLogger("mcp.server")
mcp_router = APIRouter(tags=["Stateless MCP"])


class StatelessMCPServer:
    """Core stateless JSON-RPC 2.0 dispatcher for Model Context Protocol."""

    @staticmethod
    async def process_jsonrpc(
        req: JSONRPCRequest,
        mcp_method_header: Optional[str] = None,
        mcp_name_header: Optional[str] = None,
        legacy_session_id: Optional[str] = None
    ) -> Tuple[JSONRPCResponse, Optional[str]]:
        """
        Dispatches JSON-RPC 2.0 request statelessly.
        Returns (JSONRPCResponse, deprecation_warning_or_none).
        """
        method = mcp_method_header or req.method
        params = req.params or {}
        deprecation_warning = None

        # 0. Strict Rejection of Server-to-Client Sampling
        # Invariant: 2026-07-28 spec forbids stateful server-to-client sampling calls.
        if method.startswith("sampling") or method == "sampling/createMessage":
            return JSONRPCResponse(
                id=req.id,
                error=JSONRPCError(
                    code=-32600,
                    message=(
                        "Server-to-client sampling is forbidden under Stateless MCP 2026-07-28 spec. "
                        "All clarifications must be routed through stateless input_required MRTR responses."
                    )
                )
            ), None

        # 1. Mandatory server/discover Discovery Handler
        if method == "server/discover":
            tools = mcp_tools_manager.list_tools()
            resources = mcp_resources_manager.list_resources()
            prompts = mcp_prompts_manager.list_prompts()
            discovery_payload = {
                "server_info": {
                    "name": "enterprise-stateless-mcp",
                    "version": "2026.11.0",
                    "protocol_version": "2026-07-28"
                },
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                    "stateless": True,
                    "mrtr_supported": True,
                    "sampling_supported": False
                },
                "counts": {
                    "tools": len(tools),
                    "resources": len(resources),
                    "prompts": len(prompts)
                },
                "pinned_schema_hashes": {
                    t.name: t.compute_sha256() for t in tools
                }
            }
            return JSONRPCResponse(id=req.id, result=discovery_payload), None

        # 2. Extract and validate mandatory _meta envelope or apply Dual-Era Legacy Adapter
        raw_meta = params.get("_meta")
        meta: Optional[MCPMetaParams] = None

        # Dual-Era Fallback: Check if client passed legacy session ID instead of modern _meta
        session_id_fallback = legacy_session_id or params.get("session_id")
        if not raw_meta and session_id_fallback:
            deprecation_warning = "Session-based state is deprecated under 2026-07-28 spec. Migrate to params._meta."
            logger.warning(f"[MCP Legacy Fallback] Adapting legacy session '{session_id_fallback}' into stateless _meta.")
            raw_meta = {
                "protocol_version": "2026-07-28",
                "trace_id": f"legacy_{session_id_fallback}",
                "tenant_id": params.get("tenant_id", "default"),
                "context_tainted": False,
                "idempotency_key": params.get("idempotency_key")
            }

        if method in ["tools/call", "resources/read", "prompts/get"] or raw_meta:
            if not raw_meta:
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(
                        code=-32602,
                        message="Missing mandatory params._meta header conforming to 2026-07-28 spec"
                    )
                ), None
            try:
                meta = MCPMetaParams.model_validate(raw_meta)
            except ValidationError as ve:
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(
                        code=-32602,
                        message=f"Invalid params._meta: {ve.errors()}"
                    )
                ), None

            # Validate protocol version
            if meta.protocol_version != "2026-07-28":
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(
                        code=-32600,
                        message=f"Unsupported MCP protocol version '{meta.protocol_version}'. Expected '2026-07-28'."
                    )
                ), None

        try:
            # 3. Dispatch Methods
            if method == "tools/list":
                tools = mcp_tools_manager.list_tools()
                return JSONRPCResponse(
                    id=req.id,
                    result={"tools": [t.model_dump() for t in tools]}
                ), deprecation_warning

            elif method == "tools/call":
                tool_name = mcp_name_header or params.get("name")
                arguments = params.get("arguments", {})

                if not tool_name:
                    return JSONRPCResponse(
                        id=req.id,
                        error=JSONRPCError(code=-32602, message="Tool name is required in params or Mcp-Name header")
                    ), deprecation_warning

                tool_def = mcp_tools_manager.get_tool(tool_name)
                if not tool_def:
                    return JSONRPCResponse(
                        id=req.id,
                        error=JSONRPCError(code=-32601, message=f"Tool '{tool_name}' not found")
                    ), deprecation_warning

                # Redis SETNX idempotency check for mutating tools
                lock_key = None
                if tool_def.is_mutating:
                    if not meta or not meta.idempotency_key:
                        return JSONRPCResponse(
                            id=req.id,
                            error=JSONRPCError(
                                code=-32602,
                                message=f"Mutating tool '{tool_name}' requires client-generated 'idempotency_key' in _meta"
                            )
                        ), deprecation_warning

                    # Atomically check and acquire idempotency lock
                    lock_key = f"mcp:idempotency:{meta.tenant_id}:{tool_name}:{meta.idempotency_key}"
                    acquired = await redis_manager.set_nx(lock_key, "LOCKED", ex=86400)
                    if not acquired:
                        # Fetch previously cached result if present or return idempotent rejection
                        cached_res = await redis_manager.get(f"{lock_key}:result")
                        if cached_res:
                            return JSONRPCResponse(id=req.id, result=json.loads(cached_res)), deprecation_warning
                        return JSONRPCResponse(
                            id=req.id,
                            error=JSONRPCError(
                                code=409,
                                message=f"Duplicate mutation detected for idempotency_key '{meta.idempotency_key}'"
                            )
                        ), deprecation_warning

                # Execute tool
                assert meta is not None
                exec_result = await mcp_tools_manager.execute_tool(tool_name, arguments, meta)

                # If result is MRTR, serialize cleanly and release uncommitted lock
                if isinstance(exec_result, MRTRResponse):
                    if tool_def.is_mutating and lock_key:
                        await redis_manager.delete(lock_key)
                    return JSONRPCResponse(id=req.id, result=exec_result.model_dump()), deprecation_warning

                # If tool was mutating, cache result for idempotent replay
                if tool_def.is_mutating and meta.idempotency_key and lock_key:
                    await redis_manager.set(f"{lock_key}:result", json.dumps(exec_result), ex=86400)

                return JSONRPCResponse(id=req.id, result=exec_result), deprecation_warning

            elif method == "resources/list":
                resources = mcp_resources_manager.list_resources()
                return JSONRPCResponse(
                    id=req.id,
                    result={"resources": [r.model_dump() for r in resources]}
                ), deprecation_warning

            elif method == "resources/read":
                uri = params.get("uri")
                if not uri:
                    return JSONRPCResponse(
                        id=req.id,
                        error=JSONRPCError(code=-32602, message="Resource URI is required")
                    ), deprecation_warning
                assert meta is not None
                res_data = await mcp_resources_manager.read_resource(uri, meta)
                return JSONRPCResponse(id=req.id, result=res_data), deprecation_warning

            elif method == "prompts/list":
                prompts = mcp_prompts_manager.list_prompts()
                return JSONRPCResponse(
                    id=req.id,
                    result={"prompts": [p.model_dump() for p in prompts]}
                ), deprecation_warning

            elif method == "prompts/get":
                prompt_name = mcp_name_header or params.get("name")
                arguments = params.get("arguments", {})
                if not prompt_name:
                    return JSONRPCResponse(
                        id=req.id,
                        error=JSONRPCError(code=-32602, message="Prompt name is required")
                    ), deprecation_warning
                p_data = mcp_prompts_manager.get_prompt(prompt_name, arguments)
                return JSONRPCResponse(id=req.id, result=p_data), deprecation_warning

            else:
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(code=-32601, message=f"Method '{method}' not found")
                ), deprecation_warning

        except KeyError as ke:
            return JSONRPCResponse(id=req.id, error=JSONRPCError(code=-32601, message=str(ke))), deprecation_warning
        except Exception as exc:
            logger.error(f"Stateless MCP execution error: {exc}", exc_info=True)
            return JSONRPCResponse(id=req.id, error=JSONRPCError(code=-32603, message=f"Internal MCP Error: {exc}")), deprecation_warning


@mcp_router.post("/mcp", response_model=JSONRPCResponse)
async def handle_mcp_post(
    request: Request,
    response: Response,
    mcp_method: Optional[str] = Header(None, alias="Mcp-Method"),
    mcp_name: Optional[str] = Header(None, alias="Mcp-Name"),
    legacy_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
    legacy_mcp_session_id: Optional[str] = Header(None, alias="Mcp-Session-Id")
):
    """
    Stateless MCP Entrypoint (2026-07-28 Spec).
    Handles POST /mcp JSON-RPC 2.0 with header inspection, server/discover,
    sampling rejection, and dual-era legacy header fallback.
    """
    try:
        body = await request.json()
        rpc_req = JSONRPCRequest.model_validate(body)
    except Exception as e:
        return JSONRPCResponse(
            id=0,
            error=JSONRPCError(code=-32700, message=f"Parse error: {e}")
        )

    res, deprecation = await StatelessMCPServer.process_jsonrpc(
        req=rpc_req,
        mcp_method_header=mcp_method,
        mcp_name_header=mcp_name,
        legacy_session_id=legacy_session_id or legacy_mcp_session_id
    )

    if deprecation:
        response.headers["X-MCP-Deprecation"] = deprecation

    return res
