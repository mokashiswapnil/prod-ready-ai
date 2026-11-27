"""
MCP App-Controlled Read-Only Resources.
URIs with TTL and mime types for app-controlled context retrieval.
"""

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from mcp.protocol import MCPMetaParams


class MCPResourceDefinition(BaseModel):
    """Definition of an app-controlled MCP read-only resource URI."""
    uri: str
    name: str
    description: str
    mime_type: str = "application/json"
    ttl_seconds: int = Field(default=300, description="Cache Time-To-Live in seconds")


class MCPResourcesManager:
    """Manages app-controlled resource URIs."""

    def __init__(self):
        self._resources: Dict[str, MCPResourceDefinition] = {}
        self._register_default_resources()

    def _register_default_resources(self):
        self._resources["resource://system/policy"] = MCPResourceDefinition(
            uri="resource://system/policy",
            name="Enterprise AI Security Policy",
            description="Global corporate governance, egress rules, and Rule of Two compliance standards.",
            mime_type="application/json",
            ttl_seconds=3600
        )
        self._resources["resource://tenants/me/limits"] = MCPResourceDefinition(
            uri="resource://tenants/me/limits",
            name="Tenant Resource Limits",
            description="Tenant token budgets, active seats, and rate limits.",
            mime_type="application/json",
            ttl_seconds=600
        )

    def list_resources(self) -> List[MCPResourceDefinition]:
        return list(self._resources.values())

    async def read_resource(self, uri: str, meta: MCPMetaParams) -> Dict[str, Any]:
        """Resolves URI into structured content scoped by tenant metadata."""
        if uri == "resource://system/policy":
            return {
                "uri": uri,
                "mimeType": "application/json",
                "content": {
                    "rule_of_two": "Strictly enforced on all mutating/egress tools",
                    "observation_masking_chars_cap": 3000,
                    "max_agent_turns": 10
                },
                "cached_at": time.time(),
                "ttl_seconds": 3600
            }
        elif uri == "resource://tenants/me/limits":
            return {
                "uri": uri,
                "mimeType": "application/json",
                "content": {
                    "tenant_id": meta.tenant_id,
                    "token_budget_daily": 10_000_000,
                    "max_concurrency": 25,
                    "cost_cap_dollars": 500.00
                },
                "cached_at": time.time(),
                "ttl_seconds": 600
            }
        else:
            raise KeyError(f"Resource URI '{uri}' not found")


mcp_resources_manager = MCPResourcesManager()
