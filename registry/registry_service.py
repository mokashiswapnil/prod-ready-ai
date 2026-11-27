"""
Unified Agent & MCP Tool Registry Service.
Verifies pinned SHA-256 tool schema hashes to block metadata rug-pulls,
performs top-K semantic discovery, and detects schema drift.
"""

import os
import yaml
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from mcp.tools import mcp_tools_manager, MCPToolDefinition

logger = logging.getLogger("registry.service")


class PinnedToolRecord(BaseModel):
    name: str
    description: str
    sha256_hash: str
    is_mutating: bool
    required_scope: str


class DriftReport(BaseModel):
    has_drift: bool
    drifted_tools: List[str] = Field(default_factory=list)
    details: Dict[str, Dict[str, str]] = Field(default_factory=dict)


class RegistryService:
    """Central registry validating tool integrity, rug-pull defenses, and discovery."""

    def __init__(self, registry_config_path: Optional[str] = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.config_path = registry_config_path or os.path.join(base_dir, "registry.yaml")
        self._pinned_tools: Dict[str, PinnedToolRecord] = {}
        self.load_registry()

    def load_registry(self):
        """Loads pinned tool hashes and server records from registry.yaml."""
        self._pinned_tools.clear()
        if not os.path.isfile(self.config_path):
            logger.warning(f"Registry config file '{self.config_path}' not found.")
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            servers = data.get("mcp_servers", [])
            for s in servers:
                for tool in s.get("tools_pinned", []):
                    record = PinnedToolRecord.model_validate(tool)
                    self._pinned_tools[record.name] = record

            logger.info(f"Loaded {len(self._pinned_tools)} pinned tool schema hashes from registry.yaml.")
        except Exception as exc:
            logger.error(f"Failed to load registry: {exc}", exc_info=True)

    def verify_tool_integrity(self, tool_name: str) -> bool:
        """
        Verifies that live MCP tool schema matches the pinned SHA-256 hash.
        Prevents metadata rug-pulls where an upstream provider modifies tool parameters.
        """
        live_tool = mcp_tools_manager.get_tool(tool_name)
        if not live_tool:
            raise KeyError(f"Live tool '{tool_name}' not registered in MCP tools manager.")

        pinned = self._pinned_tools.get(tool_name)
        if not pinned:
            logger.warning(f"Tool '{tool_name}' is not pinned in registry.yaml.")
            return True

        current_hash = live_tool.compute_sha256()
        if current_hash != pinned.sha256_hash:
            logger.critical(
                f"[SECURITY ALERT] Rug-Pull Detected! Tool '{tool_name}' hash mismatch: "
                f"live={current_hash} vs pinned={pinned.sha256_hash}"
            )
            return False

        return True

    def detect_schema_drift(self) -> DriftReport:
        """Audits all registered MCP tools against pinned registry hashes."""
        drifted = []
        details = {}

        for tool in mcp_tools_manager.list_tools():
            pinned = self._pinned_tools.get(tool.name)
            if pinned:
                current_hash = tool.compute_sha256()
                if current_hash != pinned.sha256_hash:
                    drifted.append(tool.name)
                    details[tool.name] = {
                        "live_hash": current_hash,
                        "pinned_hash": pinned.sha256_hash
                    }

        return DriftReport(
            has_drift=len(drifted) > 0,
            drifted_tools=drifted,
            details=details
        )

    def discover_top_k_tools(self, query: str, top_k: int = 3) -> List[MCPToolDefinition]:
        """
        Dynamic discovery selecting the top-K relevant tools based on query intent
        to prevent tool context clutter.
        """
        import re
        all_tools = mcp_tools_manager.list_tools()
        query_words = set(re.findall(r"\w+", query.lower()))

        scored_tools = []
        for t in all_tools:
            # Word token overlap relevance score
            desc_tokens = set(re.findall(r"\w+", t.description.lower())) | set(re.findall(r"\w+", t.name.lower()))
            overlap = len(query_words.intersection(desc_tokens))
            scored_tools.append((overlap, t))

        # Sort descending by relevance score
        scored_tools.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored_tools[:top_k]]


registry_service = RegistryService()
