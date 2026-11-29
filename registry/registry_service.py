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
    allowed_roles: List[str] = Field(default_factory=lambda: ["member", "operator", "admin"])
    input_schema: Dict[str, Any] = Field(default_factory=dict)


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

    @property
    def pinned_tools(self) -> Dict[str, PinnedToolRecord]:
        """Public accessor for pinned tool definitions."""
        return self._pinned_tools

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
        stopwords = {"to", "a", "an", "the", "and", "or", "in", "of", "for", "with", "at", "by", "from", "on", "is", "are", "where", "matched"}
        query_words = set(re.findall(r"\w+", query.lower())) - stopwords

        domain_aliases = {
            "sql_query": {"sql", "relational", "database", "table", "column", "select", "count", "counts", "session", "records"},
            "cloud_remediation": {"restart", "reboot", "scale", "purge", "remediate", "cluster", "service", "exhaustion", "pod", "container"},
            "rag_search": {"search", "document", "chunk", "passage", "semantic", "article", "knowledge"},
            "resource_delete": {"delete", "remove", "drop", "destroy", "wipe"},
            "run_python_sandbox": {"python", "script", "code", "execute", "run", "sandbox", "algorithm", "compute"}
        }

        scored_tools = []
        for t in all_tools:
            desc_tokens = (set(re.findall(r"\w+", t.description.lower())) | set(re.findall(r"\w+", t.name.lower()))) - stopwords
            overlap = len(query_words.intersection(desc_tokens))
            aliases = domain_aliases.get(t.name, set())
            overlap += len(query_words.intersection(aliases)) * 2
            scored_tools.append((overlap, t))

        # Sort descending by relevance score
        scored_tools.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored_tools[:top_k]]

    def search_tools(self, query: str, user_role: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Dynamically searches all registered MCP servers and endpoints in registry.yaml.
        Applies BM25/token overlap matching, enforces live RBAC (user_role in tool.allowed_roles),
        and verifies pinned SHA-256 schema hashes before returning schemas.
        """
        import re

        query_tokens = set(re.findall(r"\w+", query.lower()))
        role_lower = (user_role or "member").lower()

        candidates = []
        for name, record in self._pinned_tools.items():
            # 1. RBAC check: user_role in allowed_roles (or admin override)
            allowed = [r.lower() for r in record.allowed_roles]
            if role_lower not in allowed and "admin" not in role_lower:
                continue

            # 2. Schema hash integrity check: verify live tool hash matches pinned hash
            live_tool = mcp_tools_manager.get_tool(name)
            if live_tool:
                if not self.verify_tool_integrity(name):
                    logger.warning(
                        f"[search_tools] Omitting tool '{name}' due to failed integrity / tampered schema hash."
                    )
                    continue
                input_schema = live_tool.input_schema
            else:
                input_schema = record.input_schema

            # 3. Relevance matching: Token overlap scoring
            name_tokens = set(re.findall(r"\w+", record.name.lower()))
            desc_tokens = set(re.findall(r"\w+", record.description.lower()))

            # Weight tool name matches higher than description matches
            name_overlap = len(query_tokens.intersection(name_tokens))
            desc_overlap = len(query_tokens.intersection(desc_tokens))
            score = (name_overlap * 2.5) + (desc_overlap * 1.0)

            # Wildcard / empty queries match all accessible tools
            if not query_tokens or "*" in query:
                score = 1.0

            if score > 0:
                candidates.append((score, {
                    "name": record.name,
                    "description": record.description,
                    "input_schema": input_schema,
                    "is_mutating": record.is_mutating,
                    "required_scope": record.required_scope,
                    "allowed_roles": record.allowed_roles,
                    "sha256_hash": record.sha256_hash
                }))

        # Sort descending by relevance score
        candidates.sort(key=lambda x: x[0], reverse=True)
        matched = [item[1] for item in candidates[:top_k]]

        return {
            "status": "success",
            "query": query,
            "user_role": user_role,
            "tools": matched,
            "count": len(matched)
        }


registry_service = RegistryService()
