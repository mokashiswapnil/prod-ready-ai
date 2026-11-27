"""
Multi-Agent Control Plane & Governance Layer.
Layer 6 of the 2026 Enterprise AI Agent Architecture.
"""

import os
import yaml
import logging
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from control_plane.policy_engine import policy_engine, PolicyEngine, PolicyCheckContext, PolicyEvaluationResult

logger = logging.getLogger("control_plane")


class ModelRouteConfig(BaseModel):
    primary: str = "gpt-4o-mini"
    fallback: str = "gpt-4o"


class AgentGovernanceConfig(BaseModel):
    enforce_rule_of_two: bool = True
    observation_masking: bool = True
    cost_cap_session_usd: float = 10.0


class AgentManifest(BaseModel):
    agent_id: str
    name: str
    description: str
    model_route: ModelRouteConfig = Field(default_factory=ModelRouteConfig)
    system_prompt_ref: str = "prompts/default.txt"
    allowed_mcp_tools: List[str] = Field(default_factory=list)
    subscribed_skills: List[str] = Field(default_factory=list)
    max_turns: int = Field(default=8)
    max_handoffs: int = Field(default=3)
    hitl_threshold: str = Field(default="HIGH", description="LOW, MEDIUM, HIGH, CRITICAL")
    governance: AgentGovernanceConfig = Field(default_factory=AgentGovernanceConfig)


class AgentManifestRegistry:
    """GitOps agent loader discovering agent specifications from YAML manifests."""

    def __init__(self, manifests_dir: Optional[str] = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.manifests_dir = manifests_dir or os.path.join(base_dir, "agents")
        self._manifests: Dict[str, AgentManifest] = {}
        self.reload_manifests()

    def reload_manifests(self):
        self._manifests.clear()
        if not os.path.exists(self.manifests_dir):
            os.makedirs(self.manifests_dir, exist_ok=True)
            return

        for filename in os.listdir(self.manifests_dir):
            if filename.endswith(".yaml") or filename.endswith(".yml"):
                filepath = os.path.join(self.manifests_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                    manifest = AgentManifest.model_validate(data)
                    self._manifests[manifest.agent_id] = manifest
                    logger.info(f"Loaded GitOps Agent Manifest: {manifest.agent_id} ({manifest.name})")
                except Exception as exc:
                    logger.error(f"Failed to load agent manifest '{filename}': {exc}", exc_info=True)

    def get_manifest(self, agent_id: str) -> Optional[AgentManifest]:
        return self._manifests.get(agent_id)

    def list_manifests(self) -> List[AgentManifest]:
        return list(self._manifests.values())


manifest_registry = AgentManifestRegistry()

__all__ = [
    "policy_engine",
    "PolicyEngine",
    "PolicyCheckContext",
    "PolicyEvaluationResult",
    "AgentManifest",
    "manifest_registry",
    "AgentManifestRegistry",
]
