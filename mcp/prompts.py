"""
MCP User-Controlled Prompt Templates with Parameter Interpolation.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from mcp.protocol import MCPMetaParams


class MCPPromptArgument(BaseModel):
    name: str
    description: str
    required: bool = True


class MCPPromptDefinition(BaseModel):
    name: str
    description: str
    arguments: List[MCPPromptArgument] = Field(default_factory=list)
    template: str


class MCPPromptsManager:
    """Manages user-controlled prompt templates."""

    def __init__(self):
        self._prompts: Dict[str, MCPPromptDefinition] = {}
        self._register_default_prompts()

    def _register_default_prompts(self):
        self._prompts["incident_triage"] = MCPPromptDefinition(
            name="incident_triage",
            description="Standard prompt template for enterprise cloud incident root-cause triage.",
            arguments=[
                MCPPromptArgument(name="incident_id", description="Unique incident ticket reference", required=True),
                MCPPromptArgument(name="severity", description="Severity level: P1, P2, P3", required=False)
            ],
            template="You are an enterprise SRE responding to {severity} incident {incident_id}. "
                     "Analyze system metrics, verify logs, and generate a ReWOO remediation plan."
        )
        self._prompts["sql_explainer"] = MCPPromptDefinition(
            name="sql_explainer",
            description="Explains SQL execution plans and suggests index optimizations.",
            arguments=[
                MCPPromptArgument(name="sql_query", description="SQL query to analyze", required=True)
            ],
            template="Explain the execution characteristics and security implications of the following query: {sql_query}"
        )

    def list_prompts(self) -> List[MCPPromptDefinition]:
        return list(self._prompts.values())

    def get_prompt(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        prompt_def = self._prompts.get(name)
        if not prompt_def:
            raise KeyError(f"Prompt template '{name}' not found")

        formatted = prompt_def.template
        for arg in prompt_def.arguments:
            val = arguments.get(arg.name, f"<{arg.name}>")
            formatted = formatted.replace(f"{{{arg.name}}}", str(val))

        return {
            "name": prompt_def.name,
            "description": prompt_def.description,
            "messages": [
                {
                    "role": "user",
                    "content": {"type": "text", "text": formatted}
                }
            ]
        }


mcp_prompts_manager = MCPPromptsManager()
