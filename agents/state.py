"""
BlackboardState schema for multi-agent workflows and checkpointing.
Defines domain-keyed state reducers and persistent tool registries.
"""

from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


def deduplicate_tool_names(a: Optional[List[str]], b: Optional[List[str]]) -> List[str]:
    """Merges two lists preserving insertion order while removing duplicates."""
    list_a = a if a is not None else []
    list_b = b if b is not None else []
    return list(dict.fromkeys(list_a + list_b))


class BlackboardState(TypedDict, total=False):
    """
    Central Typed Blackboard State schema.
    Provides strict domain-keyed isolation and durable checkpoint persistence.
    """
    task_id: str
    tenant_id: str
    user_id: str
    session_id: str
    original_prompt: str
    user_role: str
    context_tainted: bool
    loaded_tool_names: Annotated[list[str], lambda a, b: list(dict.fromkeys((a or []) + (b or [])))]

    # Execution Bounds
    current_turn: int
    max_turns: int
    handoff_count: int
    max_handoffs: int
    active_agent: str

    # Scoped Specialist Domains
    sql_scope: Dict[str, Any]
    rag_scope: Dict[str, Any]
    remediation_scope: Dict[str, Any]
    scratchpad: List[Dict[str, Any]]

    # Lifecycle Status & Outputs
    status: str
    final_response: Optional[str]
    approval_prompt: Optional[str]
    proposal: Optional[Dict[str, Any]]
    trace_id: Optional[str]
    system1_routing: Optional[Dict[str, Any]]
