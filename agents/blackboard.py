"""
Typed Blackboard State Architecture (Pydantic v2).
Specialist sub-agents read and write scoped keys instead of passing raw unstructured chat history.
"""

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SQLScope(BaseModel):
    """Scoped memory for SQL Analyst Specialist."""
    queries_generated: List[str] = Field(default_factory=list)
    query_plans: List[str] = Field(default_factory=list)
    query_results: List[Dict[str, Any]] = Field(default_factory=list)
    schema_entities: List[str] = Field(default_factory=list)


class RAGScope(BaseModel):
    """Scoped memory for RAG Search Specialist."""
    search_queries: List[str] = Field(default_factory=list)
    retrieved_chunk_ids: List[str] = Field(default_factory=list)
    retrieved_excerpts: List[str] = Field(default_factory=list)
    verified_citations: List[Dict[str, str]] = Field(default_factory=list)


class RemediationScope(BaseModel):
    """Scoped memory for Cloud Remediation Specialist."""
    target_resources: List[str] = Field(default_factory=list)
    proposed_actions: List[str] = Field(default_factory=list)
    rollback_revisions: List[str] = Field(default_factory=list)
    execution_status: str = "IDLE"


class ScratchpadEntry(BaseModel):
    """Structured observation posted by a specialist to the blackboard."""
    timestamp: float = Field(default_factory=time.time)
    author_agent: str
    stage: str
    observation: str
    data_ref: Optional[str] = None


class HITLProposal(BaseModel):
    """Proposed high-risk action requiring human approval prior to commit."""
    proposal_id: str
    agent_id: str
    action_name: str
    target_resource: str
    payload: Dict[str, Any]
    idempotency_key: str
    risk_level: str = "HIGH"
    status: str = "PENDING"  # PENDING, COMMITTED, REJECTED
    operator_comment: Optional[str] = None
    created_at: float = Field(default_factory=time.time)


class TypedBlackboard(BaseModel):
    """
    Central Typed Blackboard State.
    Guarantees strict schema isolation between specialist sub-agents.
    """
    task_id: str
    tenant_id: str
    user_id: str
    session_id: str
    original_prompt: str
    
    # Execution Bounding Counters
    current_turn: int = 0
    max_turns: int = Field(default=8)
    handoff_count: int = 0
    max_handoffs: int = Field(default=3)

    # Scoped Specialist Domains
    sql: SQLScope = Field(default_factory=SQLScope)
    rag: RAGScope = Field(default_factory=RAGScope)
    remediation: RemediationScope = Field(default_factory=RemediationScope)
    
    # Shared Timeline & Collaboration
    scratchpad: List[ScratchpadEntry] = Field(default_factory=list)
    hitl_proposal: Optional[HITLProposal] = None

    # Security & Governance
    context_tainted: bool = False
    is_completed: bool = False
    final_synthesis: Optional[str] = None
    active_agent: str = "supervisor"

    def record_observation(self, author: str, stage: str, observation: str, data_ref: Optional[str] = None):
        """Appends an observation to the typed blackboard timeline."""
        self.scratchpad.append(
            ScratchpadEntry(
                author_agent=author,
                stage=stage,
                observation=observation,
                data_ref=data_ref
            )
        )
