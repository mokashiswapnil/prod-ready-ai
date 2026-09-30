"""
Agent Contracts, Pydantic Schemas & State Representations.

JS/TS Analogy:
    Pydantic models in Python serve as typed interfaces and Zod schemas:
    ```typescript
    import { z } from 'zod';
    export const ToolCallSchema = z.object({
        name: z.string(),
        arguments: z.record(z.any()),
        isDestructive: z.boolean().default(false)
    });
    export type ToolCall = z.infer<typeof ToolCallSchema>;
    ```
"""

from typing import Dict, Any, List, Optional
from enum import Enum
from pydantic import BaseModel, Field


class AgentRole(str, Enum):
    SUPERVISOR = "SUPERVISOR"
    SQL_WORKER = "SQL_WORKER"
    RAG_WORKER = "RAG_WORKER"
    ACTION_WORKER = "ACTION_WORKER"


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters_schema: Dict[str, Any]
    is_destructive: bool = False
    required_role: str = "member"


class ToolExecutionRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]
    is_destructive: bool = False
    idempotency_key: Optional[str] = None  # Step 8 requirement: prevents duplicate billing/mutations


class ToolExecutionResponse(BaseModel):
    success: bool
    tool_name: str
    result: Any = None
    error_message: Optional[str] = None
    execution_time_ms: float = 0.0
    cached_idempotent: bool = False


class HITLStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class AgentStep(BaseModel):
    step_number: int
    worker_role: AgentRole
    thought: str
    tool_request: Optional[ToolExecutionRequest] = None
    tool_response: Optional[ToolExecutionResponse] = None
    observation: str = ""


class AgentState(BaseModel):
    task_id: str
    tenant_id: str
    user_id: str
    original_prompt: str
    current_step: int = 0
    max_steps: int = 5
    plan: List[str] = Field(default_factory=list)
    steps_history: List[AgentStep] = Field(default_factory=list)
    is_paused_for_hitl: bool = False
    hitl_pending_tool: Optional[ToolExecutionRequest] = None
    final_output: Optional[str] = None
    is_completed: bool = False
