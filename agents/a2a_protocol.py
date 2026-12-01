"""
Agent-to-Agent (A2A) Interoperability Protocol.
Implements standardized peer-to-peer agent messaging, capability negotiation,
and task delegation conforming to 2026 Enterprise Multi-Agent Standards.
"""

import asyncio
import logging
import uuid
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("agents.a2a_protocol")


class A2AIntent(str, Enum):
    CAPABILITY_DISCOVERY = "a2a.capability.discover"
    CAPABILITY_OFFER = "a2a.capability.offer"
    DELEGATE_TASK = "a2a.task.delegate"
    TASK_PROGRESS = "a2a.task.progress"
    TASK_RESULT = "a2a.task.result"
    TASK_FAILURE = "a2a.task.failure"


class A2AMessageEnvelope(BaseModel):
    """
    Standardized 2026 A2A JSON-RPC 2.0 Message Envelope.
    """
    protocol_version: str = Field(default="2026-07-28", description="Enterprise A2A Protocol Version")
    message_id: str = Field(default_factory=lambda: f"a2a_msg_{uuid.uuid4().hex[:12]}")
    trace_id: str = Field(default_factory=lambda: f"trace_a2a_{uuid.uuid4().hex[:8]}")
    tenant_id: str = Field(..., description="Tenant isolation identifier")
    sender_agent_id: str = Field(..., description="Sender agent ID")
    recipient_agent_id: str = Field(..., description="Recipient peer agent ID")
    intent: A2AIntent = Field(..., description="A2A communicative intent")
    context_tainted: bool = Field(default=False, description="Taint flag propagated across agent hops")
    payload: Dict[str, Any] = Field(default_factory=dict, description="Typed payload data")
    idempotency_key: Optional[str] = Field(default=None, description="Idempotency key for mutating task delegations")


class A2AAgentRegistration(BaseModel):
    agent_id: str
    tenant_id: str
    role: str
    capabilities: List[str]
    allowed_peer_agents: List[str] = Field(default_factory=list)


class A2AMessageRouter:
    """
    Decentralized / Mesh Agent-to-Agent Message Router.
    Enforces tenant boundaries, peer authorization, and taint propagation.
    """

    def __init__(self):
        self._handlers: Dict[str, Callable[[A2AMessageEnvelope], Coroutine[Any, Any, A2AMessageEnvelope]]] = {}
        self._registry: Dict[str, A2AAgentRegistration] = {}

    def register_agent(
        self,
        agent_id: str,
        tenant_id: str,
        role: str,
        capabilities: List[str],
        allowed_peer_agents: Optional[List[str]] = None,
        handler: Optional[Callable[[A2AMessageEnvelope], Coroutine[Any, Any, A2AMessageEnvelope]]] = None
    ) -> None:
        """
        Registers an agent into the A2A mesh.
        """
        self._registry[agent_id] = A2AAgentRegistration(
            agent_id=agent_id,
            tenant_id=tenant_id,
            role=role,
            capabilities=capabilities,
            allowed_peer_agents=allowed_peer_agents or ["*"]
        )
        if handler:
            self._handlers[agent_id] = handler
        logger.info(f"[A2A] Registered agent '{agent_id}' for tenant '{tenant_id}' with capabilities: {capabilities}")

    async def send_message(self, envelope: A2AMessageEnvelope) -> A2AMessageEnvelope:
        """
        Routes an A2A message to the recipient agent with strict tenant isolation and peer auth.
        """
        sender = self._registry.get(envelope.sender_agent_id)
        recipient = self._registry.get(envelope.recipient_agent_id)

        # 1. Verify existence
        if not sender:
            return self._build_error_response(
                envelope,
                f"Unauthorized sender agent: '{envelope.sender_agent_id}' is not registered in A2A mesh."
            )
        if not recipient:
            return self._build_error_response(
                envelope,
                f"Unknown recipient agent: '{envelope.recipient_agent_id}' is not registered in A2A mesh."
            )

        # 2. Strict Tenant Boundary Isolation
        if sender.tenant_id != recipient.tenant_id or envelope.tenant_id != recipient.tenant_id:
            logger.warning(
                f"[A2A:SECURITY] Cross-tenant communication blocked: sender tenant '{sender.tenant_id}' != recipient tenant '{recipient.tenant_id}'"
            )
            return self._build_error_response(
                envelope,
                f"SecurityViolation: Cross-tenant A2A communication is strictly forbidden."
            )

        # 3. Peer Authorization Check
        if recipient.allowed_peer_agents != ["*"] and envelope.sender_agent_id not in recipient.allowed_peer_agents:
            logger.warning(
                f"[A2A:AUTH] Peer unauthorized: agent '{envelope.sender_agent_id}' is not in allowed list for '{envelope.recipient_agent_id}'"
            )
            return self._build_error_response(
                envelope,
                f"AccessDenied: Sender '{envelope.sender_agent_id}' not authorized to communicate with '{envelope.recipient_agent_id}'."
            )

        # 4. Route to recipient handler
        handler = self._handlers.get(envelope.recipient_agent_id)
        if not handler:
            return self._build_error_response(
                envelope,
                f"Recipient agent '{envelope.recipient_agent_id}' has no registered A2A message handler."
            )

        logger.info(
            f"[A2A:ROUTER] Dispatching '{envelope.intent.value}' from '{envelope.sender_agent_id}' -> '{envelope.recipient_agent_id}' (trace: {envelope.trace_id})"
        )

        try:
            response_envelope = await handler(envelope)
            # Invariant: Taint must be propagated or maintained if input was tainted
            if envelope.context_tainted and not response_envelope.context_tainted:
                response_envelope.context_tainted = True
            return response_envelope
        except Exception as exc:
            logger.error(f"[A2A:HANDLER_ERROR] Error in handler for '{envelope.recipient_agent_id}': {exc}", exc_info=True)
            return self._build_error_response(envelope, f"A2A Handler Exception: {str(exc)}")

    def _build_error_response(self, original: A2AMessageEnvelope, error_msg: str) -> A2AMessageEnvelope:
        return A2AMessageEnvelope(
            protocol_version="2026-07-28",
            trace_id=original.trace_id,
            tenant_id=original.tenant_id,
            sender_agent_id="a2a_router",
            recipient_agent_id=original.sender_agent_id,
            intent=A2AIntent.TASK_FAILURE,
            context_tainted=original.context_tainted,
            payload={"error": error_msg, "original_message_id": original.message_id}
        )


a2a_router = A2AMessageRouter()
