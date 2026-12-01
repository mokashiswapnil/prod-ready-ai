"""
LLM Routing Gateway & Constrained Structured Outputs.
Layer 1 of the 2026 Enterprise AI Agent Architecture.
"""

from gateway.router import LLMGateway, ModelRoute, CircuitBreakerOpenException
from gateway.structured import StructuredOutputParser, enforce_structured_output
from gateway.parallel import SafeParallelExecutor, ToolExecutionEnvelope
from gateway.stream_accumulator import StreamDeltaAccumulator, AccumulatedToolCall
from gateway.consensus import HighStakesConsensusEngine, ConsensusResult, consensus_engine
from gateway.jev import (
    JevEngine,
    JevSystemOneResponse,
    NoulQuestion,
    ChoiceQuestion,
    ScoreQuestion,
    NoulAnswer,
    ChoiceAnswer,
    ScoreAnswer,
    jev_engine,
)
from gateway.system_one_jev import (
    SystemOneJevGateway,
    IngressDecision,
    ToolGuardDecision,
    system_one_gateway,
)

__all__ = [
    "LLMGateway",
    "ModelRoute",
    "CircuitBreakerOpenException",
    "StructuredOutputParser",
    "enforce_structured_output",
    "SafeParallelExecutor",
    "ToolExecutionEnvelope",
    "StreamDeltaAccumulator",
    "AccumulatedToolCall",
    "HighStakesConsensusEngine",
    "ConsensusResult",
    "consensus_engine",
    "JevEngine",
    "JevSystemOneResponse",
    "NoulQuestion",
    "ChoiceQuestion",
    "ScoreQuestion",
    "NoulAnswer",
    "ChoiceAnswer",
    "ScoreAnswer",
    "jev_engine",
    "SystemOneJevGateway",
    "IngressDecision",
    "ToolGuardDecision",
    "system_one_gateway",
]
