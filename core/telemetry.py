"""
OpenTelemetry GenAI Tracing & FinOps Cost Accounting.
Propagates W3C traceparent headers, logs TTFT and E2E latency, tracks token usage,
and computes real-time FinOps dollar expenditures per tenant.
"""

import time
import uuid
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("core.telemetry")


class TokenPricingTable:
    """Estimated dollar rates per 1,000 tokens for FinOps calculations."""
    PRICING = {
        "gpt-4o-mini": {"input_per_k": 0.00015, "output_per_k": 0.0006},
        "gpt-4o": {"input_per_k": 0.005, "output_per_k": 0.015},
        "claude-3-5-sonnet": {"input_per_k": 0.003, "output_per_k": 0.015},
        "default": {"input_per_k": 0.001, "output_per_k": 0.002}
    }

    @classmethod
    def compute_cost(cls, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        rates = cls.PRICING.get(model, cls.PRICING["default"])
        input_cost = (prompt_tokens / 1000.0) * rates["input_per_k"]
        output_cost = (completion_tokens / 1000.0) * rates["output_per_k"]
        return round(input_cost + output_cost, 6)


class GenAISpan(BaseModel):
    span_id: str
    trace_id: str
    parent_span_id: Optional[str] = None
    name: str
    tenant_id: str
    user_id: str
    model: Optional[str] = None
    start_time: float
    end_time: Optional[float] = None
    duration_ms: float = 0.0
    ttft_ms: Optional[float] = None  # Time to First Token
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    guardrails_triggered: List[str] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class TelemetryService:
    """Central telemetry collector propagating W3C context and recording FinOps metrics."""

    def __init__(self):
        self._spans: List[GenAISpan] = []

    @staticmethod
    def generate_w3c_traceparent() -> str:
        """Generates standard W3C traceparent header: 00-{trace_id}-{parent_id}-01."""
        trace_id = uuid.uuid4().hex
        span_id = uuid.uuid4().hex[:16]
        return f"00-{trace_id}-{span_id}-01"

    @staticmethod
    def parse_trace_id_from_header(traceparent: Optional[str]) -> str:
        """Extracts 32-character trace ID from W3C traceparent header."""
        if not traceparent or not traceparent.startswith("00-"):
            return uuid.uuid4().hex
        parts = traceparent.split("-")
        return parts[1] if len(parts) >= 4 else uuid.uuid4().hex

    def start_span(
        self,
        name: str,
        trace_id: str,
        tenant_id: str,
        user_id: str = "system",
        model: Optional[str] = None,
        parent_span_id: Optional[str] = None
    ) -> GenAISpan:
        span = GenAISpan(
            span_id=uuid.uuid4().hex[:16],
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            name=name,
            tenant_id=tenant_id,
            user_id=user_id,
            model=model,
            start_time=time.time()
        )
        return span

    def finish_span(
        self,
        span: GenAISpan,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_ms: Optional[float] = None,
        guardrail_triggered: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None
    ) -> GenAISpan:
        span.end_time = time.time()
        span.duration_ms = (span.end_time - span.start_time) * 1000.0
        span.ttft_ms = ttft_ms
        span.prompt_tokens = prompt_tokens
        span.completion_tokens = completion_tokens
        span.total_tokens = prompt_tokens + completion_tokens
        if span.model:
            span.estimated_cost_usd = TokenPricingTable.compute_cost(
                span.model, prompt_tokens, completion_tokens
            )
        if guardrail_triggered:
            span.guardrails_triggered.append(guardrail_triggered)
        if attributes:
            span.attributes.update(attributes)

        self._spans.append(span)
        logger.info(
            f"[OTEL SPAN] '{span.name}' | trace={span.trace_id[:8]}.. | tenant={span.tenant_id} | "
            f"duration={span.duration_ms:.1f}ms | tokens={span.total_tokens} | cost=${span.estimated_cost_usd:.6f}"
        )
        return span

    def get_tenant_total_cost(self, tenant_id: str) -> float:
        return sum(s.estimated_cost_usd for s in self._spans if s.tenant_id == tenant_id)


telemetry_service = TelemetryService()
