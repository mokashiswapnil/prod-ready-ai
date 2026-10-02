"""
Step 4: Intent Classification & Dynamic Query Routing Engine.

JS/TS Analogy:
    Dynamic Query Routing operates like an API Gateway router or Polymorphic Strategy pattern in TypeScript:
    ```typescript
    enum QueryRoute { KEYWORD_BM25, DENSE_VECTOR, STRUCTURED_SQL, GRAPHRAG }

    export async function routeQuery(query: string, context: RequestContext): Promise<RoutingResult> {
        const intent = classifyIntent(query);
        switch (intent) {
            case QueryRoute.KEYWORD_BM25:
                return bm25Search(query, context);
            case QueryRoute.STRUCTURED_SQL:
                return executeSQLQuery(query, context);
            case QueryRoute.GRAPHRAG:
                return graphRagSearch(query, context);
            default:
                return hybridDenseSearch(query, context);
        }
    }
    ```
"""

import re
import uuid
from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from src.retrieval.hybrid_search import bm25_index, hybrid_search_orchestrator
from src.retrieval.graph_rag import graph_rag_engine
from src.retrieval.pipeline import retrieval_pipeline
from src.agents.workers import sql_worker
from src.core.observability import obs_service

# [WHY WE CHOSE THIS]:
# Sending every user query through a heavy multi-hop RAG pipeline wastes latency and token budgets.
# 1. Exact alphanumeric error codes (e.g. `ERR_503`) require sparse BM25 token matching, which dense vectors often miss.
# 2. Aggregations ("how many sessions active?") require deterministic SQL queries, not semantic text search.
# 3. Dependency questions ("what fails if DB drops?") require GraphRAG knowledge graph traversal.
# 4. Natural language inquiries ("explain zero-downtime swaps") require Dense Vector RAG.


class QueryIntent(str, Enum):
    """Categorical classification of user query intent directing queries to the optimal storage engine."""
    KEYWORD_BM25 = "KEYWORD_BM25"         # Alphanumeric codes, UUIDs, SKUs, camelCase functions
    DENSE_VECTOR = "DENSE_VECTOR"         # Unstructured semantic concepts & thematic questions
    STRUCTURED_SQL = "STRUCTURED_SQL"     # Relational aggregations, metrics, counts, user states
    GRAPHRAG = "GRAPHRAG"                 # Multi-hop relationships, dependencies, topology traversal


class IntentClassificationResult(BaseModel):
    """Result of query classification containing predicted intent, confidence, entities, and reasoning."""
    intent: QueryIntent
    confidence: float
    detected_entities: List[str] = Field(default_factory=list)
    routing_reasoning: str


class DynamicQueryRouter:
    """Classifies user intent and routes execution to the optimal retrieval or query backend."""

    # Regex signatures for exact alphanumeric terms, UUIDs, error codes, and function calls
    ERROR_CODE_REGEX = re.compile(r"\b(?:ERR|HTTP|STATUS|CODE|SKU)_[A-Z0-9_]{2,64}\b", re.IGNORECASE)
    UUID_REGEX = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
    CAMEL_OR_SNAKE_FUNC = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]+\(\)", re.IGNORECASE)

    # SQL / Aggregation intent keywords
    SQL_INTENT_KEYWORDS = [
        "how many", "count", "average", "total", "sum of", "list users", "active sessions",
        "show metrics", "database records", "table entries", "aggregation"
    ]

    # Graph / Relationship intent keywords
    GRAPH_INTENT_KEYWORDS = [
        "depends on", "dependency", "connected to", "relationship between", "blast radius",
        "who owns", "subgraph", "architecture topology", "upstream", "downstream"
    ]

    @classmethod
    def classify_intent(cls, query: str) -> IntentClassificationResult:
        """
        Classifies incoming query intent using deterministic pattern recognizers and semantic heuristics.

        Args:
            query (str): The natural language query or instruction string.

        Returns:
            IntentClassificationResult: Computed numerical metric, similarity score, or count.
        """
        q_lower = query.lower()

        # 1. Check for Exact Alphanumeric Identifiers / UUIDs / Functions -> BM25 Sparse Search
        if (
            cls.ERROR_CODE_REGEX.search(query) or
            cls.UUID_REGEX.search(query) or
            cls.CAMEL_OR_SNAKE_FUNC.search(query)
        ):
            matched_code = (
                cls.ERROR_CODE_REGEX.findall(query) +
                cls.UUID_REGEX.findall(query) +
                cls.CAMEL_OR_SNAKE_FUNC.findall(query)
            )
            return IntentClassificationResult(
                intent=QueryIntent.KEYWORD_BM25,
                confidence=0.98,
                detected_entities=matched_code,
                routing_reasoning=f"Exact alphanumeric identifier/code detected ({matched_code}); routed to BM25 sparse index."
            )

        # 2. Check for SQL / Relational Aggregation Keywords -> Structured SQL
        if any(keyword in q_lower for keyword in cls.SQL_INTENT_KEYWORDS):
            return IntentClassificationResult(
                intent=QueryIntent.STRUCTURED_SQL,
                confidence=0.92,
                detected_entities=[],
                routing_reasoning="Tabular/analytical aggregation pattern detected; routed to Structured SQL engine."
            )

        # 3. Check for Dependency / Relationship Keywords -> GraphRAG Knowledge Graph
        if any(keyword in q_lower for keyword in cls.GRAPH_INTENT_KEYWORDS):
            tokens = [w for w in re.findall(r"\w+", query) if w.istitle() or len(w) > 4]
            return IntentClassificationResult(
                intent=QueryIntent.GRAPHRAG,
                confidence=0.90,
                detected_entities=tokens,
                routing_reasoning="Multi-hop relation or dependency inquiry detected; routed to GraphRAG knowledge graph."
            )

        # 4. Default -> Dense Semantic Vector RAG
        return IntentClassificationResult(
            intent=QueryIntent.DENSE_VECTOR,
            confidence=0.88,
            detected_entities=[],
            routing_reasoning="Natural language semantic inquiry; routed to Dense Semantic Vector RAG."
        )

    @classmethod
    async def route_and_execute(
        cls,
        query: str,
        tenant_id: str,
        user_id: str,
        user_role: str = "member",
        trace_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes the routed query against the designated backend and normalizes response payload.

        Args:
            query (str): The natural language query or instruction string.
            tenant_id (str): Unique multi-tenant isolation identifier.
            user_id (str): Unique identifier of the executing user/principal.
            user_role (str): Parameter for user role. (default: 'member')
            trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            Dict[str, Any]: Structured dictionary containing execution metadata or results.
        """
        classification = cls.classify_intent(query)
        intent = classification.intent

        if trace_id:
            obs_service.log_score(
                trace_id=trace_id,
                name="routed_backend",
                value=1.0,
                comment=f"Routed to {intent.value} with confidence {classification.confidence:.2f}"
            )

        if intent == QueryIntent.KEYWORD_BM25:
            # Backend 1: BM25 Sparse Search
            hits = bm25_index.search(query=query, tenant_id=tenant_id, limit=5)
            return {
                "route": intent.value,
                "backend": "BM25 Sparse Keyword Index",
                "results": [h.get("payload", {}) for h in hits],
                "confidence": classification.confidence,
                "reasoning": classification.routing_reasoning
            }

        elif intent == QueryIntent.STRUCTURED_SQL:
            # Backend 2: Structured SQL Query Engine
            sql_output = await sql_worker.execute_task(prompt=query, tenant_id=tenant_id)
            return {
                "route": intent.value,
                "backend": "PostgreSQL Relational SQL Engine",
                "results": sql_output,
                "confidence": classification.confidence,
                "reasoning": classification.routing_reasoning
            }

        elif intent == QueryIntent.GRAPHRAG:
            # Backend 3: GraphRAG Knowledge Graph Search
            entities = classification.detected_entities or ["FastAPI", "PostgreSQL", "Redis"]
            facts = graph_rag_engine.local_search(entities, max_hops=2)
            if not facts:
                facts = graph_rag_engine.global_search(query)
            return {
                "route": intent.value,
                "backend": "NetworkX GraphRAG Knowledge Graph",
                "results": facts,
                "confidence": classification.confidence,
                "reasoning": classification.routing_reasoning
            }

        else:
            # Backend 4: Dense Semantic Vector RAG (via Advanced Retrieval Pipeline)
            retrieval_res = await retrieval_pipeline.retrieve(
                query=query,
                tenant_id=tenant_id,
                user_id=user_id,
                user_role=user_role,
                trace_id=trace_id
            )
            return {
                "route": intent.value,
                "backend": "Qdrant Dense Semantic Vector Index",
                "results": [c.text for c in retrieval_res.chunks],
                "confidence": classification.confidence,
                "reasoning": classification.routing_reasoning
            }


query_router = DynamicQueryRouter()
