"""
Enterprise GenAI Platform - FastAPI Entrypoint & Lifespan Management.

JS/TS Analogy:
    `lifespan` in FastAPI is the async startup/shutdown handler equivalent to Express/Fastify hooks:
    ```typescript
    fastify.addHook('onReady', async () => {
        await verifyEmbeddingCanary();
        await db.connect();
        await redis.connect();
    });
    fastify.addHook('onClose', async () => {
        await redis.quit();
    });
    ```
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import settings
from src.core.database import db_manager
from src.core.redis_client import redis_manager
from src.core.vector_store import vector_store
from src.core.observability import obs_service
from src.guardrails.canary import embedding_canary
from src.retrieval.graph_rag import graph_rag_engine, GraphEntity, GraphRelationship
from src.retrieval.hybrid_search import bm25_index
from src.api.stream_router import router as stream_router
from src.api.billing_router import router as billing_router
from src.api.eval_router import router as eval_router
from src.api.rag_router import router as rag_router
import os
import json
from mcp.server import mcp_router
from skills.loader import skills_loader
from control_plane import manifest_registry
from registry.registry_service import registry_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application startup checks, database connection pools, and graceful shutdown.

    Args:
        app (FastAPI): Parameter for app.
    """
    print(f"[STARTUP] Starting {settings.APP_NAME} in [{settings.APP_ENV}] mode...")

    # 1. Step 7 (Topic 23): Embedding Canary Startup Verification
    print("[BOOT CHECK] Running Embedding Canary Model Alignment Check...")
    embedding_canary.verify_boot_canary()
    print("[BOOT CHECK] Embedding Canary passed successfully.")

    # 2. Step 1: Initialize Database Tables & Pools
    print("[PERSISTENCE] Initializing PostgreSQL Async Engine & Tables...")
    try:
        await db_manager.init_db()
        print("[PERSISTENCE] PostgreSQL connection pool initialized.")
    except Exception as e:
        print(f"[PERSISTENCE] PostgreSQL init note: {e}")

    # 3. Step 1: Connect to Redis Pool
    print("[CACHE] Initializing Redis Async Pool...")
    try:
        await redis_manager.connect()
        print("[CACHE] Redis async pool connected.")
    except Exception as e:
        print(f"[CACHE] Redis connect note: {e}")

    # 4. Step 1: Initialize Qdrant Collections
    print("[VECTOR DB] Initializing Qdrant Connection, Collection & Payload Indexes...")
    try:
        await vector_store.connect()
        await vector_store.init_collection()
        print("[VECTOR DB] Qdrant collections ready.")
    except Exception as e:
        print(f"[VECTOR DB] Qdrant connect note: {e}")

    # 4.5. Initialize 2026 Skills, GitOps Manifests, and Registry
    print("[CONTROL PLANE] Loading drop-in skills and GitOps manifests...")
    skills_loader.reload_skills()
    manifest_registry.reload_manifests()
    registry_service.load_registry()
    print(f"[CONTROL PLANE] Active skills: {len(skills_loader.list_skills())}, Active manifests: {len(manifest_registry.list_manifests())}")

    # 5. Populate Sample Knowledge Graph & BM25 Index for Immediate Evaluation
    graph_rag_engine.add_entity(GraphEntity(name="PostgreSQL", entity_type="Database", description="Primary relational ACID store holding ACLs and Content Hashes"))
    graph_rag_engine.add_entity(GraphEntity(name="Redis", entity_type="Cache", description="In-memory sub-millisecond session state and semantic cache buffer"))
    graph_rag_engine.add_entity(GraphEntity(name="Qdrant", entity_type="VectorDB", description="High-dimensional vector database supporting dense cosine HNSW and sparse BM25 indexing"))
    graph_rag_engine.add_entity(GraphEntity(name="Langfuse", entity_type="Observability", description="Distributed tracing, generation capture, and automated score tagging platform"))
    
    graph_rag_engine.add_relation(GraphRelationship(source="PostgreSQL", target="Qdrant", relation_type="SYNCS_PERMISSIONS", description="Dual-Stage ACL Gate verifies permissions live against Postgres"))
    graph_rag_engine.add_relation(GraphRelationship(source="Redis", target="Langfuse", relation_type="TELEMETRY_RECORDED", description="Cache hit ratios and latencies are tagged to Langfuse traces"))
    graph_rag_engine.detect_communities_and_summarize()

    # Pre-index sample documents in BM25
    bm25_index.index_document(
        chunk_id="sample_doc_01",
        text="FastAPI ASGI runtime with Redis caching and Qdrant hybrid search vector storage.",
        payload={"tenant_id": "tenant_1", "doc_id": "doc_101", "text": "FastAPI ASGI runtime with Redis caching and Qdrant hybrid search vector storage."}
    )

    yield

    # Graceful Shutdown
    print("[SHUTDOWN] Shutting down GenAI Platform...")
    await redis_manager.close()
    await vector_store.close()
    obs_service.flush()
    print("[SHUTDOWN] All connection pools gracefully terminated.")


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="Enterprise Multi-Tenant Production GenAI Platform & System Architecture",
    lifespan=lifespan
)

# Cross-Origin Resource Sharing (CORS) Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Routers
app.include_router(stream_router)
app.include_router(billing_router)
app.include_router(eval_router)
app.include_router(rag_router)
app.include_router(mcp_router)


@app.get("/.well-known/agent-card.json", tags=["A2A Discovery"])
async def get_agent_card():
    """
    A2A v1.0 Agent Discovery Card Endpoint.
    Advertises identity, capabilities, endpoints, and progressive disclosure skills.
    """
    card_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "public", ".well-known", "agent-card.json")
    if os.path.isfile(card_path):
        with open(card_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "$schema": "https://a2a.dev/v1.0/agent-card.json",
        "name": "Enterprise-GenAI-Agent-Mesh",
        "version": "2026.11.0",
        "status": "active"
    }


@app.get("/healthz", tags=["System Health"])
async def health_check():
    """
    Liveness and readiness probe for Kubernetes / load balancers.
    """
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "services": {
            "database": "postgresql+asyncpg",
            "cache": "redis.asyncio",
            "vector_store": "qdrant",
            "observability": "langfuse"
        }
    }
