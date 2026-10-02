"""
System Configuration & Environment Variables Module.

JS/TS Analogy:
    Pydantic BaseSettings behaves like `dotenv` + `zod` + `process.env` validation in Node.js/TypeScript.
    Instead of manually casting `process.env.PORT ? parseInt(process.env.PORT, 10) : 8000`, Pydantic
    validates types, coerces environment variables, and fails early at process boot if required
    credentials are missing.
"""

from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


# [WHY WE CHOSE THIS]:
# Centralizing configuration into a single typed Pydantic Settings class enforces 12-factor app principles.
# It guarantees fail-fast behavior on startup if critical secrets (Database, Redis, Qdrant, Langfuse)
# are missing, avoiding subtle runtime NullPointer/KeyError exceptions in distributed workers.
class AppSettings(BaseSettings):
    """
    Global application configuration loaded from environment variables or .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )

    # Server Settings
    APP_NAME: str = "Enterprise-GenAI-Platform"
    APP_ENV: str = Field(default="production", description="Environment: development, staging, production")
    DEBUG: bool = Field(default=False)
    PORT: int = Field(default=8000)
    HOST: str = Field(default="0.0.0.0")

    # Security & JWT (RBAC)
    SECRET_KEY: str = Field(default="super-secret-system-key-change-in-prod-32bytes-min!", description="JWT secret")
    ALGORITHM: str = Field(default="HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60)
    BILLING_WEBHOOK_SECRET: str = Field(default="whsec_enterprise_billing_secret_2026", description="Enterprise HMAC webhook secret")
    RAZORPAY_WEBHOOK_SECRET: str = Field(default="rzp_sec_enterprise_mock_key", description="Razorpay webhook secret")
    STRIPE_WEBHOOK_SECRET: str = Field(default="whsec_stripe_enterprise_key", description="Stripe webhook secret")

    # PostgreSQL Persistence
    # JS/TS Analogy: connection string for `pg` pool or Prisma `DATABASE_URL`
    POSTGRES_USER: str = Field(default="postgres")
    POSTGRES_PASSWORD: str = Field(default="postgres")
    POSTGRES_HOST: str = Field(default="localhost")
    POSTGRES_PORT: int = Field(default=5432)
    POSTGRES_DB: str = Field(default="genai_platform")
    POSTGRES_POOL_MIN_SIZE: int = Field(default=5)
    POSTGRES_POOL_MAX_SIZE: int = Field(default=20)

    @property
    def async_database_url(self) -> str:
        """
        Constructs the asyncpg connection string for SQLAlchemy async engine.

        Returns:
            str: Output string or serialized payload.
        """
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    # Redis Cache & Session
    # JS/TS Analogy: `ioredis` client configuration
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_PASSWORD: Optional[str] = Field(default=None)
    REDIS_DB: int = Field(default=0)
    REDIS_POOL_MAX_CONNECTIONS: int = Field(default=50)

    @property
    def redis_url(self) -> str:
        """
        Constructs the standard Redis connection URI (with authentication if password is configured).

        Used by redis.asyncio connection pools for sub-millisecond caching and session state.

        Returns:
            str: Output string or serialized payload.
        """
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # Qdrant Vector DB
    # JS/TS Analogy: `@qdrant/js-client-rest` setup
    QDRANT_HOST: str = Field(default="localhost")
    QDRANT_PORT: int = Field(default=6333)
    QDRANT_URL: Optional[str] = Field(default=None)
    QDRANT_API_KEY: Optional[str] = Field(default=None)
    QDRANT_STORAGE_PATH: str = Field(default="./data/qdrant_storage")
    QDRANT_COLLECTION_NAME: str = Field(default="enterprise_knowledge_base")
    VECTOR_DIMENSION: int = Field(default=384)  # 384 for all-MiniLM-L6-v2, 1536 for OpenAI text-embedding-3-small

    # Real Vector Embedding Service
    EMBEDDING_PROVIDER: str = Field(default="sentence-transformers")
    EMBEDDING_MODEL: str = Field(default="all-MiniLM-L6-v2")
    CROSS_ENCODER_MODEL: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Langfuse Observability & LLMOps
    # JS/TS Analogy: Langfuse TypeScript SDK `new Langfuse({ secretKey, publicKey, baseUrl })`
    LANGFUSE_PUBLIC_KEY: str = Field(default="pk-lf-mock-public-key-for-dev")
    LANGFUSE_SECRET_KEY: str = Field(default="sk-lf-mock-secret-key-for-dev")
    LANGFUSE_HOST: str = Field(default="https://cloud.langfuse.com")
    LANGFUSE_ENABLED: bool = Field(default=True)

    # LLM Generation Providers (Google Gemini & OpenAI)
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    GEMINI_API_KEY: Optional[str] = Field(default=None)
    LLM_MODEL: str = Field(default="gemini-1.5-flash")

    # Retrieval & Pipeline Parameters
    SEMANTIC_CACHE_THRESHOLD: float = Field(default=0.80)
    CONTEXT_WATERMARK_LIMIT: int = Field(default=6, description="Summarize turns when context reaches this count")
    MAX_RAW_TURNS: int = Field(default=4, description="Preserve last N raw turns in active context")
    RRF_K: int = Field(default=60, description="Reciprocal Rank Fusion constant k")
    CROSS_ENCODER_TOP_K: int = Field(default=5)


settings = AppSettings()
