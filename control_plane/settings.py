"""
Control Plane Configuration and Settings.
Loads strongly-typed runtime settings from environment variables or .env file.
"""

import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central 2026 Enterprise Control Plane Configuration.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Application & Environment
    APP_NAME: str = "Enterprise-GenAI-Platform"
    APP_ENV: str = "production"
    DEBUG: bool = False
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Security & RBAC
    SECRET_KEY: str = "enterprise-secret-key-2026"
    ALGORITHM: str = "HS256"
    EXPECTED_AUDIENCE: str = "agent-control-plane"

    # TypeSafe AI Jev System One Configuration
    # Pinned to specific model version instead of floating "jev-latest" to ensure calibrated probability thresholds
    TYPESAFE_API_KEY: Optional[str] = Field(default=None, description="TypeSafe AI API Key for Jev System One")
    TYPESAFE_MODEL_VERSION: str = Field(default="jev-1.13.0", description="Pinned Jev decision model version")
    TYPESAFE_API_URL: str = Field(default="https://api.typesafe.ai/v1/systemone", description="TypeSafe API Gateway URL")

    # Provider Keys
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None

    # Redis & Postgres
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "genai_platform"

    # Governance & Limits
    MAX_AGENT_TURNS: int = 8
    MAX_AGENT_HANDOFFS: int = 3
    SESSION_COST_CAP_USD: float = 10.00
    OBSERVATION_MASKING_CHAR_THRESHOLD: int = 3000


settings = Settings()
