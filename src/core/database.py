"""
Relational Storage & Live ACLs Engine (PostgreSQL / asyncpg / SQLAlchemy Async).

JS/TS Analogy:
    SQLAlchemy async models + asyncpg connection pool is equivalent to:
    - Prisma / Drizzle ORM configured with `pg.Pool` or `@neondatabase/serverless`.
    - `async with session.begin():` -> `await prisma.$transaction(async (tx) => { ... })`
    - `select(Model).where(...)` -> `prisma.model.findMany({ where: { ... } })`
"""

import datetime
from typing import AsyncGenerator, Optional, List
from sqlalchemy import (
    Column,
    String,
    Text,
    DateTime,
    Boolean,
    ForeignKey,
    Integer,
    UniqueConstraint,
    Index,
    select
)
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    AsyncEngine,
    create_async_engine,
    async_sessionmaker
)
from sqlalchemy.orm import declarative_base

from src.config import settings

# [WHY WE CHOSE THIS]:
# Decouple transactional relational data (ACID guarantees, real-time permission sync) from in-memory
# cache and vector index. Relational PostgreSQL holds the single source of truth for ACLs and deduplication,
# preventing stale permission vulnerabilities in high-throughput enterprise systems.

Base = declarative_base()


class Tenant(Base):
    """Multi-tenant isolation model representing an organization or workspace boundary."""
    __tablename__ = "tenants"

    id = Column(String(64), primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)


class User(Base):
    """User account entity associated with a tenant, holding RBAC roles (admin, member, auditor)."""
    __tablename__ = "users"

    id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    email = Column(String(255), nullable=False)
    role = Column(String(32), default="member", nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("tenant_id", "email", name="uq_tenant_user_email"),
    )


class SessionState(Base):
    """Long-term relational session persistence holding compacted memories and conversation metadata."""
    __tablename__ = "session_states"

    session_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(String(64), nullable=False)
    summary_memory = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow, nullable=False)


class ContentHash(Base):
    """Deduplication registry storing SHA-256 chunk hashes to skip reprocessing identical content."""
    __tablename__ = "content_hashes"

    hash_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    doc_id = Column(String(128), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("tenant_id", "hash_id", name="uq_tenant_hash"),
    )


class AgentCheckpoint(Base):
    """Durable checkpoint storage for agent execution graph transitions and replay."""
    __tablename__ = "agent_checkpoints"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    step_number = Column(Integer, nullable=False)
    state_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("task_id", "step_number", name="uq_task_step"),
    )


class HITLProposalRecord(Base):
    """Durable audit log for Human-In-The-Loop proposals and live commit decisions."""
    __tablename__ = "hitl_proposals"

    proposal_id = Column(String(64), primary_key=True)
    task_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False)
    action_name = Column(String(64), nullable=False)
    target_resource = Column(String(128), nullable=False)
    payload_json = Column(Text, nullable=False)
    idempotency_key = Column(String(64), nullable=False, unique=True)
    status = Column(String(32), default="PENDING", nullable=False)
    operator_id = Column(String(64), nullable=True)
    operator_comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    committed_at = Column(DateTime, nullable=True)


class DocumentACL(Base):
    """Access Control List (ACL) security entity enforcing granular permissions per document."""
    __tablename__ = "document_acls"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(String(64), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    doc_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(64), nullable=True, index=True)
    role_required = Column(String(32), default="member", nullable=False)
    is_revoked = Column(Boolean, default=False, nullable=False)
    # Bi-Temporal Versioning (Step 1 requirement: valid_from, valid_to for time-travel ACL and recency checks)
    # JS/TS Analogy: Temporal validity range `{ validFrom: Date, validTo?: Date }`
    valid_from = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    valid_to = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("ix_doc_acl_lookup", "tenant_id", "doc_id", "user_id", "is_revoked"),
    )


class DatabaseManager:
    """Manages async database connection pools and session lifecycles."""

    def __init__(self, db_url: Optional[str] = None):
        """
        Initializes the database manager with an async connection URL (PostgreSQL asyncpg or SQLite aiosqlite).

        Args:
            db_url (Optional[str]): Database connection string or URI. (default: None)
        """
        self.db_url = db_url or "sqlite+aiosqlite:///./genai_platform.db"
        self._init_engine(self.db_url)

    def _init_engine(self, url: str):
        """
        Creates the SQLAlchemy AsyncEngine and sessionmaker pool bound to the connection URL.

        Args:
            url (str): Parameter for url.
        """
        self.engine: AsyncEngine = create_async_engine(
            url,
            echo=False
        )
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False
        )

    async def init_db(self):
        """
        Creates tables in database.
        """
        try:
            async with self.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        except Exception:
            pass

    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """
        Asynchronous context generator yielding an isolated database session.

        Guarantees rollback on unhandled exceptions and ensures connection closure.

        Returns:
            AsyncGenerator[AsyncSession, None]: Instance of `AsyncGenerator[AsyncSession, None]`.
        """
        async with self.session_factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()


db_manager = DatabaseManager()
