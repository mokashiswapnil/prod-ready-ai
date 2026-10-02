"""
FastAPI Dependencies & Context Injections.

JS/TS Analogy:
    FastAPI `Depends` operates as an inversion-of-control (IoC) dependency container
    similar to NestJS injectors or tRPC context builders:
    ```typescript
    export const createContext = async ({ req }: CreateExpressContextOptions) => {
        const principal = await authenticateUser(req);
        return { principal, db, redis };
    };
    ```
"""

from typing import AsyncGenerator
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.database import db_manager
from src.security.auth import get_current_principal, AuthenticatedPrincipal


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Dependency injecting active async SQLAlchemy session.

    Returns:
        AsyncGenerator[AsyncSession, None]: Instance of `AsyncGenerator[AsyncSession, None]`.
    """
    async with db_manager.session_factory() as session:
        yield session


def get_authenticated_user(
    principal: AuthenticatedPrincipal = Depends(get_current_principal)
) -> AuthenticatedPrincipal:
    """
    Dependency providing verified multi-tenant principal.

    Args:
        principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))

    Returns:
        AuthenticatedPrincipal: Instance of `AuthenticatedPrincipal`.
    """
    return principal
