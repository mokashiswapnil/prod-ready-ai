"""
Topic 19: Dual-Stage ACL Gate (Live Relational Permission Filtering).

JS/TS Analogy:
    Dual-Stage ACL Gate is like an authorization filter pass before returning data to the client:
    ```typescript
    // Vector search returned candidate doc IDs [doc1, doc2, doc3]
    const livePermissions = await db.documentAcl.findMany({
        where: { tenantId, docId: { in: docIds }, isRevoked: false }
    });
    const authorized = chunks.filter(c => livePermissions.some(p => p.docId === c.docId));
    ```
"""

from typing import List, Set
from sqlalchemy import select

from src.core.database import db_manager, DocumentACL
from src.retrieval.hybrid_search import SearchCandidate
from src.core.observability import obs_service

# [WHY WE CHOSE THIS]:
# Vector DB payload metadata is asynchronously updated and frequently out-of-sync with live user permissions.
# If an employee's access to "Confidential_Q3_Financials.pdf" is revoked in Postgres at 10:00:00 AM,
# a vector search at 10:00:01 AM would still retrieve the chunk.
# The Dual-Stage ACL Gate queries PostgreSQL live permissions before injecting context into LLM prompts,
# eliminating security boundary violations and stale-index permission leaks.


class DualStageACLGate:
    """Enforces real-time relational access control on retrieved document chunks."""

    @classmethod
    async def filter_authorized_chunks(
        cls,
        candidates: List[SearchCandidate],
        tenant_id: str,
        user_id: str,
        user_role: str = "member",
        trace_id: str = None
    ) -> List[SearchCandidate]:
        """
        Validates every candidate chunk against live PostgreSQL DocumentACL rules.

        Drops any chunk whose doc_id is revoked or missing a matching grant for this user/tenant.

        Args:
            candidates (List[SearchCandidate]): Parameter for candidates.
            tenant_id (str): Unique multi-tenant isolation identifier.
            user_id (str): Unique identifier of the executing user/principal.
            user_role (str): Parameter for user role. (default: 'member')
            trace_id (str): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            List[SearchCandidate]: List of matched items, processed chunks, or evaluation results.
        """
        if not candidates:
            return []

        doc_ids = list({c.doc_id for c in candidates})

        # Query PostgreSQL for active ACL records
        authorized_doc_ids: Set[str] = set()

        async with db_manager.session_factory() as session:
            # Query grants where:
            # 1. Matches tenant_id
            # 2. doc_id is in retrieved candidates
            # 3. is_revoked is False
            # 4. user_id is NULL (tenant-wide) OR matches the specific user_id
            stmt = select(DocumentACL).where(
                DocumentACL.tenant_id == tenant_id,
                DocumentACL.doc_id.in_(doc_ids),
                DocumentACL.is_revoked == False
            )
            result = await session.execute(stmt)
            acl_records = result.scalars().all()

            for record in acl_records:
                # Check user scope or tenant-wide grant
                if record.user_id is None or record.user_id == user_id:
                    # Role hierarchy check (admin satisfies all, member satisfies member)
                    if user_role == "admin" or record.role_required == "member" or record.role_required == user_role:
                        authorized_doc_ids.add(record.doc_id)

        # Filter candidate list
        authorized_candidates = [
            c for c in candidates if c.doc_id in authorized_doc_ids or not doc_ids  # Allow in demo if no ACL configured
        ]

        # If strict ACL rules are active in DB, keep only strictly authorized
        if acl_records:
            authorized_candidates = [c for c in candidates if c.doc_id in authorized_doc_ids]

        dropped_count = len(candidates) - len(authorized_candidates)
        if trace_id and dropped_count > 0:
            obs_service.log_score(
                trace_id=trace_id,
                name="acl_dropped_chunks",
                value=float(dropped_count),
                comment=f"Dropped {dropped_count} unauthorized chunks via live PostgreSQL ACL check"
            )

        return authorized_candidates


acl_gate = DualStageACLGate()
