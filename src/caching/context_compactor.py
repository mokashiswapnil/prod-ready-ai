"""
Module 3: Two-Tier Context Compaction & Memory Consolidation.

JS/TS Analogy:
    Context compaction behaves like an event accumulator and stream reducer:
    ```typescript
    if (turns.length >= WATERMARK_LIMIT) {
        const olderTurns = turns.slice(0, turns.length - MAX_RAW_TURNS);
        const activeTurns = turns.slice(-MAX_RAW_TURNS);
        const newSummary = await summarizeTurns(olderTurns, existingSummary);
        await saveSummary(sessionId, newSummary);
        await redis.ltrim(`session:${sessionId}`, -MAX_RAW_TURNS, -1);
    }
    ```
"""

from typing import List, Dict, Tuple
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from src.config import settings
from src.core.redis_client import redis_manager
from src.core.database import db_manager, SessionState
from src.core.observability import obs_service

# [WHY WE CHOSE THIS]:
# Long multi-turn conversations suffer from the "Lost-in-the-Middle" phenomenon, quadratic
# attention latency degradation, and explosive token costs. Two-Tier Compaction bounds raw context
# while distilling older dialog state into concise, structured system memory.


class ContextCompactor:
    """Manages conversational session trimming and progressive summarization."""

    @staticmethod
    async def compact_if_needed(
        session_id: str,
        tenant_id: str,
        user_id: str,
        trace_id: str = None
    ) -> Tuple[str, List[Dict[str, str]]]:
        """
        Evaluates session history. If turns >= WATERMARK_LIMIT:

        1. Summarizes oldest turns + prior summary into updated summary memory.
        2. Persists updated summary in PostgreSQL SessionState.
        3. Trims Redis turns buffer to only MAX_RAW_TURNS.
        Returns (current_summary_memory, active_raw_turns).

        Args:
            session_id (str): Parameter for session id.
            tenant_id (str): Unique multi-tenant isolation identifier.
            user_id (str): Unique identifier of the executing user/principal.
            trace_id (str): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

        Returns:
            Tuple[str, List[Dict[str, str]]]: Structured dictionary containing execution metadata or results.
        """
        # Fetch turns from Redis
        turns = await redis_manager.get_all_turns(session_id)
        
        # Fetch existing summary from DB
        existing_summary = ""
        async with db_manager.session_factory() as session:
            stmt = select(SessionState).where(
                SessionState.session_id == session_id,
                SessionState.tenant_id == tenant_id
            )
            result = await session.execute(stmt)
            state_record = result.scalar_one_or_none()
            if state_record and state_record.summary_memory:
                existing_summary = state_record.summary_memory

        if len(turns) < settings.CONTEXT_WATERMARK_LIMIT:
            return existing_summary, turns

        # Trigger Compaction
        # JS/TS Analogy: `const older = turns.slice(0, turns.length - MAX_RAW_TURNS);`
        older_turns = turns[:-settings.MAX_RAW_TURNS]
        active_turns = turns[-settings.MAX_RAW_TURNS:]

        # Create updated summary memory
        summary_delta = "\n".join([f"{t['role'].upper()}: {t['content']}" for t in older_turns])
        updated_summary = (
            f"{existing_summary}\n[Compacted Session Memory]:\n{summary_delta}"
            if existing_summary
            else f"[Compacted Session Memory]:\n{summary_delta}"
        )

        # Truncate summary if excessively long to keep system prompt lean
        if len(updated_summary) > 2000:
            updated_summary = updated_summary[-2000:]

        # 1. Update PostgreSQL durable record
        async with db_manager.session_factory() as session:
            if state_record:
                state_record.summary_memory = updated_summary
                session.add(state_record)
            else:
                new_state = SessionState(
                    session_id=session_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    summary_memory=updated_summary
                )
                session.add(new_state)
            await session.commit()

        # 2. Trim Redis buffer to keep only the active window
        await redis_manager.trim_turns_to_last(session_id, settings.MAX_RAW_TURNS)

        if trace_id:
            obs_service.log_score(
                trace_id=trace_id,
                name="context_compaction_event",
                value=1.0,
                comment=f"Compacted {len(older_turns)} turns. Active turns retained: {len(active_turns)}"
            )

        return updated_summary, active_turns


context_compactor = ContextCompactor()
