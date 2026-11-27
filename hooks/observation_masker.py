"""
Observation Masking Engine.
Truncates tool outputs > 3,000 chars into a concise summary while storing the raw
payload in Redis/DB under a reference ID to prevent context flooding and exfiltration.
"""

import json
import logging
import uuid
from typing import Any, Dict, Optional, Tuple

from src.core.redis_client import redis_manager

logger = logging.getLogger("hooks.observation_masker")


class ObservationMasker:
    """Safeguards agent context window by capping tool observation sizes."""

    MAX_OBSERVATION_CHARS = 3000

    @classmethod
    async def mask_and_store(
        cls,
        raw_output: Any,
        tenant_id: str,
        tool_name: str,
        trace_id: Optional[str] = None
    ) -> Tuple[str, Optional[str]]:
        """
        Evaluates observation size. If > 3,000 characters, persists raw payload to Redis
        and returns a masked preview with reference ID.

        Returns:
            Tuple[str, Optional[str]]: (masked_summary, reference_id_or_none)
        """
        # Serialize to string
        if isinstance(raw_output, (dict, list)):
            serialized = json.dumps(raw_output, indent=2)
        else:
            serialized = str(raw_output)

        if len(serialized) <= cls.MAX_OBSERVATION_CHARS:
            return serialized, None

        ref_id = f"ref:obs:{uuid.uuid4().hex[:16]}"
        redis_key = f"obs:{tenant_id}:{ref_id}"

        # Persist full raw observation with 24h TTL
        try:
            await redis_manager.set(
                redis_key,
                json.dumps({
                    "ref_id": ref_id,
                    "tool_name": tool_name,
                    "tenant_id": tenant_id,
                    "trace_id": trace_id,
                    "raw_length": len(serialized),
                    "payload": raw_output
                }),
                ex=86400
            )
        except Exception as exc:
            logger.warning(f"Failed to persist raw observation to Redis: {exc}")

        head_preview = serialized[:1200]
        tail_preview = serialized[-800:]
        masked_summary = (
            f"[OBSERVATION MASKED - Total length: {len(serialized)} characters, exceeding {cls.MAX_OBSERVATION_CHARS} char threshold]\n"
            f"--- BEGIN TRUNCATED HEAD ---\n{head_preview}\n"
            f"--- [TRUNCATED {len(serialized) - 2000} CHARACTERS] ---\n"
            f"--- BEGIN TRUNCATED TAIL ---\n{tail_preview}\n"
            f"--- END TRUNCATED OBSERVATION ---\n"
            f"[RAW_PAYLOAD_REFERENCE_ID: {ref_id}] - Retrieve full payload via MCP resource if required."
        )

        return masked_summary, ref_id
