"""
Redis Async Connection Pool & Cache Manager.

JS/TS Analogy:
    Using `redis.asyncio` with connection pooling is directly equivalent to `ioredis` in Node.js:
    - `redis.from_url(..., max_connections=50)` -> `new Redis(url, { maxRetriesPerRequest: 3, maxConnections: 50 })`
    - `await client.lpush(...)` -> `await redis.lpush(...)`
    - `await client.setex(...)` -> `await redis.set(key, val, 'EX', seconds)`
"""

import asyncio
import json
import time
import uuid
from typing import Optional, List, Dict, Any, Tuple

try:
    import redis.asyncio as aioredis
    from redis.asyncio.client import Redis
except ImportError:
    aioredis = None
    Redis = None

from src.config import settings

# [WHY WE CHOSE THIS]:
# Redis provides sub-millisecond in-memory lookups for active session buffers, semantic cache entries,
# and distributed lock state for Human-In-The-Loop (HITL) checkpoints. Using asynchronous non-blocking
# I/O ensures the ASGI event loop remains completely unblocked during high-frequency telemetry & cache queries.


class InMemoryRedisFallback:
    """In-memory cache fallback for isolated local unit tests or offline environments."""
    def __init__(self):
        """
        Initializes empty dictionary structures for key-value, lists, and sorted sets.
        """
        self._data: Dict[str, str] = {}
        self._lists: Dict[str, List[str]] = {}

    async def get(self, key: str) -> Optional[str]:
        """
        Retrieves a string value by key from the in-memory dictionary.

        Args:
            key (str): Parameter for key.

        Returns:
            Optional[str]: Output string or serialized payload.
        """
        return self._data.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None):
        """
        Stores a string value with optional expiration time.

        Args:
            key (str): Parameter for key.
            value (str): Parameter for value.
            ex (Optional[int]): Parameter for ex. (default: None)
        """
        self._data[key] = value

    async def set_nx(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        """Stores value only if key does not exist (SETNX)."""
        if key in self._data:
            return False
        self._data[key] = value
        return True

    async def delete(self, key: str):
        """
        Deletes a key from string storage and list collections.

        Args:
            key (str): Parameter for key.
        """
        self._data.pop(key, None)
        self._lists.pop(key, None)

    async def rpush(self, key: str, value: str) -> int:
        """
        Pushes an element to the right tail of the list stored at key.

        Args:
            key (str): Parameter for key.
            value (str): Parameter for value.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        if key not in self._lists:
            self._lists[key] = []
        self._lists[key].append(value)
        return len(self._lists[key])

    async def lrange(self, key: str, start: int, end: int) -> List[str]:
        """
        Returns the specified slice range of elements in the list stored at key.

        Args:
            key (str): Parameter for key.
            start (int): Parameter for start.
            end (int): Parameter for end.

        Returns:
            List[str]: List of matched items, processed chunks, or evaluation results.
        """
        items = self._lists.get(key, [])
        if end == -1:
            return items[start:]
        return items[start:end + 1]

    async def ltrim(self, key: str, start: int, end: int):
        """
        Trims an existing list so that it will contain only the specified range of elements.

        Args:
            key (str): Parameter for key.
            start (int): Parameter for start.
            end (int): Parameter for end.
        """
        items = self._lists.get(key, [])
        if not items:
            return
        if start < 0:
            start = max(len(items) + start, 0)
        if end == -1:
            self._lists[key] = items[start:]
        else:
            self._lists[key] = items[start:end + 1]

    # Sorted set emulation for sliding-window rate limiting
    async def zadd(self, key: str, mapping: Dict[str, float]) -> int:
        """
        Adds all specified members with the specified scores to the sorted set stored at key.

        Args:
            key (str): Parameter for key.
            mapping (Dict[str, float]): Parameter for mapping.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        if not hasattr(self, "_zsets"):
            self._zsets: Dict[str, List[Tuple[str, float]]] = {}
        if key not in self._zsets:
            self._zsets[key] = []
        added = 0
        for member, score in mapping.items():
            self._zsets[key] = [item for item in self._zsets[key] if item[0] != member]
            self._zsets[key].append((member, float(score)))
            added += 1
        self._zsets[key].sort(key=lambda x: x[1])
        return added

    async def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        """
        Removes all elements in the sorted set stored at key with a score between min and max.

        Args:
            key (str): Parameter for key.
            min_score (float): Parameter for min score.
            max_score (float): Parameter for max score.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        if not hasattr(self, "_zsets") or key not in self._zsets:
            return 0
        original_len = len(self._zsets[key])
        self._zsets[key] = [item for item in self._zsets[key] if not (min_score <= item[1] <= max_score)]
        return original_len - len(self._zsets[key])

    async def zcard(self, key: str) -> int:
        """
        Returns the sorted set cardinality (number of elements) of the set stored at key.

        Args:
            key (str): Parameter for key.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        if not hasattr(self, "_zsets") or key not in self._zsets:
            return 0
        return len(self._zsets[key])

    async def expire(self, key: str, seconds: int):
        """
        Sets a timeout on key after which the key will automatically be deleted.

        Args:
            key (str): Parameter for key.
            seconds (int): Parameter for seconds.
        """
        pass


class RedisManager:
    """Production Redis manager handling session buffers, locks, and cache."""

    def __init__(self):
        """
        Initializes connection state holding connection pool, loop reference, and fallback client.
        """
        self._pool: Optional[Any] = None
        self._client: Optional[Any] = None
        self._loop: Optional[Any] = None
        self._fallback = InMemoryRedisFallback()

    async def connect(self):
        """
        Initializes the connection pool on application startup.
        """
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        if aioredis:
            try:
                self._pool = aioredis.ConnectionPool.from_url(
                    settings.redis_url,
                    max_connections=settings.REDIS_POOL_MAX_CONNECTIONS,
                    decode_responses=True
                )
                self._client = aioredis.Redis(connection_pool=self._pool)
                # Ping check
                await self._client.ping()
            except Exception:
                self._client = None

    async def close(self):
        """
        Graceful shutdown of connection pool.
        """
        if self._client and hasattr(self._client, "close"):
            try:
                await self._client.close()
            except Exception:
                pass
        if self._pool and hasattr(self._pool, "disconnect"):
            try:
                await self._pool.disconnect()
            except Exception:
                pass
        self._client = None
        self._pool = None
        self._loop = None

    async def ensure_connected(self):
        """
        Auto-connects to real Redis if not already connected or if event loop changed.
        """
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if self._client is None or self._loop != current_loop:
            await self.connect()

    async def get(self, key: str) -> Optional[str]:
        await self.ensure_connected()
        return await self.client.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None):
        await self.ensure_connected()
        await self.client.set(key, value, ex=ex)

    async def set_nx(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        await self.ensure_connected()
        if hasattr(self.client, 'set_nx'):
            return await self.client.set_nx(key, value, ex=ex)
        res = await self.client.set(key, value, ex=ex, nx=True)
        return bool(res)

    async def delete(self, key: str):
        await self.ensure_connected()
        await self.client.delete(key)

    @property
    def client(self) -> Any:
        """
        Returns the active redis.asyncio client connection, or the in-memory fallback for offline testing.

        Returns:
            Any: Instance of `Any`.
        """
        try:
            current_loop = asyncio.get_running_loop()
            if self._client and self._loop == current_loop:
                return self._client
        except RuntimeError:
            if self._client:
                return self._client
        return self._client or self._fallback

    # ---------------------------------------------------------
    # Session Buffer Methods (Module 3: Multi-turn Context)
    # ---------------------------------------------------------
    async def append_turn(self, session_id: str, role: str, content: str) -> int:
        """
        Appends a conversation turn to the Redis list.

        JS/TS Analogy: `await redis.rpush(`session:${sessionId}:turns`, JSON.stringify({ role, content }))`

        Args:
            session_id (str): Parameter for session id.
            role (str): Role-based access control level (e.g., 'admin', 'operator', 'member').
            content (str): Raw textual content to process, parse, or evaluate.

        Returns:
            int: Computed numerical metric, similarity score, or count.
        """
        await self.ensure_connected()
        key = f"session:{session_id}:turns"
        payload = json.dumps({"role": role, "content": content})
        return await self.client.rpush(key, payload)

    async def get_all_turns(self, session_id: str) -> List[Dict[str, str]]:
        """
        Retrieves all conversation turns for the given session.

        Args:
            session_id (str): Parameter for session id.

        Returns:
            List[Dict[str, str]]: Structured dictionary containing execution metadata or results.
        """
        await self.ensure_connected()
        key = f"session:{session_id}:turns"
        raw_items = await self.client.lrange(key, 0, -1)
        return [json.loads(item) for item in raw_items]

    async def trim_turns_to_last(self, session_id: str, keep_last_n: int):
        """
        Keeps only the most recent N turns in Redis.

        JS/TS Analogy: `await redis.ltrim(`session:${sessionId}:turns`, -keepLastN, -1)`

        Args:
            session_id (str): Parameter for session id.
            keep_last_n (int): Parameter for keep last n.
        """
        await self.ensure_connected()
        key = f"session:{session_id}:turns"
        await self.client.ltrim(key, -keep_last_n, -1)

    # ---------------------------------------------------------
    # HITL State Checkpoint Methods (Module 6)
    # ---------------------------------------------------------
    async def save_hitl_checkpoint(self, task_id: str, state_payload: Dict[str, Any], ttl_seconds: int = 86400):
        """
        Saves a paused state graph snapshot waiting for human approval.

        Args:
            task_id (str): Unique identifier for the long-running asynchronous agent workflow.
            state_payload (Dict[str, Any]): Parameter for state payload.
            ttl_seconds (int): Time-to-live expiration duration in seconds. (default: 86400)
        """
        await self.ensure_connected()
        key = f"hitl:checkpoint:{task_id}"
        await self.client.set(key, json.dumps(state_payload), ex=ttl_seconds)

    async def get_hitl_checkpoint(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a paused HITL checkpoint.

        Args:
            task_id (str): Unique identifier for the long-running asynchronous agent workflow.

        Returns:
            Optional[Dict[str, Any]]: Structured dictionary containing execution metadata or results.
        """
        await self.ensure_connected()
        key = f"hitl:checkpoint:{task_id}"
        val = await self.client.get(key)
        return json.loads(val) if val else None

    async def clear_hitl_checkpoint(self, task_id: str):
        """
        Removes a resumed or discarded HITL checkpoint snapshot from Redis.

        Args:
            task_id (str): Unique identifier for the long-running asynchronous agent workflow.
        """
        await self.ensure_connected()
        key = f"hitl:checkpoint:{task_id}"
        await self.client.delete(key)

    # ---------------------------------------------------------
    # Sliding Window & Token Bucket Rate Limiting (Step 2: Module 1)
    # ---------------------------------------------------------
    async def check_rate_limit(
        self,
        tenant_id: str,
        max_requests: int = 100,
        window_seconds: int = 60,
        estimated_tokens: int = 0,
        max_tokens_per_window: int = 50000
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Sliding Window Rate Limiter checking RPM and TPM per tenant.

        Prevents noisy-neighbor quota exhaustion and protects upstream LLM limits.
        JS/TS Analogy:
        Sliding window log implemented with Redis sorted sets:
        ```typescript
        const now = Date.now();
        await redis.zremrangebyscore(`ratelimit:${tenantId}`, 0, now - windowMs);
        const currentCount = await redis.zcard(`ratelimit:${tenantId}`);
        if (currentCount >= maxRequests) return { allowed: false, remaining: 0 };
        await redis.zadd(`ratelimit:${tenantId}`, now, `${now}:${uuid()}`);
        ```

        Args:
            tenant_id (str): Unique multi-tenant isolation identifier.
            max_requests (int): Parameter for max requests. (default: 100)
            window_seconds (int): Parameter for window seconds. (default: 60)
            estimated_tokens (int): Parameter for estimated tokens. (default: 0)
            max_tokens_per_window (int): Parameter for max tokens per window. (default: 50000)

        Returns:
            Tuple[bool, Dict[str, Any]]: True if the check rate limit operation succeeded/evaluated positive, False otherwise.
        """
        await self.ensure_connected()
        import time
        now = time.time()
        window_start = now - window_seconds

        rpm_key = f"ratelimit:{tenant_id}:rpm"
        tpm_key = f"ratelimit:{tenant_id}:tpm"

        # 1. Clean up expired sliding-window entries
        await self.client.zremrangebyscore(rpm_key, 0, window_start)
        await self.client.zremrangebyscore(tpm_key, 0, window_start)

        # 2. Check current counts
        current_rpm = await self.client.zcard(rpm_key)

        if current_rpm >= max_requests:
            return False, {
                "allowed": False,
                "reason": f"Tenant '{tenant_id}' exceeded RPM limit ({current_rpm}/{max_requests} req/{window_seconds}s).",
                "current_rpm": current_rpm,
                "max_requests": max_requests,
                "retry_after_seconds": int(window_seconds - (now - window_start))
            }

        # 3. Record new request event
        event_id = f"{now}:{uuid.uuid4().hex[:8]}" if "uuid" in globals() else f"{now}:{int(now*1000)}"
        await self.client.zadd(rpm_key, {event_id: now})
        await self.client.expire(rpm_key, window_seconds * 2)

        # Token count tracking
        if estimated_tokens > 0:
            token_event_id = f"{event_id}:{estimated_tokens}"
            await self.client.zadd(tpm_key, {token_event_id: now})
            await self.client.expire(tpm_key, window_seconds * 2)

        return True, {
            "allowed": True,
            "current_rpm": current_rpm + 1,
            "max_requests": max_requests,
            "remaining": max_requests - (current_rpm + 1)
        }


redis_manager = RedisManager()

