# Complete Function & Method Reference (`def`)

> **Comprehensive Architectural & Technical API Reference**  
> This document provides complete, function-by-function (`def`) documentation for every module in `prod-ready-ai`. 
> Each entry details the function's signature, architectural role, input arguments, return values, exceptions, and operational details.

---

## Table of Contents

### Core Infrastructure
- [src/config.py](#srcconfigpy) (2 defs)
- [src/core/database.py](#srccoredatabasepy) (4 defs)
- [src/core/embeddings.py](#srccoreembeddingspy) (6 defs)
- [src/core/llm.py](#srccorellmpy) (3 defs)
- [src/core/observability.py](#srccoreobservabilitypy) (11 defs)
- [src/core/redis_client.py](#srccoreredis_clientpy) (28 defs)
- [src/core/vector_store.py](#srccorevector_storepy) (9 defs)
- [src/main.py](#srcmainpy) (3 defs)

### Security & Authentication
- [src/security/auth.py](#srcsecurityauthpy) (6 defs)
- [src/security/billing_signature.py](#srcsecuritybilling_signaturepy) (5 defs)
- [src/security/context.py](#srcsecuritycontextpy) (2 defs)
- [src/security/sanitizer.py](#srcsecuritysanitizerpy) (2 defs)

### Caching & Context Compaction
- [src/caching/context_compactor.py](#srccachingcontext_compactorpy) (1 defs)
- [src/caching/semantic_cache.py](#srccachingsemantic_cachepy) (4 defs)

### Retrieval & Search Topology
- [src/retrieval/acl_filter.py](#srcretrievalacl_filterpy) (1 defs)
- [src/retrieval/contextual.py](#srcretrievalcontextualpy) (9 defs)
- [src/retrieval/graph_rag.py](#srcretrievalgraph_ragpy) (6 defs)
- [src/retrieval/hybrid_search.py](#srcretrievalhybrid_searchpy) (8 defs)
- [src/retrieval/hyde_raptor.py](#srcretrievalhyde_raptorpy) (3 defs)
- [src/retrieval/long_context.py](#srcretrievallong_contextpy) (2 defs)
- [src/retrieval/neo4j_graphrag.py](#srcretrievalneo4j_graphragpy) (8 defs)
- [src/retrieval/pipeline.py](#srcretrievalpipelinepy) (1 defs)
- [src/retrieval/reranker.py](#srcretrievalrerankerpy) (5 defs)
- [src/retrieval/router.py](#srcretrievalrouterpy) (2 defs)

### CRAG (Corrective RAG) & Recovery
- [src/crag/grader.py](#srccraggraderpy) (1 defs)
- [src/crag/recovery.py](#srccragrecoverypy) (4 defs)

### Autonomous Multi-Agent System
- [src/agents/optimizer.py](#srcagentsoptimizerpy) (2 defs)
- [src/agents/state_machine.py](#srcagentsstate_machinepy) (4 defs)
- [src/agents/supervisor.py](#srcagentssupervisorpy) (1 defs)
- [src/agents/tool_gateway.py](#srcagentstool_gatewaypy) (6 defs)
- [src/agents/workers.py](#srcagentsworkerspy) (12 defs)

### Guardrails & Drift Detection
- [src/guardrails/canary.py](#srcguardrailscanarypy) (2 defs)
- [src/guardrails/nli_egress.py](#srcguardrailsnli_egresspy) (3 defs)

### Data Operations & Ingestion
- [src/data_ops/blue_green.py](#srcdata_opsblue_greenpy) (2 defs)
- [src/data_ops/dedup.py](#srcdata_opsdeduppy) (3 defs)
- [src/data_ops/ingestion_pipeline.py](#srcdata_opsingestion_pipelinepy) (1 defs)
- [src/data_ops/tombstoning.py](#srcdata_opstombstoningpy) (1 defs)

### Evaluations & Playbooks
- [src/evals/ci_eval_gate.py](#srcevalsci_eval_gatepy) (7 defs)
- [src/evals/debugging_playbooks.py](#srcevalsdebugging_playbookspy) (3 defs)
- [src/evals/multimodal_eval.py](#srcevalsmultimodal_evalpy) (3 defs)

### API Routers & Endpoints
- [src/api/billing_router.py](#srcapibilling_routerpy) (3 defs)
- [src/api/dependencies.py](#srcapidependenciespy) (2 defs)
- [src/api/eval_router.py](#srcapieval_routerpy) (3 defs)
- [src/api/stream_router.py](#srcapistream_routerpy) (11 defs)

---

# Core Infrastructure

## `src/config.py`
<a id='srcconfigpy'></a>

*System Configuration & Environment Variables Module.

JS/TS Analogy:
    Pydantic BaseSettings behaves like `dotenv` + `zod` + `process.env` validation in Node.js/TypeScript.
    Instead of manually casting `process.env.PORT ? parseInt(process.env.PORT, 10) : 8000`, Pydantic
    validates types, coerces environment variables, and fails early at process boot if required
    credentials are missing.*

**Total Definitions:** 2

### `AppSettings.async_database_url`

```python
def async_database_url(self) -> str
```

**Description:**  
Constructs the asyncpg connection string for SQLAlchemy async engine.

Returns:
    str: Output string or serialized payload.

**Returns:** `str`

[Source: src/config.py#L57](file:///D:/Projects/prod-ready-ai/src/config.py#L57)

---

### `AppSettings.redis_url`

```python
def redis_url(self) -> str
```

**Description:**  
Constructs the standard Redis connection URI (with authentication if password is configured).

Used by redis.asyncio connection pools for sub-millisecond caching and session state.

Returns:
    str: Output string or serialized payload.

**Returns:** `str`

[Source: src/config.py#L75](file:///D:/Projects/prod-ready-ai/src/config.py#L75)

---

## `src/core/database.py`
<a id='srccoredatabasepy'></a>

*Relational Storage & Live ACLs Engine (PostgreSQL / asyncpg / SQLAlchemy Async).

JS/TS Analogy:
    SQLAlchemy async models + asyncpg connection pool is equivalent to:
    - Prisma / Drizzle ORM configured with `pg.Pool` or `@neondatabase/serverless`.
    - `async with session.begin():` -> `await prisma.$transaction(async (tx) => { ... })`
    - `select(Model).where(...)` -> `prisma.model.findMany({ where: { ... } })`*

**Total Definitions:** 4

### `DatabaseManager.__init__`

```python
def __init__(self, db_url: Optional[str] = None)
```

**Description:**  
Initializes the database manager with an async connection URL (PostgreSQL asyncpg or SQLite aiosqlite).

Args:
    db_url (Optional[str]): Database connection string or URI. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `db_url` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/database.py#L154](file:///D:/Projects/prod-ready-ai/src/core/database.py#L154)

---

### `DatabaseManager._init_engine`

```python
def _init_engine(self, url: str)
```

**Description:**  
Creates the SQLAlchemy AsyncEngine and sessionmaker pool bound to the connection URL.

Args:
    url (str): Parameter for url.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `url` | `str` | Required |

**Returns:** `None / Inferred`

[Source: src/core/database.py#L164](file:///D:/Projects/prod-ready-ai/src/core/database.py#L164)

---

### `DatabaseManager.init_db`

```python
async def init_db(self)
```

**Description:**  
Creates tables in database.

**Returns:** `None / Inferred`

[Source: src/core/database.py#L181](file:///D:/Projects/prod-ready-ai/src/core/database.py#L181)

---

### `DatabaseManager.get_session`

```python
async def get_session(self) -> AsyncGenerator[AsyncSession, None]
```

**Description:**  
Asynchronous context generator yielding an isolated database session.

Guarantees rollback on unhandled exceptions and ensures connection closure.

Returns:
    AsyncGenerator[AsyncSession, None]: Instance of `AsyncGenerator[AsyncSession, None]`.

**Returns:** `AsyncGenerator[AsyncSession, None]`

[Source: src/core/database.py#L191](file:///D:/Projects/prod-ready-ai/src/core/database.py#L191)

---

## `src/core/embeddings.py`
<a id='srccoreembeddingspy'></a>

*Real Vector Embedding Service Module.

Provides real semantic dense vector embeddings using SentenceTransformers
(or OpenAI / HuggingFace TEI endpoints when configured).
Replaces dummy/mock pseudo-random hash functions with actual high-dimensional
semantic representations.*

**Total Definitions:** 6

### `EmbeddingService.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the embedding service container with thread-safe double-checked locking.

**Returns:** `None / Inferred`

[Source: src/core/embeddings.py#L20](file:///D:/Projects/prod-ready-ai/src/core/embeddings.py#L20)

---

### `EmbeddingService._ensure_model_loaded`

```python
def _ensure_model_loaded(self)
```

**Description:**  
Loads the SentenceTransformer neural weights into memory on first request.

Uses double-checked locking to avoid duplicate loading in concurrent multi-threaded environments.

Raises:
    RuntimeError: If an error or invalid state occurs during execution.

**Returns:** `None / Inferred`

[Source: src/core/embeddings.py#L28](file:///D:/Projects/prod-ready-ai/src/core/embeddings.py#L28)

---

### `EmbeddingService.dimension`

```python
def dimension(self) -> int
```

**Description:**  
Returns the dense vector dimensionality (e.g., 384 for all-MiniLM-L6-v2) for index allocation.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Returns:** `int`

[Source: src/core/embeddings.py#L53](file:///D:/Projects/prod-ready-ai/src/core/embeddings.py#L53)

---

### `EmbeddingService.get_embedding`

```python
def get_embedding(self, text: str) -> List[float]
```

**Description:**  
Computes a normalized dense vector embedding for a single text string.

Args:
    text (str): Raw textual content to process, parse, or evaluate.

Returns:
    List[float]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |

**Returns:** `List[float]`

[Source: src/core/embeddings.py#L67](file:///D:/Projects/prod-ready-ai/src/core/embeddings.py#L67)

---

### `EmbeddingService.get_embeddings`

```python
def get_embeddings(self, texts: List[str]) -> List[List[float]]
```

**Description:**  
Computes normalized dense vector embeddings for a batch of texts.

Args:
    texts (List[str]): Parameter for texts.

Returns:
    List[List[float]]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `texts` | `List[str]` | Required |

**Returns:** `List[List[float]]`

[Source: src/core/embeddings.py#L86](file:///D:/Projects/prod-ready-ai/src/core/embeddings.py#L86)

---

### `EmbeddingService.get_token_embeddings`

```python
def get_token_embeddings(self, tokens: List[str], dim: Optional[int] = None) -> np.ndarray
```

**Description:**  
Computes per-token embedding matrix for ColBERT late-interaction MaxSim scoring.

Args:
    tokens (List[str]): Parameter for tokens.
    dim (Optional[int]): Parameter for dim. (default: None)

Returns:
    np.ndarray: Instance of `np.ndarray`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tokens` | `List[str]` | Required |
| `dim` | `Optional[int]` | Default: `None` |

**Returns:** `np.ndarray`

[Source: src/core/embeddings.py#L106](file:///D:/Projects/prod-ready-ai/src/core/embeddings.py#L106)

---

## `src/core/llm.py`
<a id='srccorellmpy'></a>

*Unified LLM Generation Service Module.

Provides robust, multi-provider LLM inference (Google Gemini, OpenAI, or Local/Fallback)
for HyDE query expansion, RAPTOR hierarchical summarization, Contextual headers,
and Agent execution.*

**Total Definitions:** 3

### `LLMService.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the multi-provider LLM router state container.

**Returns:** `None / Inferred`

[Source: src/core/llm.py#L21](file:///D:/Projects/prod-ready-ai/src/core/llm.py#L21)

---

### `LLMService._init_clients`

```python
def _init_clients(self)
```

**Description:**  
Lazily initializes official SDK clients for OpenAI and Google Gemini using configured API keys.

Gracefully logs warnings if credentials are absent and enables offline deterministic fallbacks.

**Returns:** `None / Inferred`

[Source: src/core/llm.py#L29](file:///D:/Projects/prod-ready-ai/src/core/llm.py#L29)

---

### `LLMService.generate`

```python
def generate(self, prompt: str, system_instruction: Optional[str] = None, max_tokens: int = 500, temperature: float = 0.2) -> Optional[str]
```

**Description:**  
Executes a real LLM generation call using the best available configured provider.

Returns None if no API provider is reachable.

Args:
    prompt (str): The natural language query or instruction string.
    system_instruction (Optional[str]): Parameter for system instruction. (default: None)
    max_tokens (int): Parameter for max tokens. (default: 500)
    temperature (float): Parameter for temperature. (default: 0.2)

Returns:
    Optional[str]: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `prompt` | `str` | Required |
| `system_instruction` | `Optional[str]` | Default: `None` |
| `max_tokens` | `int` | Default: `500` |
| `temperature` | `float` | Default: `0.2` |

**Returns:** `Optional[str]`

[Source: src/core/llm.py#L59](file:///D:/Projects/prod-ready-ai/src/core/llm.py#L59)

---

## `src/core/observability.py`
<a id='srccoreobservabilitypy'></a>

*Observability & LLMOps Client (Langfuse Async SDK).

JS/TS Analogy:
    Using `langfuse` in Python is identical to OpenTelemetry / Langfuse JS SDK:
    - Trace: `const trace = langfuse.trace({ name, userId, metadata })`
    - Span: `const span = trace.span({ name: "retrieval_step" })`
    - Generation: `trace.generation({ name: "llm_call", model, input, output, usage })`
    - Score: `trace.score({ name: "faithfulness", value: 0.95 })`*

**Total Definitions:** 11

### `InMemoryTraceRecorder.__init__`

```python
def __init__(self, name: str, user_id: str, tenant_id: str, trace_id: Optional[str] = None)
```

**Description:**  
Initializes an in-memory trace recorder to track spans, generations, and eval scores.

Args:
    name (str): Parameter for name.
    user_id (str): Unique identifier of the executing user/principal.
    tenant_id (str): Unique multi-tenant isolation identifier.
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `name` | `str` | Required |
| `user_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L31](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L31)

---

### `InMemoryTraceRecorder.span`

```python
def span(self, **kwargs)
```

**Description:**  
Records an execution span (e.g. latency, input metadata) in the active trace.

Args:
    **kwargs (Any): Parameter for **kwargs.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `**kwargs` | `Any` | Keyword arguments unpack |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L49](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L49)

---

### `InMemoryTraceRecorder.generation`

```python
def generation(self, **kwargs)
```

**Description:**  
Records an LLM generation event with model name, prompt tokens, and output completion.

Args:
    **kwargs (Any): Parameter for **kwargs.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `**kwargs` | `Any` | Keyword arguments unpack |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L59](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L59)

---

### `InMemoryTraceRecorder.score`

```python
def score(self, **kwargs)
```

**Description:**  
Attaches an evaluation score metric (faithfulness, relevancy, latency) to the trace.

Args:
    **kwargs (Any): Parameter for **kwargs.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `**kwargs` | `Any` | Keyword arguments unpack |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L69](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L69)

---

### `InMemoryTraceRecorder.end`

```python
def end(self, **kwargs)
```

**Description:**  
Concludes the trace lifecycle and records completion timestamps.

Args:
    **kwargs (Any): Parameter for **kwargs.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `**kwargs` | `Any` | Keyword arguments unpack |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L78](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L78)

---

### `ObservabilityService.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the observability service with Langfuse configuration.

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L95](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L95)

---

### `ObservabilityService.get_client`

```python
def get_client(self) -> Optional[Any]
```

**Description:**  
Returns the active Langfuse client instance if enabled and SDK is installed.

Returns:
    Optional[Any]: Instance of `Optional[Any]`.

**Returns:** `Optional[Any]`

[Source: src/core/observability.py#L102](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L102)

---

### `ObservabilityService.create_trace`

```python
def create_trace(self, name: str, user_id: str, tenant_id: str, session_id: Optional[str] = None, tags: Optional[list] = None, metadata: Optional[Dict[str, Any]] = None)
```

**Description:**  
Initializes a root trace for an incoming request or agent execution lifecycle.

Args:
    name (str): Parameter for name.
    user_id (str): Unique identifier of the executing user/principal.
    tenant_id (str): Unique multi-tenant isolation identifier.
    session_id (Optional[str]): Parameter for session id. (default: None)
    tags (Optional[list]): Parameter for tags. (default: None)
    metadata (Optional[Dict[str, Any]]): Arbitrary metadata dictionary associated with the payload or document. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `name` | `str` | Required |
| `user_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `session_id` | `Optional[str]` | Default: `None` |
| `tags` | `Optional[list]` | Default: `None` |
| `metadata` | `Optional[Dict[str, Any]]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L122](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L122)

---

### `ObservabilityService.log_score`

```python
def log_score(self, trace_id: str, name: str, value: float, comment: Optional[str] = None)
```

**Description:**  
Attaches an evaluation or operational score to a trace.

Example: cache_hit=1.0, faithfulness=0.94, latency=28.5ms

Args:
    trace_id (str): Optional distributed trace ID for Langfuse telemetry and observability.
    name (str): Parameter for name.
    value (float): Parameter for value.
    comment (Optional[str]): Parameter for comment. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `trace_id` | `str` | Required |
| `name` | `str` | Required |
| `value` | `float` | Required |
| `comment` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L160](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L160)

---

### `ObservabilityService.flush`

```python
def flush(self)
```

**Description:**  
Forces immediate batch transmission of pending events.

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L192](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L192)

---

### `observe_span`

```python
def observe_span(span_name: str)
```

**Description:**  
Decorator for wrapping functions in a Langfuse span.

JS/TS Analogy: Method decorator `@Span('span_name')` or Higher-Order Function `withSpan(name, fn)`.

Args:
    span_name (str): Parameter for span name.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `span_name` | `str` | Required |

**Returns:** `None / Inferred`

[Source: src/core/observability.py#L206](file:///D:/Projects/prod-ready-ai/src/core/observability.py#L206)

---

## `src/core/redis_client.py`
<a id='srccoreredis_clientpy'></a>

*Redis Async Connection Pool & Cache Manager.

JS/TS Analogy:
    Using `redis.asyncio` with connection pooling is directly equivalent to `ioredis` in Node.js:
    - `redis.from_url(..., max_connections=50)` -> `new Redis(url, { maxRetriesPerRequest: 3, maxConnections: 50 })`
    - `await client.lpush(...)` -> `await redis.lpush(...)`
    - `await client.setex(...)` -> `await redis.set(key, val, 'EX', seconds)`*

**Total Definitions:** 28

### `InMemoryRedisFallback.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes empty dictionary structures for key-value, lists, and sorted sets.

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L34](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L34)

---

### `InMemoryRedisFallback.get`

```python
async def get(self, key: str) -> Optional[str]
```

**Description:**  
Retrieves a string value by key from the in-memory dictionary.

Args:
    key (str): Parameter for key.

Returns:
    Optional[str]: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |

**Returns:** `Optional[str]`

[Source: src/core/redis_client.py#L41](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L41)

---

### `InMemoryRedisFallback.set`

```python
async def set(self, key: str, value: str, ex: Optional[int] = None)
```

**Description:**  
Stores a string value with optional expiration time.

Args:
    key (str): Parameter for key.
    value (str): Parameter for value.
    ex (Optional[int]): Parameter for ex. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `value` | `str` | Required |
| `ex` | `Optional[int]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L53](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L53)

---

### `InMemoryRedisFallback.set_nx`

```python
async def set_nx(self, key: str, value: str, ex: Optional[int] = None) -> bool
```

**Description:**  
Stores value only if key does not exist (SETNX).

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `value` | `str` | Required |
| `ex` | `Optional[int]` | Default: `None` |

**Returns:** `bool`

[Source: src/core/redis_client.py#L64](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L64)

---

### `InMemoryRedisFallback.delete`

```python
async def delete(self, key: str)
```

**Description:**  
Deletes a key from string storage and list collections.

Args:
    key (str): Parameter for key.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L71](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L71)

---

### `InMemoryRedisFallback.rpush`

```python
async def rpush(self, key: str, value: str) -> int
```

**Description:**  
Pushes an element to the right tail of the list stored at key.

Args:
    key (str): Parameter for key.
    value (str): Parameter for value.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `value` | `str` | Required |

**Returns:** `int`

[Source: src/core/redis_client.py#L81](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L81)

---

### `InMemoryRedisFallback.lrange`

```python
async def lrange(self, key: str, start: int, end: int) -> List[str]
```

**Description:**  
Returns the specified slice range of elements in the list stored at key.

Args:
    key (str): Parameter for key.
    start (int): Parameter for start.
    end (int): Parameter for end.

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `start` | `int` | Required |
| `end` | `int` | Required |

**Returns:** `List[str]`

[Source: src/core/redis_client.py#L97](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L97)

---

### `InMemoryRedisFallback.ltrim`

```python
async def ltrim(self, key: str, start: int, end: int)
```

**Description:**  
Trims an existing list so that it will contain only the specified range of elements.

Args:
    key (str): Parameter for key.
    start (int): Parameter for start.
    end (int): Parameter for end.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `start` | `int` | Required |
| `end` | `int` | Required |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L114](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L114)

---

### `InMemoryRedisFallback.zadd`

```python
async def zadd(self, key: str, mapping: Dict[str, float]) -> int
```

**Description:**  
Adds all specified members with the specified scores to the sorted set stored at key.

Args:
    key (str): Parameter for key.
    mapping (Dict[str, float]): Parameter for mapping.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `mapping` | `Dict[str, float]` | Required |

**Returns:** `int`

[Source: src/core/redis_client.py#L134](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L134)

---

### `InMemoryRedisFallback.zremrangebyscore`

```python
async def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int
```

**Description:**  
Removes all elements in the sorted set stored at key with a score between min and max.

Args:
    key (str): Parameter for key.
    min_score (float): Parameter for min score.
    max_score (float): Parameter for max score.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `min_score` | `float` | Required |
| `max_score` | `float` | Required |

**Returns:** `int`

[Source: src/core/redis_client.py#L157](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L157)

---

### `InMemoryRedisFallback.zcard`

```python
async def zcard(self, key: str) -> int
```

**Description:**  
Returns the sorted set cardinality (number of elements) of the set stored at key.

Args:
    key (str): Parameter for key.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |

**Returns:** `int`

[Source: src/core/redis_client.py#L175](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L175)

---

### `InMemoryRedisFallback.expire`

```python
async def expire(self, key: str, seconds: int)
```

**Description:**  
Sets a timeout on key after which the key will automatically be deleted.

Args:
    key (str): Parameter for key.
    seconds (int): Parameter for seconds.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `seconds` | `int` | Required |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L189](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L189)

---

### `RedisManager.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes connection state holding connection pool, loop reference, and fallback client.

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L203](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L203)

---

### `RedisManager.connect`

```python
async def connect(self)
```

**Description:**  
Initializes the connection pool on application startup.

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L212](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L212)

---

### `RedisManager.close`

```python
async def close(self)
```

**Description:**  
Graceful shutdown of connection pool.

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L234](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L234)

---

### `RedisManager.ensure_connected`

```python
async def ensure_connected(self)
```

**Description:**  
Auto-connects to real Redis if not already connected or if event loop changed.

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L252](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L252)

---

### `RedisManager.get`

```python
async def get(self, key: str) -> Optional[str]
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |

**Returns:** `Optional[str]`

[Source: src/core/redis_client.py#L264](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L264)

---

### `RedisManager.set`

```python
async def set(self, key: str, value: str, ex: Optional[int] = None)
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `value` | `str` | Required |
| `ex` | `Optional[int]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L268](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L268)

---

### `RedisManager.set_nx`

```python
async def set_nx(self, key: str, value: str, ex: Optional[int] = None) -> bool
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |
| `value` | `str` | Required |
| `ex` | `Optional[int]` | Default: `None` |

**Returns:** `bool`

[Source: src/core/redis_client.py#L272](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L272)

---

### `RedisManager.delete`

```python
async def delete(self, key: str)
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `key` | `str` | Required |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L279](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L279)

---

### `RedisManager.client`

```python
def client(self) -> Any
```

**Description:**  
Returns the active redis.asyncio client connection, or the in-memory fallback for offline testing.

Returns:
    Any: Instance of `Any`.

**Returns:** `Any`

[Source: src/core/redis_client.py#L284](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L284)

---

### `RedisManager.append_turn`

```python
async def append_turn(self, session_id: str, role: str, content: str) -> int
```

**Description:**  
Appends a conversation turn to the Redis list.

JS/TS Analogy: `await redis.rpush(`session:${sessionId}:turns`, JSON.stringify({ role, content }))`

Args:
    session_id (str): Parameter for session id.
    role (str): Role-based access control level (e.g., 'admin', 'operator', 'member').
    content (str): Raw textual content to process, parse, or evaluate.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `session_id` | `str` | Required |
| `role` | `str` | Required |
| `content` | `str` | Required |

**Returns:** `int`

[Source: src/core/redis_client.py#L303](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L303)

---

### `RedisManager.get_all_turns`

```python
async def get_all_turns(self, session_id: str) -> List[Dict[str, str]]
```

**Description:**  
Retrieves all conversation turns for the given session.

Args:
    session_id (str): Parameter for session id.

Returns:
    List[Dict[str, str]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `session_id` | `str` | Required |

**Returns:** `List[Dict[str, str]]`

[Source: src/core/redis_client.py#L322](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L322)

---

### `RedisManager.trim_turns_to_last`

```python
async def trim_turns_to_last(self, session_id: str, keep_last_n: int)
```

**Description:**  
Keeps only the most recent N turns in Redis.

JS/TS Analogy: `await redis.ltrim(`session:${sessionId}:turns`, -keepLastN, -1)`

Args:
    session_id (str): Parameter for session id.
    keep_last_n (int): Parameter for keep last n.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `session_id` | `str` | Required |
| `keep_last_n` | `int` | Required |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L337](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L337)

---

### `RedisManager.save_hitl_checkpoint`

```python
async def save_hitl_checkpoint(self, task_id: str, state_payload: Dict[str, Any], ttl_seconds: int = 86400)
```

**Description:**  
Saves a paused state graph snapshot waiting for human approval.

Args:
    task_id (str): Unique identifier for the long-running asynchronous agent workflow.
    state_payload (Dict[str, Any]): Parameter for state payload.
    ttl_seconds (int): Time-to-live expiration duration in seconds. (default: 86400)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `task_id` | `str` | Required |
| `state_payload` | `Dict[str, Any]` | Required |
| `ttl_seconds` | `int` | Default: `86400` |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L354](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L354)

---

### `RedisManager.get_hitl_checkpoint`

```python
async def get_hitl_checkpoint(self, task_id: str) -> Optional[Dict[str, Any]]
```

**Description:**  
Retrieves a paused HITL checkpoint.

Args:
    task_id (str): Unique identifier for the long-running asynchronous agent workflow.

Returns:
    Optional[Dict[str, Any]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `task_id` | `str` | Required |

**Returns:** `Optional[Dict[str, Any]]`

[Source: src/core/redis_client.py#L367](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L367)

---

### `RedisManager.clear_hitl_checkpoint`

```python
async def clear_hitl_checkpoint(self, task_id: str)
```

**Description:**  
Removes a resumed or discarded HITL checkpoint snapshot from Redis.

Args:
    task_id (str): Unique identifier for the long-running asynchronous agent workflow.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `task_id` | `str` | Required |

**Returns:** `None / Inferred`

[Source: src/core/redis_client.py#L382](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L382)

---

### `RedisManager.check_rate_limit`

```python
async def check_rate_limit(self, tenant_id: str, max_requests: int = 100, window_seconds: int = 60, estimated_tokens: int = 0, max_tokens_per_window: int = 50000) -> Tuple[bool, Dict[str, Any]]
```

**Description:**  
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

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tenant_id` | `str` | Required |
| `max_requests` | `int` | Default: `100` |
| `window_seconds` | `int` | Default: `60` |
| `estimated_tokens` | `int` | Default: `0` |
| `max_tokens_per_window` | `int` | Default: `50000` |

**Returns:** `Tuple[bool, Dict[str, Any]]`

[Source: src/core/redis_client.py#L396](file:///D:/Projects/prod-ready-ai/src/core/redis_client.py#L396)

---

## `src/core/vector_store.py`
<a id='srccorevector_storepy'></a>

*Vector Storage & Hybrid Search Engine (Qdrant Client).

ARCHITECTURAL COMPARISON: FILTERING STRATEGIES IN VECTOR DATABASES
1. Post-Filtering:
   - Approach: Perform top-K nearest-neighbor search on the unconstrained HNSW graph, then discard candidates that do not match metadata filters.
   - Fatal Flaw ("Filter Exhaustion"): If metadata filter matches only 1% of the dataset, a top-100 search might return 0 valid results after post-filtering.
2. Pre-Filtering:
   - Approach: Filter metadata first to isolate matching document IDs, then perform exhaustive brute-force vector search or construct temporary indexes.
   - Fatal Flaw: Destroys HNSW graph traversal performance when the subset is large, resulting in linear O(N) scan times.
3. Single-Stage In-Graph Payload Bitset Filtering (Qdrant Implementation):
   - Approach: Computes a compressed bitset/mask of matching IDs using payload inverted indexes, then consults this bitset *during* HNSW graph edge traversal.
   - Advantage: Guarantees zero filter exhaustion, preserves logarithmic O(log N) HNSW graph search speed, and enforces strict tenant isolation without separate physical collections.*

**Total Definitions:** 9

### `_format_point_id`

```python
def _format_point_id(raw_id: Any) -> str
```

**Description:**  
Ensures Qdrant receives a valid UUID or integer ID.

Args:
    raw_id (Any): Parameter for raw id.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `raw_id` | `Any` | Required |

**Returns:** `str`

[Source: src/core/vector_store.py#L33](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L33)

---

### `QdrantVectorStore.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the Qdrant vector database container with default collection configuration.

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L56](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L56)

---

### `QdrantVectorStore._ensure_connected`

```python
async def _ensure_connected(self)
```

**Description:**  
Auto-connects to real Qdrant service if not already connected or event loop changed.

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L64](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L64)

---

### `QdrantVectorStore.connect`

```python
async def connect(self)
```

**Description:**  
Initializes connection to Qdrant cluster (network daemon or embedded persistent storage engine).

Raises:
    RuntimeError: If an error or invalid state occurs during execution.

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L76](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L76)

---

### `QdrantVectorStore.close`

```python
async def close(self)
```

**Description:**  
Closes the client connection.

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L125](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L125)

---

### `QdrantVectorStore.init_collection`

```python
async def init_collection(self, collection_name: Optional[str] = None)
```

**Description:**  
Creates collection with payload indexes for single-stage in-graph bitset filtering

and HNSW/PQ optimizations.

Args:
    collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `collection_name` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L136](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L136)

---

### `QdrantVectorStore.upsert_chunks`

```python
async def upsert_chunks(self, points: List[Dict[str, Any]], collection_name: Optional[str] = None)
```

**Description:**  
Inserts or updates vector points in Qdrant with payload metadata.

Args:
    points (List[Dict[str, Any]]): Parameter for points.
    collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `points` | `List[Dict[str, Any]]` | Required |
| `collection_name` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L195](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L195)

---

### `QdrantVectorStore.dense_search`

```python
async def dense_search(self, query_vector: List[float], tenant_id: str, doc_type: Optional[str] = None, date_from: Optional[float] = None, date_to: Optional[float] = None, roles: Optional[List[str]] = None, limit: int = 10, score_threshold: Optional[float] = None, collection_name: Optional[str] = None) -> List[Dict[str, Any]]
```

**Description:**  
Executes Single-Stage In-Graph Payload Bitset Filtering in Qdrant.

Filters by tenant_id, document type, timestamp ranges, and RBAC roles simultaneously
during HNSW traversal to prevent filter exhaustion.

Args:
    query_vector (List[float]): Dense float embedding vector array.
    tenant_id (str): Unique multi-tenant isolation identifier.
    doc_type (Optional[str]): Parameter for doc type. (default: None)
    date_from (Optional[float]): Parameter for date from. (default: None)
    date_to (Optional[float]): Parameter for date to. (default: None)
    roles (Optional[List[str]]): Parameter for roles. (default: None)
    limit (int): Maximum number of candidate records or items to retrieve. (default: 10)
    score_threshold (Optional[float]): Minimum similarity or confidence score cut-off (0.0 to 1.0). (default: None)
    collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)

Returns:
    List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query_vector` | `List[float]` | Required |
| `tenant_id` | `str` | Required |
| `doc_type` | `Optional[str]` | Default: `None` |
| `date_from` | `Optional[float]` | Default: `None` |
| `date_to` | `Optional[float]` | Default: `None` |
| `roles` | `Optional[List[str]]` | Default: `None` |
| `limit` | `int` | Default: `10` |
| `score_threshold` | `Optional[float]` | Default: `None` |
| `collection_name` | `Optional[str]` | Default: `None` |

**Returns:** `List[Dict[str, Any]]`

[Source: src/core/vector_store.py#L238](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L238)

---

### `QdrantVectorStore.delete_by_doc_id`

```python
async def delete_by_doc_id(self, doc_id: str, tenant_id: str, collection_name: Optional[str] = None)
```

**Description:**  
Purges document vectors from Qdrant matching tenant and doc_id (CDC Tombstone).

Args:
    doc_id (str): Unique identifier for the document or chunk entity.
    tenant_id (str): Unique multi-tenant isolation identifier.
    collection_name (Optional[str]): Name of the vector collection or alias index. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `doc_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `collection_name` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/core/vector_store.py#L348](file:///D:/Projects/prod-ready-ai/src/core/vector_store.py#L348)

---

## `src/main.py`
<a id='srcmainpy'></a>

*Enterprise GenAI Platform - FastAPI Entrypoint & Lifespan Management.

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
    ```*

**Total Definitions:** 3

### `lifespan`

```python
async def lifespan(app: FastAPI)
```

**Description:**  
Manages application startup checks, database connection pools, and graceful shutdown.

Args:
    app (FastAPI): Parameter for app.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `app` | `FastAPI` | Required |

**Returns:** `None / Inferred`

[Source: src/main.py#L43](file:///D:/Projects/prod-ready-ai/src/main.py#L43)

---

### `get_agent_card`

```python
async def get_agent_card()
```

**Description:**  
A2A v1.0 Agent Discovery Card Endpoint.
Advertises identity, capabilities, endpoints, and progressive disclosure skills.

**Returns:** `None / Inferred`

[Source: src/main.py#L140](file:///D:/Projects/prod-ready-ai/src/main.py#L140)

---

### `health_check`

```python
async def health_check()
```

**Description:**  
Liveness and readiness probe for Kubernetes / load balancers.

**Returns:** `None / Inferred`

[Source: src/main.py#L158](file:///D:/Projects/prod-ready-ai/src/main.py#L158)

---

# Security & Authentication

## `src/security/auth.py`
<a id='srcsecurityauthpy'></a>

*Ingress Gateway, RBAC & Tenant Authentication (Module 1).

JS/TS Analogy:
    FastAPI `Depends()` is the Python equivalent of Express/NestJS middleware and guards:
    - Express: `app.use((req, res, next) => { ... })`
    - NestJS: `@UseGuards(JwtAuthGuard, RolesGuard)`
    - Pydantic models here serve the same role as Passport.js deserialized user objects.*

**Total Definitions:** 6

### `_manual_jwt_encode`

```python
def _manual_jwt_encode(payload: dict, secret: str) -> str
```

**Description:**  
Encodes and cryptographically signs a JSON payload as an HMAC-SHA256 JWT string.

Provides standard base64url serialization without requiring external C-extensions.

Args:
    payload (dict): Arbitrary metadata dictionary associated with the payload or document.
    secret (str): Cryptographic secret key used for HMAC signing or JWT verification.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `dict` | Required |
| `secret` | `str` | Required |

**Returns:** `str`

[Source: src/security/auth.py#L48](file:///D:/Projects/prod-ready-ai/src/security/auth.py#L48)

---

### `_manual_jwt_decode`

```python
def _manual_jwt_decode(token: str, secret: str) -> dict
```

**Description:**  
Decodes an HMAC-SHA256 JWT string and extracts the claims dictionary payload.

Validates token segment formatting and base64url padding.

Args:
    token (str): Encoded JWT token string.
    secret (str): Cryptographic secret key used for HMAC signing or JWT verification.

Returns:
    dict: Structured dictionary containing execution metadata or results.

Raises:
    ValueError: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `token` | `str` | Required |
| `secret` | `str` | Required |

**Returns:** `dict`

[Source: src/security/auth.py#L69](file:///D:/Projects/prod-ready-ai/src/security/auth.py#L69)

---

### `create_access_token`

```python
def create_access_token(data: dict, expires_delta_seconds: Optional[int] = None) -> str
```

**Description:**  
Helper for generating test or production JWT tokens.

Args:
    data (dict): Parameter for data.
    expires_delta_seconds (Optional[int]): Parameter for expires delta seconds. (default: None)

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `data` | `dict` | Required |
| `expires_delta_seconds` | `Optional[int]` | Default: `None` |

**Returns:** `str`

[Source: src/security/auth.py#L93](file:///D:/Projects/prod-ready-ai/src/security/auth.py#L93)

---

### `get_current_principal`

```python
async def get_current_principal(x_tenant_id: Optional[str] = Header(None, alias='X-Tenant-ID'), credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme)) -> AuthenticatedPrincipal
```

**Description:**  
FastAPI dependency validating tenant header and bearer JWT.

Binds the authenticated identity to ContextVars for downstream service consumption.

Args:
    x_tenant_id (Optional[str]): Parameter for x tenant id. (default: Header(None, alias='X-Tenant-ID'))
    credentials (Optional[HTTPAuthorizationCredentials]): Parameter for credentials. (default: Depends(security_scheme))

Returns:
    AuthenticatedPrincipal: Instance of `AuthenticatedPrincipal`.

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `x_tenant_id` | `Optional[str]` | Default: `Header(None, alias='X-Tenant-ID')` |
| `credentials` | `Optional[HTTPAuthorizationCredentials]` | Default: `Depends(security_scheme)` |

**Returns:** `AuthenticatedPrincipal`

[Source: src/security/auth.py#L115](file:///D:/Projects/prod-ready-ai/src/security/auth.py#L115)

---

### `require_roles`

```python
def require_roles(allowed_roles: List[str])
```

**Description:**  
Role-Based Access Control guard.

Args:
    allowed_roles (List[str]): Parameter for allowed roles.

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `allowed_roles` | `List[str]` | Required |

**Returns:** `None / Inferred`

[Source: src/security/auth.py#L208](file:///D:/Projects/prod-ready-ai/src/security/auth.py#L208)

---

### `check_tenant_rate_limit`

```python
async def check_tenant_rate_limit(principal: AuthenticatedPrincipal = Depends(get_current_principal)) -> AuthenticatedPrincipal
```

**Description:**  
Step 2: Tenant Rate Limiting & Quotas (RPM & TPM).

Checks tenant quota via sliding window in Redis to prevent noisy-neighbor quota exhaustion.
JS/TS Analogy:
Express rate limiter middleware:
`app.use(async (req, res, next) => { if (!await rateLimiter.consume(req.tenantId)) res.status(429).json(...) })`

Args:
    principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))

Returns:
    AuthenticatedPrincipal: Instance of `AuthenticatedPrincipal`.

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `principal` | `AuthenticatedPrincipal` | Default: `Depends(get_current_principal)` |

**Returns:** `AuthenticatedPrincipal`

[Source: src/security/auth.py#L229](file:///D:/Projects/prod-ready-ai/src/security/auth.py#L229)

---

## `src/security/billing_signature.py`
<a id='srcsecuritybilling_signaturepy'></a>

*Cryptographic Billing Signature & Webhook Verification Module.

Enforces HMAC-SHA256 tamper-proof signature verification and timestamp replay protection
for enterprise billing meters, token usage credit deductions, and external payment providers
(Stripe, Razorpay, Enterprise Billing Gateways).

JS/TS Analogy:
    Equivalent to Stripe/Razorpay webhook verification:
    ```typescript
    import crypto from 'crypto';
    const computed = crypto.createHmac('sha256', secret).update(payload).digest('hex');
    const isValid = crypto.timingSafeEqual(Buffer.from(signature), Buffer.from(computed));
    ```*

**Total Definitions:** 5

### `BillingSignatureVerifier.sign_payload`

```python
def sign_payload(payload: bytes, secret: str) -> str
```

**Description:**  
Generates a hexadecimal HMAC-SHA256 signature.

Args:
    payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
    secret (str): Cryptographic secret key used for HMAC signing or JWT verification.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `bytes` | Required |
| `secret` | `str` | Required |

**Returns:** `str`

[Source: src/security/billing_signature.py#L38](file:///D:/Projects/prod-ready-ai/src/security/billing_signature.py#L38)

---

### `BillingSignatureVerifier.verify_raw_hmac`

```python
def verify_raw_hmac(cls, payload: bytes, signature: str, secret: str) -> bool
```

**Description:**  
Constant-time HMAC-SHA256 signature verification preventing timing side-channel attacks.

Args:
    payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
    signature (str): Parameter for signature.
    secret (str): Cryptographic secret key used for HMAC signing or JWT verification.

Returns:
    bool: True if the verify raw hmac operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `bytes` | Required |
| `signature` | `str` | Required |
| `secret` | `str` | Required |

**Returns:** `bool`

[Source: src/security/billing_signature.py#L52](file:///D:/Projects/prod-ready-ai/src/security/billing_signature.py#L52)

---

### `BillingSignatureVerifier.verify_stripe_signature`

```python
def verify_stripe_signature(cls, payload: bytes, signature_header: str, secret: Optional[str] = None, tolerance_seconds: int = 300) -> BillingVerificationResult
```

**Description:**  
Verifies Stripe-Signature format: `t=<timestamp>,v1=<signature>`.

Enforces timestamp replay attack protection (default 300s window).

Args:
    payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
    signature_header (str): Parameter for signature header.
    secret (Optional[str]): Cryptographic secret key used for HMAC signing or JWT verification. (default: None)
    tolerance_seconds (int): Parameter for tolerance seconds. (default: 300)

Returns:
    BillingVerificationResult: Instance of `BillingVerificationResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `bytes` | Required |
| `signature_header` | `str` | Required |
| `secret` | `Optional[str]` | Default: `None` |
| `tolerance_seconds` | `int` | Default: `300` |

**Returns:** `BillingVerificationResult`

[Source: src/security/billing_signature.py#L70](file:///D:/Projects/prod-ready-ai/src/security/billing_signature.py#L70)

---

### `BillingSignatureVerifier.verify_razorpay_signature`

```python
def verify_razorpay_signature(cls, payload: bytes, signature: str, secret: Optional[str] = None) -> BillingVerificationResult
```

**Description:**  
Verifies Razorpay X-Razorpay-Signature header against raw webhook payload.

Args:
    payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
    signature (str): Parameter for signature.
    secret (Optional[str]): Cryptographic secret key used for HMAC signing or JWT verification. (default: None)

Returns:
    BillingVerificationResult: Instance of `BillingVerificationResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `bytes` | Required |
| `signature` | `str` | Required |
| `secret` | `Optional[str]` | Default: `None` |

**Returns:** `BillingVerificationResult`

[Source: src/security/billing_signature.py#L148](file:///D:/Projects/prod-ready-ai/src/security/billing_signature.py#L148)

---

### `BillingSignatureVerifier.verify_enterprise_billing_signature`

```python
def verify_enterprise_billing_signature(cls, payload: bytes, signature: str, timestamp: float, secret: Optional[str] = None, tolerance_seconds: int = 300) -> BillingVerificationResult
```

**Description:**  
Verifies internal enterprise usage metering / billing payload signature.

Combines payload and timestamp for tamper-proof token usage reporting.

Args:
    payload (bytes): Arbitrary metadata dictionary associated with the payload or document.
    signature (str): Parameter for signature.
    timestamp (float): Parameter for timestamp.
    secret (Optional[str]): Cryptographic secret key used for HMAC signing or JWT verification. (default: None)
    tolerance_seconds (int): Parameter for tolerance seconds. (default: 300)

Returns:
    BillingVerificationResult: Instance of `BillingVerificationResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `bytes` | Required |
| `signature` | `str` | Required |
| `timestamp` | `float` | Required |
| `secret` | `Optional[str]` | Default: `None` |
| `tolerance_seconds` | `int` | Default: `300` |

**Returns:** `BillingVerificationResult`

[Source: src/security/billing_signature.py#L181](file:///D:/Projects/prod-ready-ai/src/security/billing_signature.py#L181)

---

## `src/security/context.py`
<a id='srcsecuritycontextpy'></a>

*Request-Scoped Context Management.

JS/TS Analogy:
    `ContextVar` in Python is the direct counterpart to Node.js `AsyncLocalStorage`:
    ```typescript
    const requestContext = new AsyncLocalStorage<{ tenantId: string; userId: string }>();
    // Inside middleware:
    requestContext.run({ tenantId, userId }, () => next());
    // Inside any deep service function:
    const { tenantId } = requestContext.getStore()!;
    ```*

**Total Definitions:** 2

### `set_current_context`

```python
def set_current_context(ctx: RequestContext)
```

**Description:**  
Sets the request-scoped context for the current async execution branch.

Args:
    ctx (RequestContext): Parameter for ctx.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `ctx` | `RequestContext` | Required |

**Returns:** `None / Inferred`

[Source: src/security/context.py#L35](file:///D:/Projects/prod-ready-ai/src/security/context.py#L35)

---

### `get_current_context`

```python
def get_current_context() -> RequestContext
```

**Description:**  
Retrieves the request-scoped context, throwing an error if accessed outside a request.

Returns:
    RequestContext: Instance of `RequestContext`.

Raises:
    RuntimeError: If an error or invalid state occurs during execution.

**Returns:** `RequestContext`

[Source: src/security/context.py#L45](file:///D:/Projects/prod-ready-ai/src/security/context.py#L45)

---

## `src/security/sanitizer.py`
<a id='srcsecuritysanitizerpy'></a>

*Deterministic Input Sanitization, PII Masking & Prompt Injection Defense.

JS/TS Analogy:
    This module performs the equivalent of regex replacement pipelines and validation middleware
    in Node.js (e.g. `validator.js`, custom DOMPurify/sanitization passes, or regex guards):
    ```typescript
    const sanitized = input.replace(EMAIL_REGEX, "[REDACTED_EMAIL]");
    if (JAILBREAK_PATTERNS.some(p => p.test(input))) throw new SecurityException();
    ```*

**Total Definitions:** 2

### `SecuritySanitizer.sanitize_and_validate`

```python
def sanitize_and_validate(cls, raw_input: str) -> SanitizationResult
```

**Description:**  
Scans input for security violations and masks PII with deterministic redaction tokens.

Args:
    raw_input (str): Parameter for raw input.

Returns:
    SanitizationResult: Instance of `SanitizationResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `raw_input` | `str` | Required |

**Returns:** `SanitizationResult`

[Source: src/security/sanitizer.py#L55](file:///D:/Projects/prod-ready-ai/src/security/sanitizer.py#L55)

---

### `SecuritySanitizer.validate_sql_input`

```python
def validate_sql_input(cls, query_string: str) -> bool
```

**Description:**  
Checks for dangerous SQL injection patterns in raw agent tool inputs.

Args:
    query_string (str): Parameter for query string.

Returns:
    bool: True if the validate sql input operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query_string` | `str` | Required |

**Returns:** `bool`

[Source: src/security/sanitizer.py#L104](file:///D:/Projects/prod-ready-ai/src/security/sanitizer.py#L104)

---

# Caching & Context Compaction

## `src/caching/context_compactor.py`
<a id='srccachingcontext_compactorpy'></a>

*Module 3: Two-Tier Context Compaction & Memory Consolidation.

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
    ```*

**Total Definitions:** 1

### `ContextCompactor.compact_if_needed`

```python
async def compact_if_needed(session_id: str, tenant_id: str, user_id: str, trace_id: str = None) -> Tuple[str, List[Dict[str, str]]]
```

**Description:**  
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

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `session_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `user_id` | `str` | Required |
| `trace_id` | `str` | Default: `None` |

**Returns:** `Tuple[str, List[Dict[str, str]]]`

[Source: src/caching/context_compactor.py#L36](file:///D:/Projects/prod-ready-ai/src/caching/context_compactor.py#L36)

---

## `src/caching/semantic_cache.py`
<a id='srccachingsemantic_cachepy'></a>

*Topic 20: High-Performance Semantic Vector Caching (<30ms).

JS/TS Analogy:
    Semantic caching is like an intelligent LRU cache (e.g. `quick-lru` or Redis) that matches
    by cosine similarity rather than exact string equality:
    ```typescript
    // Instead of: cache.get(exactQueryString)
    // Semantic cache: const [hit] = await qdrant.search('cache', { vector: queryEmb, scoreThreshold: 0.96 });
    ```*

**Total Definitions:** 4

### `SemanticCacheManager.compute_embedding`

```python
def compute_embedding(text: str, dim: Optional[int] = None) -> List[float]
```

**Description:**  
Computes real semantic dense embedding using EmbeddingService.

Args:
    text (str): Raw textual content to process, parse, or evaluate.
    dim (Optional[int]): Parameter for dim. (default: None)

Returns:
    List[float]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |
| `dim` | `Optional[int]` | Default: `None` |

**Returns:** `List[float]`

[Source: src/caching/semantic_cache.py#L43](file:///D:/Projects/prod-ready-ai/src/caching/semantic_cache.py#L43)

---

### `SemanticCacheManager.get`

```python
async def get(self, query: str, tenant_id: str, trace_id: Optional[str] = None, is_user_specific: bool = False) -> SemanticCacheHit
```

**Description:**  
Searches the cache for semantically equivalent queries within the same tenant.

Threshold >= 0.96 ensures only virtually identical semantic intents trigger a cache hit.
Architectural Rule (Step 3):
Enforce caching ONLY for static/tenant policy queries. Strictly bypass caching for dynamic,
user-specific, or permission-sensitive requests (e.g. personal records, live ACL queries,
or real-time account balances) to eliminate stale metadata leaks.

Args:
    query (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)
    is_user_specific (bool): Parameter for is user specific. (default: False)

Returns:
    SemanticCacheHit: Instance of `SemanticCacheHit`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `tenant_id` | `str` | Required |
| `trace_id` | `Optional[str]` | Default: `None` |
| `is_user_specific` | `bool` | Default: `False` |

**Returns:** `SemanticCacheHit`

[Source: src/caching/semantic_cache.py#L59](file:///D:/Projects/prod-ready-ai/src/caching/semantic_cache.py#L59)

---

### `SemanticCacheManager._check_redis_exact`

```python
async def _check_redis_exact(self, query_hash: str) -> Optional[Dict[str, Any]]
```

**Description:**  
Performs sub-millisecond Tier-1 exact key lookup in Redis using the query SHA-256 hash.

Bypasses vector embedding computation entirely on cache hits.

Args:
    query_hash (str): Parameter for query hash.

Returns:
    Optional[Dict[str, Any]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query_hash` | `str` | Required |

**Returns:** `Optional[Dict[str, Any]]`

[Source: src/caching/semantic_cache.py#L153](file:///D:/Projects/prod-ready-ai/src/caching/semantic_cache.py#L153)

---

### `SemanticCacheManager.set`

```python
async def set(self, query: str, response: str, tenant_id: str, ttl_seconds: int = 86400)
```

**Description:**  
Stores new query response pair into both Redis exact key and Qdrant cache index.

Args:
    query (str): The natural language query or instruction string.
    response (str): LLM generated response or API output payload.
    tenant_id (str): Unique multi-tenant isolation identifier.
    ttl_seconds (int): Time-to-live expiration duration in seconds. (default: 86400)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `response` | `str` | Required |
| `tenant_id` | `str` | Required |
| `ttl_seconds` | `int` | Default: `86400` |

**Returns:** `None / Inferred`

[Source: src/caching/semantic_cache.py#L175](file:///D:/Projects/prod-ready-ai/src/caching/semantic_cache.py#L175)

---

# Retrieval & Search Topology

## `src/retrieval/acl_filter.py`
<a id='srcretrievalacl_filterpy'></a>

*Topic 19: Dual-Stage ACL Gate (Live Relational Permission Filtering).

JS/TS Analogy:
    Dual-Stage ACL Gate is like an authorization filter pass before returning data to the client:
    ```typescript
    // Vector search returned candidate doc IDs [doc1, doc2, doc3]
    const livePermissions = await db.documentAcl.findMany({
        where: { tenantId, docId: { in: docIds }, isRevoked: false }
    });
    const authorized = chunks.filter(c => livePermissions.some(p => p.docId === c.docId));
    ```*

**Total Definitions:** 1

### `DualStageACLGate.filter_authorized_chunks`

```python
async def filter_authorized_chunks(cls, candidates: List[SearchCandidate], tenant_id: str, user_id: str, user_role: str = 'member', trace_id: str = None) -> List[SearchCandidate]
```

**Description:**  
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

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `candidates` | `List[SearchCandidate]` | Required |
| `tenant_id` | `str` | Required |
| `user_id` | `str` | Required |
| `user_role` | `str` | Default: `'member'` |
| `trace_id` | `str` | Default: `None` |

**Returns:** `List[SearchCandidate]`

[Source: src/retrieval/acl_filter.py#L34](file:///D:/Projects/prod-ready-ai/src/retrieval/acl_filter.py#L34)

---

## `src/retrieval/contextual.py`
<a id='srcretrievalcontextualpy'></a>

*Topic 11: Contextual Retrieval (Anthropic Contextual Retrieval Pattern).

JS/TS Analogy:
    Prepending contextual metadata to chunks is like string template tagging and enrichment:
    ```typescript
    const contextualChunk = `[Document: ${docTitle} | Section: ${sectionName} | Context: ${situationSummary}]
${rawChunk}`;
    ```*

**Total Definitions:** 9

### `ContextualRetrievalProcessor.generate_situation_header`

```python
def generate_situation_header(doc_title: str, doc_summary: str, section_name: str = 'General', raw_chunk: Optional[str] = None, use_llm: bool = False) -> str
```

**Description:**  
Creates a concise ~50 token header embedding the document's broader narrative.

Executes Anthropic Contextual Retrieval pattern via LLM when requested or available,
with deterministic template fallback.

Args:
    doc_title (str): Parameter for doc title.
    doc_summary (str): Parameter for doc summary.
    section_name (str): Parameter for section name. (default: 'General')
    raw_chunk (Optional[str]): Parameter for raw chunk. (default: None)
    use_llm (bool): Parameter for use llm. (default: False)

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `doc_title` | `str` | Required |
| `doc_summary` | `str` | Required |
| `section_name` | `str` | Default: `'General'` |
| `raw_chunk` | `Optional[str]` | Default: `None` |
| `use_llm` | `bool` | Default: `False` |

**Returns:** `str`

[Source: src/retrieval/contextual.py#L40](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L40)

---

### `ContextualRetrievalProcessor.enrich_chunk`

```python
def enrich_chunk(cls, chunk_id: str, doc_id: str, tenant_id: str, chunk_index: int, raw_text: str, doc_title: str, doc_summary: str, section_name: str = 'General', metadata: Dict[str, Any] = None, use_llm: bool = False) -> ContextualChunk
```

**Description:**  
Enriches raw text with situational context before vector and sparse tokenization.

Args:
    chunk_id (str): Unique identifier for the document or chunk entity.
    doc_id (str): Unique identifier for the document or chunk entity.
    tenant_id (str): Unique multi-tenant isolation identifier.
    chunk_index (int): Parameter for chunk index.
    raw_text (str): Parameter for raw text.
    doc_title (str): Parameter for doc title.
    doc_summary (str): Parameter for doc summary.
    section_name (str): Parameter for section name. (default: 'General')
    metadata (Dict[str, Any]): Arbitrary metadata dictionary associated with the payload or document. (default: None)
    use_llm (bool): Parameter for use llm. (default: False)

Returns:
    ContextualChunk: Instance of `ContextualChunk`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `chunk_id` | `str` | Required |
| `doc_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `chunk_index` | `int` | Required |
| `raw_text` | `str` | Required |
| `doc_title` | `str` | Required |
| `doc_summary` | `str` | Required |
| `section_name` | `str` | Default: `'General'` |
| `metadata` | `Dict[str, Any]` | Default: `None` |
| `use_llm` | `bool` | Default: `False` |

**Returns:** `ContextualChunk`

[Source: src/retrieval/contextual.py#L82](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L82)

---

### `DocumentTypeClassifier.classify`

```python
def classify(cls, text: str = '', filename: Optional[str] = None, explicit_type: Optional[str] = None) -> str
```

**Description:**  
Multi-tier classifier:

1. Explicit user metadata (if specified and != 'general' or 'auto')
2. Filename & extension signatures
3. Lexical regex patterns on first 3,000 characters
4. Default to 'general' (processed by Semantic Chunking)

Args:
    text (str): Raw textual content to process, parse, or evaluate. (default: '')
    filename (Optional[str]): Parameter for filename. (default: None)
    explicit_type (Optional[str]): Parameter for explicit type. (default: None)

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Default: `''` |
| `filename` | `Optional[str]` | Default: `None` |
| `explicit_type` | `Optional[str]` | Default: `None` |

**Returns:** `str`

[Source: src/retrieval/contextual.py#L196](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L196)

---

### `MultiStrategyChunkingEngine._split_sentences`

```python
def _split_sentences(text: str) -> List[str]
```

**Description:**  
Splits document text into clean sentences.

Args:
    text (str): Raw textual content to process, parse, or evaluate.

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |

**Returns:** `List[str]`

[Source: src/retrieval/contextual.py#L264](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L264)

---

### `MultiStrategyChunkingEngine.semantic_chunking`

```python
def semantic_chunking(cls, text: str, doc_id: str, tenant_id: str, distance_threshold: float = 0.35) -> List[Dict[str, Any]]
```

**Description:**  
1. Semantic Chunking:

Computes cosine distance between consecutive sentences. When distance exceeds
threshold, creates a chunk boundary, preserving thematic coherence.

Args:
    text (str): Raw textual content to process, parse, or evaluate.
    doc_id (str): Unique identifier for the document or chunk entity.
    tenant_id (str): Unique multi-tenant isolation identifier.
    distance_threshold (float): Parameter for distance threshold. (default: 0.35)

Returns:
    List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |
| `doc_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `distance_threshold` | `float` | Default: `0.35` |

**Returns:** `List[Dict[str, Any]]`

[Source: src/retrieval/contextual.py#L279](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L279)

---

### `MultiStrategyChunkingEngine.parent_child_chunking`

```python
def parent_child_chunking(cls, text: str, doc_id: str, tenant_id: str, parent_size_tokens: int = 512, leaf_size_tokens: int = 128) -> List[ParentChildChunk]
```

**Description:**  
2. Parent-Child / Hierarchical Chunking:

Generates 128-token leaf vectors mapped to 512-token parent context blocks.
The search targets the leaf vector; generation receives the parent block.

Args:
    text (str): Raw textual content to process, parse, or evaluate.
    doc_id (str): Unique identifier for the document or chunk entity.
    tenant_id (str): Unique multi-tenant isolation identifier.
    parent_size_tokens (int): Parameter for parent size tokens. (default: 512)
    leaf_size_tokens (int): Parameter for leaf size tokens. (default: 128)

Returns:
    List[ParentChildChunk]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |
| `doc_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `parent_size_tokens` | `int` | Default: `512` |
| `leaf_size_tokens` | `int` | Default: `128` |

**Returns:** `List[ParentChildChunk]`

[Source: src/retrieval/contextual.py#L346](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L346)

---

### `MultiStrategyChunkingEngine.sentence_window_chunking`

```python
def sentence_window_chunking(cls, text: str, doc_id: str, tenant_id: str, k: int = 2) -> List[SentenceWindowChunk]
```

**Description:**  
3. Sentence-Window Retrieval:

Single-sentence vectors with sliding positional window +/- k surrounding sentences.
Retrieval searches the center sentence; prompt injection receives the surrounding context.

Args:
    text (str): Raw textual content to process, parse, or evaluate.
    doc_id (str): Unique identifier for the document or chunk entity.
    tenant_id (str): Unique multi-tenant isolation identifier.
    k (int): Maximum number of candidate records or items to retrieve. (default: 2)

Returns:
    List[SentenceWindowChunk]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |
| `doc_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `k` | `int` | Default: `2` |

**Returns:** `List[SentenceWindowChunk]`

[Source: src/retrieval/contextual.py#L399](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L399)

---

### `MultiStrategyChunkingEngine.select_strategy`

```python
def select_strategy(cls, doc_type: str = 'general', text: str = '', filename: Optional[str] = None) -> str
```

**Description:**  
Decision Gate: Automatically determines whether to use Parent-Child,

Sentence-Window, or Semantic Chunking based on document structure & genre:
1. PARENT_CHILD: Structured technical specs, legal contracts, API docs, regulatory compliance, RFCs.
2. SENTENCE_WINDOW: FAQ knowledge bases, tabular definitions, glossaries, troubleshooting checklists.
3. SEMANTIC: Narrative articles, blogs, transcripts, post-mortems, general documentation.

Args:
    doc_type (str): Parameter for doc type. (default: 'general')
    text (str): Raw textual content to process, parse, or evaluate. (default: '')
    filename (Optional[str]): Parameter for filename. (default: None)

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `doc_type` | `str` | Default: `'general'` |
| `text` | `str` | Default: `''` |
| `filename` | `Optional[str]` | Default: `None` |

**Returns:** `str`

[Source: src/retrieval/contextual.py#L441](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L441)

---

### `MultiStrategyChunkingEngine.chunk_document`

```python
def chunk_document(cls, text: str, doc_id: str, tenant_id: str, doc_type: str = 'general', strategy: Optional[str] = None) -> List[Dict[str, Any]]
```

**Description:**  
Unified dispatch: routes the document through the designated or automatically selected chunking strategy.

Args:
    text (str): Raw textual content to process, parse, or evaluate.
    doc_id (str): Unique identifier for the document or chunk entity.
    tenant_id (str): Unique multi-tenant isolation identifier.
    doc_type (str): Parameter for doc type. (default: 'general')
    strategy (Optional[str]): Parameter for strategy. (default: None)

Returns:
    List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |
| `doc_id` | `str` | Required |
| `tenant_id` | `str` | Required |
| `doc_type` | `str` | Default: `'general'` |
| `strategy` | `Optional[str]` | Default: `None` |

**Returns:** `List[Dict[str, Any]]`

[Source: src/retrieval/contextual.py#L475](file:///D:/Projects/prod-ready-ai/src/retrieval/contextual.py#L475)

---

## `src/retrieval/graph_rag.py`
<a id='srcretrievalgraph_ragpy'></a>

*Topic 10: GraphRAG (Knowledge Graph Extraction, Community Detection & Dual-Mode Search).

JS/TS Analogy:
    Using `networkx` for graph manipulation in Python is equivalent to graph libraries like `graphology`
    or `cytoscape.js` in JavaScript/TypeScript:
    ```typescript
    const graph = new DirectedGraph();
    graph.addNode("FastAPI", { type: "Framework" });
    graph.addEdge("FastAPI", "Redis", { relationship: "CACHES_STATE" });
    const neighbors = graph.neighbors("FastAPI"); // Blast radius
    ```*

**Total Definitions:** 6

### `GraphRAGEngine.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes an empty directed NetworkX graph and community summary store.

**Returns:** `None / Inferred`

[Source: src/retrieval/graph_rag.py#L46](file:///D:/Projects/prod-ready-ai/src/retrieval/graph_rag.py#L46)

---

### `GraphRAGEngine.add_entity`

```python
def add_entity(self, entity: GraphEntity)
```

**Description:**  
Adds a concept node with typed attributes and description to the knowledge graph.

Args:
    entity (GraphEntity): Parameter for entity.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `entity` | `GraphEntity` | Required |

**Returns:** `None / Inferred`

[Source: src/retrieval/graph_rag.py#L54](file:///D:/Projects/prod-ready-ai/src/retrieval/graph_rag.py#L54)

---

### `GraphRAGEngine.add_relation`

```python
def add_relation(self, rel: GraphRelationship)
```

**Description:**  
Creates a directed edge between entities representing a semantic dependency or relation.

Args:
    rel (GraphRelationship): Parameter for rel.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `rel` | `GraphRelationship` | Required |

**Returns:** `None / Inferred`

[Source: src/retrieval/graph_rag.py#L67](file:///D:/Projects/prod-ready-ai/src/retrieval/graph_rag.py#L67)

---

### `GraphRAGEngine.detect_communities_and_summarize`

```python
def detect_communities_and_summarize(self)
```

**Description:**  
Partitions the graph into modular communities using greedy modularity / connected components

and generates high-level summaries for Global Search.

**Returns:** `None / Inferred`

[Source: src/retrieval/graph_rag.py#L82](file:///D:/Projects/prod-ready-ai/src/retrieval/graph_rag.py#L82)

---

### `GraphRAGEngine.local_search`

```python
def local_search(self, seed_entities: List[str], max_hops: int = 2) -> List[str]
```

**Description:**  
Local Search: Explores the k-hop ego blast-radius around target entities.

Captures direct dependencies, shared attributes, and immediate subgraphs.

Args:
    seed_entities (List[str]): Parameter for seed entities.
    max_hops (int): Parameter for max hops. (default: 2)

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `seed_entities` | `List[str]` | Required |
| `max_hops` | `int` | Default: `2` |

**Returns:** `List[str]`

[Source: src/retrieval/graph_rag.py#L103](file:///D:/Projects/prod-ready-ai/src/retrieval/graph_rag.py#L103)

---

### `GraphRAGEngine.global_search`

```python
def global_search(self, query: str) -> List[str]
```

**Description:**  
Global Search: Scans macro community summaries to answer thematic/corpus-wide questions.

Args:
    query (str): The natural language query or instruction string.

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `List[str]`

[Source: src/retrieval/graph_rag.py#L132](file:///D:/Projects/prod-ready-ai/src/retrieval/graph_rag.py#L132)

---

## `src/retrieval/hybrid_search.py`
<a id='srcretrievalhybrid_searchpy'></a>

*Module 4: Hybrid Search with Reciprocal Rank Fusion (RRF, k=60).

JS/TS Analogy:
    Parallel execution and Rank Fusion:
    ```typescript
    const [denseHits, sparseHits] = await Promise.all([
        runDenseSearch(queryVector),
        runBM25Search(queryTokens)
    ]);
    const fused = rrfMerge(denseHits, sparseHits, 60);
    ```*

**Total Definitions:** 8

### `BM25SparseEngine.__init__`

```python
def __init__(self, k1: float = 1.5, b: float = 0.75, storage_path: str = './data/bm25_index.json')
```

**Description:**  
Initializes the in-memory BM25 index with Okapi parameters (k1=1.5, b=0.75) and storage path.

Args:
    k1 (float): Parameter for k1. (default: 1.5)
    b (float): Parameter for b. (default: 0.75)
    storage_path (str): Filesystem path for persistence or serialization. (default: './data/bm25_index.json')

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `k1` | `float` | Default: `1.5` |
| `b` | `float` | Default: `0.75` |
| `storage_path` | `str` | Default: `'./data/bm25_index.json'` |

**Returns:** `None / Inferred`

[Source: src/retrieval/hybrid_search.py#L64](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L64)

---

### `BM25SparseEngine._tokenize`

```python
def _tokenize(self, text: str, filter_stopwords: bool = False) -> List[str]
```

**Description:**  
Tokenizes text into lowercase alphanumeric words with optional English stopword filtering.

Args:
    text (str): Raw textual content to process, parse, or evaluate.
    filter_stopwords (bool): Whether to strip common English stopwords during tokenization. (default: False)

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |
| `filter_stopwords` | `bool` | Default: `False` |

**Returns:** `List[str]`

[Source: src/retrieval/hybrid_search.py#L83](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L83)

---

### `BM25SparseEngine.index_document`

```python
def index_document(self, chunk_id: str, text: str, payload: Dict[str, Any])
```

**Description:**  
Indexes a document chunk into the inverted postings list.

Updates term frequencies, document frequencies, and rolling average document length.

Args:
    chunk_id (str): Unique identifier for the document or chunk entity.
    text (str): Raw textual content to process, parse, or evaluate.
    payload (Dict[str, Any]): Arbitrary metadata dictionary associated with the payload or document.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `chunk_id` | `str` | Required |
| `text` | `str` | Required |
| `payload` | `Dict[str, Any]` | Required |

**Returns:** `None / Inferred`

[Source: src/retrieval/hybrid_search.py#L99](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L99)

---

### `BM25SparseEngine.search`

```python
def search(self, query: str, tenant_id: str, limit: int = 20) -> List[Dict[str, Any]]
```

**Description:**  
Performs Okapi BM25 scoring across inverted index candidate postings for the given tenant.

Returns top scored chunks with term frequencies and length normalization applied.

Args:
    query (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.
    limit (int): Maximum number of candidate records or items to retrieve. (default: 20)

Returns:
    List[Dict[str, Any]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `tenant_id` | `str` | Required |
| `limit` | `int` | Default: `20` |

**Returns:** `List[Dict[str, Any]]`

[Source: src/retrieval/hybrid_search.py#L127](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L127)

---

### `BM25SparseEngine.save_index`

```python
def save_index(self, path: Optional[str] = None)
```

**Description:**  
Serializes inverted index postings, vocabulary maps, and document lengths to JSON disk storage.

Args:
    path (Optional[str]): Filesystem path for persistence or serialization. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `path` | `Optional[str]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/retrieval/hybrid_search.py#L177](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L177)

---

### `BM25SparseEngine.load_index`

```python
def load_index(self, path: Optional[str] = None) -> bool
```

**Description:**  
Loads and deserializes inverted index postings from JSON disk storage into memory.

Args:
    path (Optional[str]): Filesystem path for persistence or serialization. (default: None)

Returns:
    bool: True if the load index operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `path` | `Optional[str]` | Default: `None` |

**Returns:** `bool`

[Source: src/retrieval/hybrid_search.py#L197](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L197)

---

### `HybridSearchOrchestrator.compute_rrf_score`

```python
def compute_rrf_score(ranks: List[int], k: int = 60) -> float
```

**Description:**  
RRF Equation: Score(d) = sum(1 / (k + rank_i))

Args:
    ranks (List[int]): Parameter for ranks.
    k (int): Maximum number of candidate records or items to retrieve. (default: 60)

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `ranks` | `List[int]` | Required |
| `k` | `int` | Default: `60` |

**Returns:** `float`

[Source: src/retrieval/hybrid_search.py#L231](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L231)

---

### `HybridSearchOrchestrator.search`

```python
async def search(cls, query: str, tenant_id: str, top_k: int = 10, k_constant: int = settings.RRF_K) -> List[SearchCandidate]
```

**Description:**  
Executes parallel searches and merges via Reciprocal Rank Fusion.

Args:
    query (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.
    top_k (int): Maximum number of candidate records or items to retrieve. (default: 10)
    k_constant (int): Parameter for k constant. (default: settings.RRF_K)

Returns:
    List[SearchCandidate]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `tenant_id` | `str` | Required |
| `top_k` | `int` | Default: `10` |
| `k_constant` | `int` | Default: `settings.RRF_K` |

**Returns:** `List[SearchCandidate]`

[Source: src/retrieval/hybrid_search.py#L245](file:///D:/Projects/prod-ready-ai/src/retrieval/hybrid_search.py#L245)

---

## `src/retrieval/hyde_raptor.py`
<a id='srcretrievalhyde_raptorpy'></a>

*Topic 12: HyDE (Hypothetical Document Embeddings) & RAPTOR Hierarchical Retrieval.

JS/TS Analogy:
    - HyDE: Transforming a question into a plausible synthetic answer before querying:
      `const hypoDoc = await generateHypotheticalAnswer(query); const results = await search(embed(hypoDoc));`
    - RAPTOR: Hierarchical tree clustering:
      `const tree = { level0: chunks, level1: clusterAndSummarize(level0), level2: clusterAndSummarize(level1) };`*

**Total Definitions:** 3

### `HyDEAndRaptorEngine.expand_acronyms`

```python
def expand_acronyms(cls, query: str) -> str
```

**Description:**  
Expands ambiguous enterprise acronyms to prevent semantic vocabulary drift.

Args:
    query (str): The natural language query or instruction string.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `str`

[Source: src/retrieval/hyde_raptor.py#L54](file:///D:/Projects/prod-ready-ai/src/retrieval/hyde_raptor.py#L54)

---

### `HyDEAndRaptorEngine.generate_hypothetical_document`

```python
def generate_hypothetical_document(cls, query: str) -> str
```

**Description:**  
Generates a synthetic hypothetical response passage to optimize dense vector retrieval.

Invokes real LLM inference with automated semantic fallback.

Args:
    query (str): The natural language query or instruction string.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `str`

[Source: src/retrieval/hyde_raptor.py#L76](file:///D:/Projects/prod-ready-ai/src/retrieval/hyde_raptor.py#L76)

---

### `HyDEAndRaptorEngine.build_raptor_tree`

```python
def build_raptor_tree(cls, leaf_chunks: List[Dict[str, Any]], cluster_size: int = 3) -> Dict[int, List[RaptorNode]]
```

**Description:**  
Recursively clusters chunks using real semantic vector embeddings and generates

hierarchical summary nodes across multiple hierarchy levels (ICLR 2024 RAPTOR specification).
Level 0: Raw Leaf Chunks
Level 1: Semantic Cluster Summaries (Agglomerative / KMeans clustering)
Level 2: Global Root Corpus Overview

Args:
    leaf_chunks (List[Dict[str, Any]]): Parameter for leaf chunks.
    cluster_size (int): Parameter for cluster size. (default: 3)

Returns:
    Dict[int, List[RaptorNode]]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `leaf_chunks` | `List[Dict[str, Any]]` | Required |
| `cluster_size` | `int` | Default: `3` |

**Returns:** `Dict[int, List[RaptorNode]]`

[Source: src/retrieval/hyde_raptor.py#L119](file:///D:/Projects/prod-ready-ai/src/retrieval/hyde_raptor.py#L119)

---

## `src/retrieval/long_context.py`
<a id='srcretrievallong_contextpy'></a>

*Long-Context Evaluator: Logic Gate for RAG vs. Full-Context Stuffing.

JS/TS Analogy:
    The Long-Context Evaluator functions like a conditional cost/latency router:
    ```typescript
    export function shouldBypassRAG(docTokenCount: number, isMultiDocCorpus: boolean): LongContextDecision {
        if (!isMultiDocCorpus && docTokenCount <= 30000) {
            return { bypassRAG: true, strategy: 'FULL_CONTEXT_STUFFING', reason: 'Single bounded document < 30k tokens' };
        }
        return { bypassRAG: false, strategy: 'HYBRID_RAG_PIPELINE', reason: 'Unbounded multi-doc corpus or > 30k tokens' };
    }
    ```*

**Total Definitions:** 2

### `LongContextEvaluator.estimate_token_count`

```python
def estimate_token_count(text: str) -> int
```

**Description:**  
Heuristic token estimator (avg ~4 characters per token in English).

Args:
    text (str): Raw textual content to process, parse, or evaluate.

Returns:
    int: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |

**Returns:** `int`

[Source: src/retrieval/long_context.py#L48](file:///D:/Projects/prod-ready-ai/src/retrieval/long_context.py#L48)

---

### `LongContextEvaluator.evaluate`

```python
def evaluate(cls, document_text: Optional[str] = None, is_multi_doc_corpus: bool = True, explicit_token_count: Optional[int] = None) -> LongContextDecision
```

**Description:**  
Determines whether RAG should be bypassed.

Bypass RAG = True ONLY if:
1. Query targets a single standalone document (is_multi_doc_corpus = False)
2. Document size is strictly <= 30k tokens

Args:
    document_text (Optional[str]): Parameter for document text. (default: None)
    is_multi_doc_corpus (bool): Parameter for is multi doc corpus. (default: True)
    explicit_token_count (Optional[int]): Parameter for explicit token count. (default: None)

Returns:
    LongContextDecision: Instance of `LongContextDecision`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `document_text` | `Optional[str]` | Default: `None` |
| `is_multi_doc_corpus` | `bool` | Default: `True` |
| `explicit_token_count` | `Optional[int]` | Default: `None` |

**Returns:** `LongContextDecision`

[Source: src/retrieval/long_context.py#L61](file:///D:/Projects/prod-ready-ai/src/retrieval/long_context.py#L61)

---

## `src/retrieval/neo4j_graphrag.py`
<a id='srcretrievalneo4j_graphragpy'></a>

*Enterprise Neo4j GraphRAG Subsystem with Cypher AST Guardrails & Schema Introspection.
Enables agents to perform multi-hop knowledge graph reasoning, schema-constrained queries,
and entity subgraph traversals conforming to 2026 Production Standards.*

**Total Definitions:** 8

### `Neo4jGraphRAG.__init__`

```python
def __init__(self, uri: Optional[str] = None, username: Optional[str] = None, password: Optional[str] = None, database: str = 'neo4j')
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `uri` | `Optional[str]` | Default: `None` |
| `username` | `Optional[str]` | Default: `None` |
| `password` | `Optional[str]` | Default: `None` |
| `database` | `str` | Default: `'neo4j'` |

**Returns:** `None / Inferred`

[Source: src/retrieval/neo4j_graphrag.py#L52](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L52)

---

### `Neo4jGraphRAG._init_default_enterprise_graph`

```python
def _init_default_enterprise_graph(self) -> None
```

**Description:**  
Initializes default enterprise knowledge graph nodes for testing.

**Returns:** `None`

[Source: src/retrieval/neo4j_graphrag.py#L70](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L70)

---

### `Neo4jGraphRAG.add_node`

```python
def add_node(self, node_id: str, labels: List[str], properties: Optional[Dict[str, Any]] = None) -> None
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `node_id` | `str` | Required |
| `labels` | `List[str]` | Required |
| `properties` | `Optional[Dict[str, Any]]` | Default: `None` |

**Returns:** `None`

[Source: src/retrieval/neo4j_graphrag.py#L81](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L81)

---

### `Neo4jGraphRAG.add_relationship`

```python
def add_relationship(self, source_id: str, target_id: str, rel_type: str, properties: Optional[Dict[str, Any]] = None) -> None
```

**Description:**  
No docstring provided.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `source_id` | `str` | Required |
| `target_id` | `str` | Required |
| `rel_type` | `str` | Required |
| `properties` | `Optional[Dict[str, Any]]` | Default: `None` |

**Returns:** `None`

[Source: src/retrieval/neo4j_graphrag.py#L84](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L84)

---

### `Neo4jGraphRAG.validate_read_only_cypher`

```python
def validate_read_only_cypher(self, query: str) -> None
```

**Description:**  
Enforces read-only Cypher semantics. Blocks mutating operations and APOC file egress.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `None`

[Source: src/retrieval/neo4j_graphrag.py#L89](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L89)

---

### `Neo4jGraphRAG.execute_cypher`

```python
async def execute_cypher(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]
```

**Description:**  
Executes a validated read-only Cypher query against Neo4j with parameter binding.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `parameters` | `Optional[Dict[str, Any]]` | Default: `None` |

**Returns:** `Dict[str, Any]`

[Source: src/retrieval/neo4j_graphrag.py#L108](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L108)

---

### `Neo4jGraphRAG.get_graph_schema`

```python
async def get_graph_schema(self) -> Dict[str, Any]
```

**Description:**  
Returns graph ontology schema (labels, relationship types, and indexed keys).

**Returns:** `Dict[str, Any]`

[Source: src/retrieval/neo4j_graphrag.py#L151](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L151)

---

### `Neo4jGraphRAG.traverse_subgraph`

```python
async def traverse_subgraph(self, seed_entity: str, max_depth: int = 2) -> Dict[str, Any]
```

**Description:**  
Traverses multi-hop subgraph around seed entity up to max_depth.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `seed_entity` | `str` | Required |
| `max_depth` | `int` | Default: `2` |

**Returns:** `Dict[str, Any]`

[Source: src/retrieval/neo4j_graphrag.py#L168](file:///D:/Projects/prod-ready-ai/src/retrieval/neo4j_graphrag.py#L168)

---

## `src/retrieval/pipeline.py`
<a id='srcretrievalpipelinepy'></a>

*Advanced Retrieval Topology Pipeline Orchestrator.

JS/TS Analogy:
    The pipeline is a functional composable asynchronous workflow:
    ```typescript
    const hydeDoc = hydeEngine.generate(query);
    const rawCandidates = await hybridSearch.execute(hydeDoc, tenantId);
    const graphFacts = await graphRag.localSearch(extractedEntities);
    const authorized = await aclGate.filter(rawCandidates, tenantId, userId);
    const ranked = crossEncoder.rerank(query, authorized);
    ```*

**Total Definitions:** 1

### `AdvancedRetrievalPipeline.retrieve`

```python
async def retrieve(cls, query: str, tenant_id: str, user_id: str, user_role: str = 'member', use_hyde: bool = True, entities: Optional[List[str]] = None, trace_id: Optional[str] = None) -> RetrievalResult
```

**Description:**  
Executes end-to-end multi-stage information retrieval:

1. HyDE hypothetical document generation for query formulation.
2. Reciprocal Rank Fusion (RRF) over dense vector + BM25 sparse search.
3. Dual-stage Access Control List (ACL) permission security filtering.
4. Cross-Encoder neural reranking with score normalization.
5. GraphRAG blast-radius entity exploration and factual extraction.

Args:
    query (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.
    user_id (str): Unique identifier of the executing user/principal.
    user_role (str): Parameter for user role. (default: 'member')
    use_hyde (bool): Parameter for use hyde. (default: True)
    entities (Optional[List[str]]): Parameter for entities. (default: None)
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    RetrievalResult: Instance of `RetrievalResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `tenant_id` | `str` | Required |
| `user_id` | `str` | Required |
| `user_role` | `str` | Default: `'member'` |
| `use_hyde` | `bool` | Default: `True` |
| `entities` | `Optional[List[str]]` | Default: `None` |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `RetrievalResult`

[Source: src/retrieval/pipeline.py#L40](file:///D:/Projects/prod-ready-ai/src/retrieval/pipeline.py#L40)

---

## `src/retrieval/reranker.py`
<a id='srcretrievalrerankerpy'></a>

*Step 6: Cross-Encoder Reranking & ColBERT Late-Interaction (MaxSim Operator).

MATHEMATICAL FOUNDATION:
1. Cross-Encoder (Heavy All-to-All Cross-Attention):
   - Computes: Softmax(W * Transformer([CLS] Query [SEP] Passage [SEP]))
   - Cost: O((|Q| + |D|)^2) quadratic complexity. High accuracy, slow for large candidate sets.
   - Production deployment: Filter candidate pool from Top-K=50 down to Top-N=5.

2. ColBERT Late-Interaction (MaxSim Operator):
   - Generates independent token embedding matrices:
     E_q in R^(|Q| x d),  E_d in R^(|D| x d)
   - MaxSim Scoring Formula:
     S(Q, D) = sum_{i in Q} max_{j in D} ( E_{q, i} . E_{d, j}^T )
   - Complexity: Decoupled matrix dot product O(|Q| * |D| * d).
   - Advantage: 100x faster than Cross-Encoder while preserving fine-grained token-level alignments.

JS/TS Analogy:
    ColBERT MaxSim is equivalent to computing token-wise similarity matrices and reducing via row-max and sum:
    ```typescript
    function colbertMaxSim(queryEmbeddings: number[][], docEmbeddings: number[][]): number {
        return queryEmbeddings.reduce((totalScore, qTokenVec) => {
            const maxSimilarity = Math.max(...docEmbeddings.map(dTokenVec => dotProduct(qTokenVec, dTokenVec)));
            return totalScore + maxSimilarity;
        }, 0);
    }
    ```*

**Total Definitions:** 5

### `ColBERTMaxSimEngine._compute_token_embeddings`

```python
def _compute_token_embeddings(tokens: List[str], dim: int = 128) -> np.ndarray
```

**Description:**  
Generates per-token unit-normalized embedding matrix (|tokens| x dim) using EmbeddingService.

Args:
    tokens (List[str]): Parameter for tokens.
    dim (int): Parameter for dim. (default: 128)

Returns:
    np.ndarray: Instance of `np.ndarray`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tokens` | `List[str]` | Required |
| `dim` | `int` | Default: `128` |

**Returns:** `np.ndarray`

[Source: src/retrieval/reranker.py#L64](file:///D:/Projects/prod-ready-ai/src/retrieval/reranker.py#L64)

---

### `ColBERTMaxSimEngine.compute_maxsim_score`

```python
def compute_maxsim_score(cls, query_text: str, document_text: str) -> float
```

**Description:**  
Calculates ColBERT Late-Interaction MaxSim Score:

S(Q, D) = sum_{i in Q} max_{j in D} ( E_{q, i} . E_{d, j}^T )

Args:
    query_text (str): The natural language query or instruction string.
    document_text (str): Parameter for document text.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query_text` | `str` | Required |
| `document_text` | `str` | Required |

**Returns:** `float`

[Source: src/retrieval/reranker.py#L81](file:///D:/Projects/prod-ready-ai/src/retrieval/reranker.py#L81)

---

### `CrossEncoderReranker._get_model`

```python
def _get_model(cls)
```

**Description:**  
Lazily loads and caches the SentenceTransformer CrossEncoder neural model into memory.

Returns None gracefully if model cannot be downloaded or initialized offline.

**Returns:** `None / Inferred`

[Source: src/retrieval/reranker.py#L121](file:///D:/Projects/prod-ready-ai/src/retrieval/reranker.py#L121)

---

### `CrossEncoderReranker._compute_cross_attention_score`

```python
def _compute_cross_attention_score(cls, query: str, text: str) -> float
```

**Description:**  
Computes joint attention score using real CrossEncoder model (e.g. ms-marco-MiniLM-L-6-v2).

Args:
    query (str): The natural language query or instruction string.
    text (str): Raw textual content to process, parse, or evaluate.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `text` | `str` | Required |

**Returns:** `float`

[Source: src/retrieval/reranker.py#L136](file:///D:/Projects/prod-ready-ai/src/retrieval/reranker.py#L136)

---

### `CrossEncoderReranker.rerank`

```python
def rerank(cls, query: str, candidates: List[SearchCandidate], top_k: Optional[int] = None, top_k_input: int = 50, top_n_output: Optional[int] = None) -> List[RerankedChunk]
```

**Description:**  
Two-Stage Reranking Funnel:

1. Evaluates ColBERT MaxSim scores on candidate pool (up to top_k_input=50).
2. Applies Deep Cross-Attention scoring to select Top-N (default=5).

Args:
    query (str): The natural language query or instruction string.
    candidates (List[SearchCandidate]): Parameter for candidates.
    top_k (Optional[int]): Maximum number of candidate records or items to retrieve. (default: None)
    top_k_input (int): Parameter for top k input. (default: 50)
    top_n_output (Optional[int]): Parameter for top n output. (default: None)

Returns:
    List[RerankedChunk]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `candidates` | `List[SearchCandidate]` | Required |
| `top_k` | `Optional[int]` | Default: `None` |
| `top_k_input` | `int` | Default: `50` |
| `top_n_output` | `Optional[int]` | Default: `None` |

**Returns:** `List[RerankedChunk]`

[Source: src/retrieval/reranker.py#L171](file:///D:/Projects/prod-ready-ai/src/retrieval/reranker.py#L171)

---

## `src/retrieval/router.py`
<a id='srcretrievalrouterpy'></a>

*Step 4: Intent Classification & Dynamic Query Routing Engine.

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
    ```*

**Total Definitions:** 2

### `DynamicQueryRouter.classify_intent`

```python
def classify_intent(cls, query: str) -> IntentClassificationResult
```

**Description:**  
Classifies incoming query intent using deterministic pattern recognizers and semantic heuristics.

Args:
    query (str): The natural language query or instruction string.

Returns:
    IntentClassificationResult: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `IntentClassificationResult`

[Source: src/retrieval/router.py#L82](file:///D:/Projects/prod-ready-ai/src/retrieval/router.py#L82)

---

### `DynamicQueryRouter.route_and_execute`

```python
async def route_and_execute(cls, query: str, tenant_id: str, user_id: str, user_role: str = 'member', trace_id: Optional[str] = None) -> Dict[str, Any]
```

**Description:**  
Executes the routed query against the designated backend and normalizes response payload.

Args:
    query (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.
    user_id (str): Unique identifier of the executing user/principal.
    user_role (str): Parameter for user role. (default: 'member')
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    Dict[str, Any]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `tenant_id` | `str` | Required |
| `user_id` | `str` | Required |
| `user_role` | `str` | Default: `'member'` |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `Dict[str, Any]`

[Source: src/retrieval/router.py#L140](file:///D:/Projects/prod-ready-ai/src/retrieval/router.py#L140)

---

# CRAG (Corrective RAG) & Recovery

## `src/crag/grader.py`
<a id='srccraggraderpy'></a>

*Topic 9: Corrective RAG (CRAG) - Document Relevance Grader.

JS/TS Analogy:
    Document grading functions like a predicate validator or filter-map pass with structured schema output:
    ```typescript
    interface GradeOutput {
        isRelevant: boolean;
        confidenceScore: number;
        reasoning: string;
    }
    const grade = await llm.structuredOutput<GradeOutput>(gradeSchema, { query, document });
    ```*

**Total Definitions:** 1

### `DocumentRelevanceGrader.grade_chunk`

```python
def grade_chunk(cls, query: str, chunk_id: str, text: str) -> ChunkRelevanceGrade
```

**Description:**  
Grades a single chunk for relevance against the user's intent.

In production, executes a fast structured-output model (e.g. GPT-4o-mini or Gemini 1.5 Flash).

Args:
    query (str): The natural language query or instruction string.
    chunk_id (str): Unique identifier for the document or chunk entity.
    text (str): Raw textual content to process, parse, or evaluate.

Returns:
    ChunkRelevanceGrade: Instance of `ChunkRelevanceGrade`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `chunk_id` | `str` | Required |
| `text` | `str` | Required |

**Returns:** `ChunkRelevanceGrade`

[Source: src/crag/grader.py#L38](file:///D:/Projects/prod-ready-ai/src/crag/grader.py#L38)

---

## `src/crag/recovery.py`
<a id='srccragrecoverypy'></a>

*Topic 9: Corrective RAG (CRAG) - Active Recovery, Timeout Fallbacks & Conflict Resolution.

JS/TS Analogy:
    CRAG and Conflict Resolution behave like an active middleware error-handler and version reconciler:
    ```typescript
    // Resolving conflicting documents by recency timestamp:
    const resolvedChunks = resolveConflicts(chunks, (a, b) => b.updatedAt - a.updatedAt);
    ```*

**Total Definitions:** 4

### `CRAGRecoveryEngine.execute_web_search`

```python
def execute_web_search(query: str) -> List[str]
```

**Description:**  
Real external web fallback search for empty or low-scoring internal retrieval.

Args:
    query (str): The natural language query or instruction string.

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `List[str]`

[Source: src/crag/recovery.py#L49](file:///D:/Projects/prod-ready-ai/src/crag/recovery.py#L49)

---

### `CRAGRecoveryEngine._rewrite_query`

```python
def _rewrite_query(query: str) -> str
```

**Description:**  
Query rewriter for external search.

Args:
    query (str): The natural language query or instruction string.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |

**Returns:** `str`

[Source: src/crag/recovery.py#L83](file:///D:/Projects/prod-ready-ai/src/crag/recovery.py#L83)

---

### `CRAGRecoveryEngine.resolve_conflicting_documents`

```python
def resolve_conflicting_documents(cls, chunks: List[RerankedChunk]) -> Tuple[List[RerankedChunk], int]
```

**Description:**  
Detects duplicate or contradictory passages across document versions and resolves

in favor of the latest `updated_at` / `created_at` timestamp.

Args:
    chunks (List[RerankedChunk]): Parameter for chunks.

Returns:
    Tuple[List[RerankedChunk], int]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `chunks` | `List[RerankedChunk]` | Required |

**Returns:** `Tuple[List[RerankedChunk], int]`

[Source: src/crag/recovery.py#L96](file:///D:/Projects/prod-ready-ai/src/crag/recovery.py#L96)

---

### `CRAGRecoveryEngine.process_and_recover`

```python
async def process_and_recover(cls, query: str, chunks: List[RerankedChunk], trace_id: Optional[str] = None) -> CRAGResult
```

**Description:**  
Executes Corrective RAG (CRAG) decision evaluation:

1. Resolves conflicting documents using timestamp recency priority.
2. Evaluates relevance ratio of retrieved chunks against query.
3. Routes to CORRECT (use chunks), INCORRECT (trigger query rewrite + live web search fallback),
or AMBIGUOUS (combine top internal chunks with supplementary web context).

Args:
    query (str): The natural language query or instruction string.
    chunks (List[RerankedChunk]): Parameter for chunks.
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    CRAGResult: Instance of `CRAGResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `chunks` | `List[RerankedChunk]` | Required |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `CRAGResult`

[Source: src/crag/recovery.py#L132](file:///D:/Projects/prod-ready-ai/src/crag/recovery.py#L132)

---

# Autonomous Multi-Agent System

## `src/agents/optimizer.py`
<a id='srcagentsoptimizerpy'></a>

*Topics 17 & 18: Evaluator-Optimizer Feedback Loop & Information Sufficiency Gate.

JS/TS Analogy:
    Evaluator-Optimizer is like an automated test-retry loop:
    ```typescript
    let attempts = 0;
    while (attempts < MAX_RETRIES) {
        const generated = await generateCode(task);
        const { isValid, syntaxError } = testSyntax(generated);
        if (isValid) return generated;
        task.feedback = `Fix this syntax error: ${syntaxError}`;
        attempts++;
    }
    ```*

**Total Definitions:** 2

### `EvaluatorOptimizerEngine.evaluate_and_optimize_sql`

```python
def evaluate_and_optimize_sql(cls, sql_query: str, execution_error: Optional[str] = None) -> OptimizationResult
```

**Description:**  
Self-corrects SQL syntax errors by parsing feedback and reforming the query.

Args:
    sql_query (str): Parameter for sql query.
    execution_error (Optional[str]): Parameter for execution error. (default: None)

Returns:
    OptimizationResult: Instance of `OptimizationResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `sql_query` | `str` | Required |
| `execution_error` | `Optional[str]` | Default: `None` |

**Returns:** `OptimizationResult`

[Source: src/agents/optimizer.py#L42](file:///D:/Projects/prod-ready-ai/src/agents/optimizer.py#L42)

---

### `EvaluatorOptimizerEngine.check_information_sufficiency`

```python
def check_information_sufficiency(cls, state: AgentState) -> Tuple[bool, str]
```

**Description:**  
Information Sufficiency Gate & Multi-Hop Halting Criteria (Topic 18).

1. Hard circuit breaker: halts if current_step >= max_steps (default=5) to prevent token burn.
2. Cosine Delta Convergence Check: if consecutive step observations show delta similarity < 0.05,
information gain has plateaued.
3. Factual Sufficiency: checks if observations satisfy the required evidence threshold.

Args:
    state (AgentState): The state graph data model maintaining memory, steps, and history.

Returns:
    Tuple[bool, str]: True if the check information sufficiency operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `state` | `AgentState` | Required |

**Returns:** `Tuple[bool, str]`

[Source: src/agents/optimizer.py#L76](file:///D:/Projects/prod-ready-ai/src/agents/optimizer.py#L76)

---

## `src/agents/state_machine.py`
<a id='srcagentsstate_machinepy'></a>

*Module 6: Agent State Machine, Graph Transitions & Human-in-the-Loop (HITL) Checkpoints.

JS/TS Analogy:
    The State Machine operates like an XState or Redux state machine with async suspension:
    ```typescript
    if (tool.isDestructive) {
        await redis.set(`hitl:${taskId}`, JSON.stringify(state));
        return { status: 'PAUSED_WAITING_FOR_HUMAN', taskId };
    }
    ```*

**Total Definitions:** 4

### `AgentStateMachine.create_state`

```python
async def create_state(cls, task_id: Optional[str], tenant_id: str, user_id: str, original_prompt: str, plan: Optional[list] = None) -> AgentState
```

**Description:**  
Initializes an execution state envelope for a multi-agent workflow.

Sets step counters, security identifiers, and default planning stages for the agent loop.

Args:
    task_id (Optional[str]): Unique identifier for the long-running asynchronous agent workflow.
    tenant_id (str): Unique multi-tenant isolation identifier.
    user_id (str): Unique identifier of the executing user/principal.
    original_prompt (str): The natural language query or instruction string.
    plan (Optional[list]): Sequential list of high-level workflow steps to be executed. (default: None)

Returns:
    AgentState: Instance of `AgentState`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `task_id` | `Optional[str]` | Required |
| `tenant_id` | `str` | Required |
| `user_id` | `str` | Required |
| `original_prompt` | `str` | Required |
| `plan` | `Optional[list]` | Default: `None` |

**Returns:** `AgentState`

[Source: src/agents/state_machine.py#L41](file:///D:/Projects/prod-ready-ai/src/agents/state_machine.py#L41)

---

### `AgentStateMachine.execute_step_or_pause_hitl`

```python
async def execute_step_or_pause_hitl(cls, state: AgentState, worker_role: AgentRole, thought: str, tool_req: Optional[ToolExecutionRequest], trace_id: Optional[str] = None) -> StateMachineResult
```

**Description:**  
Executes a planned step or intercepts if the tool is destructive.

Args:
    state (AgentState): The state graph data model maintaining memory, steps, and history.
    worker_role (AgentRole): Target agent role designated to execute the action.
    thought (str): Internal reasoning / chain-of-thought rationale of the agent.
    tool_req (Optional[ToolExecutionRequest]): Encapsulated tool execution request with arguments and permissions.
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    StateMachineResult: Instance of `StateMachineResult`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `state` | `AgentState` | Required |
| `worker_role` | `AgentRole` | Required |
| `thought` | `str` | Required |
| `tool_req` | `Optional[ToolExecutionRequest]` | Required |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `StateMachineResult`

[Source: src/agents/state_machine.py#L76](file:///D:/Projects/prod-ready-ai/src/agents/state_machine.py#L76)

---

### `AgentStateMachine.resume_hitl`

```python
async def resume_hitl(cls, task_id: str, approved: bool, operator_notes: Optional[str] = None) -> AgentState
```

**Description:**  
Resumes execution from a saved checkpoint after human review.

Args:
    task_id (str): Unique identifier for the long-running asynchronous agent workflow.
    approved (bool): Boolean flag indicating whether human operator approved the pending action.
    operator_notes (Optional[str]): Optional human supervisor commentary or rejection rationale. (default: None)

Returns:
    AgentState: Instance of `AgentState`.

Raises:
    ValueError: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `task_id` | `str` | Required |
| `approved` | `bool` | Required |
| `operator_notes` | `Optional[str]` | Default: `None` |

**Returns:** `AgentState`

[Source: src/agents/state_machine.py#L151](file:///D:/Projects/prod-ready-ai/src/agents/state_machine.py#L151)

---

### `AgentStateMachine.check_long_horizon_handoff`

```python
async def check_long_horizon_handoff(cls, state: AgentState, elapsed_seconds: float, timeout_threshold: float = 15.0) -> Tuple[bool, Optional[str]]
```

**Description:**  
Step 9: Long-Horizon Async Hand-Off (Prevents 504 Gateway Timeouts).

If an agent workflow exceeds 15 seconds, serializes state to Redis/Postgres and
returns an HTTP 202 Accepted job_id descriptor for asynchronous polling.
JS/TS Analogy:
`if (Date.now() - startTime > 15000) return res.status(202).json({ jobId, status: 'QUEUED' })`

Args:
    state (AgentState): The state graph data model maintaining memory, steps, and history.
    elapsed_seconds (float): Time elapsed in seconds since the agent execution started.
    timeout_threshold (float): Maximum duration before asynchronous hand-off is triggered. (default: 15.0)

Returns:
    Tuple[bool, Optional[str]]: True if the check long horizon handoff operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `state` | `AgentState` | Required |
| `elapsed_seconds` | `float` | Required |
| `timeout_threshold` | `float` | Default: `15.0` |

**Returns:** `Tuple[bool, Optional[str]]`

[Source: src/agents/state_machine.py#L213](file:///D:/Projects/prod-ready-ai/src/agents/state_machine.py#L213)

---

## `src/agents/supervisor.py`
<a id='srcagentssupervisorpy'></a>

*Topic 16: Multi-Agent Supervisor Orchestrator.

JS/TS Analogy:
    The Supervisor acts as the master saga orchestrator or manager workflow:
    ```typescript
    class SupervisorAgent {
        async runSaga(prompt: string, context: RequestContext) {
            const state = await initStateMachine(prompt);
            while (!state.isCompleted) {
                const nextAction = await this.decideNextWorker(state);
                const result = await this.delegate(nextAction);
                if (result.isHitlPaused) return { status: 'PAUSED_HITL' };
                if (this.checkSufficiency(state)) break;
            }
            return this.synthesizeFinalAnswer(state);
        }
    }
    ```*

**Total Definitions:** 1

### `SupervisorOrchestrator.run`

```python
async def run(cls, prompt: str, tenant_id: str, user_id: str, task_id: Optional[str] = None, trace_id: Optional[str] = None) -> SupervisorExecutionResponse
```

**Description:**  
Executes a supervisor orchestration cycle across specialized agents (SQL, Retrieval, Mutation).

Enforces plan sufficiency gates, loops up to max steps, and triggers HITL interrupts when required.

Args:
    prompt (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.
    user_id (str): Unique identifier of the executing user/principal.
    task_id (Optional[str]): Unique identifier for the long-running asynchronous agent workflow. (default: None)
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    SupervisorExecutionResponse: Instance of `SupervisorExecutionResponse`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `prompt` | `str` | Required |
| `tenant_id` | `str` | Required |
| `user_id` | `str` | Required |
| `task_id` | `Optional[str]` | Default: `None` |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `SupervisorExecutionResponse`

[Source: src/agents/supervisor.py#L45](file:///D:/Projects/prod-ready-ai/src/agents/supervisor.py#L45)

---

## `src/agents/tool_gateway.py`
<a id='srcagentstool_gatewaypy'></a>

*Module 5: Tool Gateway & Tenant-Scoped Execution Layer.

JS/TS Analogy:
    The Tool Gateway is equivalent to a secured RPC dispatcher / middleware wrapper in TypeScript:
    ```typescript
    export async function executeTool(toolName: string, rawArgs: unknown, context: RequestContext): Promise<ToolResponse> {
        try {
            const schema = registry.getSchema(toolName);
            const validated = schema.parse(rawArgs);
            // Invariant: Override tenantId with trusted server context
            validated.tenantId = context.tenantId;
            const res = await registry.getHandler(toolName)(validated);
            return { success: true, result: res };
        } catch (err) {
            return { success: false, errorMessage: err.message }; // Non-crashing
        }
    }
    ```*

**Total Definitions:** 6

### `ToolGateway.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes an empty tool gateway registry for tools and handlers.

**Returns:** `None / Inferred`

[Source: src/agents/tool_gateway.py#L40](file:///D:/Projects/prod-ready-ai/src/agents/tool_gateway.py#L40)

---

### `ToolGateway.register_tool`

```python
def register_tool(self, name: str, description: str, schema: type[BaseModel], handler: Callable[..., Coroutine[Any, Any, Any]], is_destructive: bool = False, required_role: str = 'member')
```

**Description:**  
Registers a typed tool handler with schema and safety flags.

Args:
    name (str): Parameter for name.
    description (str): Parameter for description.
    schema (type[BaseModel]): Parameter for schema.
    handler (Callable[..., Coroutine[Any, Any, Any]]): Parameter for handler.
    is_destructive (bool): Parameter for is destructive. (default: False)
    required_role (str): Parameter for required role. (default: 'member')

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `name` | `str` | Required |
| `description` | `str` | Required |
| `schema` | `type[BaseModel]` | Required |
| `handler` | `Callable[..., Coroutine[Any, Any, Any]]` | Required |
| `is_destructive` | `bool` | Default: `False` |
| `required_role` | `str` | Default: `'member'` |

**Returns:** `None / Inferred`

[Source: src/agents/tool_gateway.py#L46](file:///D:/Projects/prod-ready-ai/src/agents/tool_gateway.py#L46)

---

### `ToolGateway.get_tool_definitions`

```python
def get_tool_definitions(self) -> Dict[str, ToolDefinition]
```

**Description:**  
Returns a dictionary mapping tool names to their serializable JSON schemas.

Returns:
    Dict[str, ToolDefinition]: Structured dictionary containing execution metadata or results.

**Returns:** `Dict[str, ToolDefinition]`

[Source: src/agents/tool_gateway.py#L80](file:///D:/Projects/prod-ready-ai/src/agents/tool_gateway.py#L80)

---

### `ToolGateway.retrieve_relevant_tools`

```python
def retrieve_relevant_tools(self, query: str, top_k: int = 3) -> List[ToolDefinition]
```

**Description:**  
Step 8: Dynamic Tool Retrieval.

If platform defines >20 tools, vector/lexical search tool descriptions to inject ONLY
the top-3 relevant schemas into the prompt, preventing context bloat and tool distraction.
JS/TS Analogy:
`tools.filter(t => matchesIntent(query, t.description)).slice(0, topK)`

Args:
    query (str): The natural language query or instruction string.
    top_k (int): Maximum number of candidate records or items to retrieve. (default: 3)

Returns:
    List[ToolDefinition]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `top_k` | `int` | Default: `3` |

**Returns:** `List[ToolDefinition]`

[Source: src/agents/tool_gateway.py#L89](file:///D:/Projects/prod-ready-ai/src/agents/tool_gateway.py#L89)

---

### `ToolGateway.is_destructive`

```python
def is_destructive(self, tool_name: str) -> bool
```

**Description:**  
Checks if a registered tool is marked destructive, requiring Human-In-The-Loop approval.

Args:
    tool_name (str): Parameter for tool name.

Returns:
    bool: True if the is destructive operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tool_name` | `str` | Required |

**Returns:** `bool`

[Source: src/agents/tool_gateway.py#L118](file:///D:/Projects/prod-ready-ai/src/agents/tool_gateway.py#L118)

---

### `ToolGateway.execute`

```python
async def execute(self, request: ToolExecutionRequest) -> ToolExecutionResponse
```

**Description:**  
Executes a registered tool securely:

1. Checks tool existence.
2. Idempotency Key check: if provided, skips duplicate billing/mutations.
3. Validates parameters against Pydantic schema.
4. Enforces tenant injection from RequestContext (overriding LLM args).
5. Validates SQL injection filters if applicable.
6. Encapsulates all execution exceptions into graceful error responses.

Args:
    request (ToolExecutionRequest): HTTP request object or incoming endpoint payload model.

Returns:
    ToolExecutionResponse: Instance of `ToolExecutionResponse`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `ToolExecutionRequest` | Required |

**Returns:** `ToolExecutionResponse`

[Source: src/agents/tool_gateway.py#L131](file:///D:/Projects/prod-ready-ai/src/agents/tool_gateway.py#L131)

---

## `src/agents/workers.py`
<a id='srcagentsworkerspy'></a>

*Topic 16: Multi-Agent Supervisor-Worker Architecture & Isolated Scratchpads.

JS/TS Analogy:
    Worker agents function as micro-services or worker threads with isolated memory:
    ```typescript
    class WorkerAgent {
        private scratchpad: string[] = [];
        async execute(subTask: string): Promise<string> {
            this.scratchpad.push(subTask);
            const result = await this.runTask(subTask);
            return result; // Only return concise summary to Supervisor
        }
    }
    ```*

**Total Definitions:** 12

### `sql_query_tool_handler`

```python
async def sql_query_tool_handler(args: SQLQueryInput) -> Dict[str, Any]
```

**Description:**  
Safe read-only SQL execution scoped by tenant_id against live database.

Args:
    args (SQLQueryInput): Parameter for args.

Returns:
    Dict[str, Any]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `args` | `SQLQueryInput` | Required |

**Returns:** `Dict[str, Any]`

[Source: src/agents/workers.py#L60](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L60)

---

### `rag_search_tool_handler`

```python
async def rag_search_tool_handler(args: RAGSearchInput) -> Dict[str, Any]
```

**Description:**  
Knowledge base search tool handler.

Args:
    args (RAGSearchInput): Parameter for args.

Returns:
    Dict[str, Any]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `args` | `RAGSearchInput` | Required |

**Returns:** `Dict[str, Any]`

[Source: src/agents/workers.py#L95](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L95)

---

### `delete_resource_tool_handler`

```python
async def delete_resource_tool_handler(args: DeleteResourceInput) -> Dict[str, Any]
```

**Description:**  
Destructive operation: removes a resource (Requires HITL approval).

Args:
    args (DeleteResourceInput): Parameter for args.

Returns:
    Dict[str, Any]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `args` | `DeleteResourceInput` | Required |

**Returns:** `Dict[str, Any]`

[Source: src/agents/workers.py#L118](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L118)

---

### `BaseWorker.__init__`

```python
def __init__(self, role: AgentRole)
```

**Description:**  
Initializes worker with a specific agent role and empty scratchpad.

Args:
    role (AgentRole): Role-based access control level (e.g., 'admin', 'operator', 'member').

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `role` | `AgentRole` | Required |

**Returns:** `None / Inferred`

[Source: src/agents/workers.py#L169](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L169)

---

### `BaseWorker.record_step`

```python
def record_step(self, thought: str, action: str, result: str)
```

**Description:**  
Appends a Thought-Action-Observation step to the agent's private scratchpad.

Args:
    thought (str): Internal reasoning / chain-of-thought rationale of the agent.
    action (str): Parameter for action.
    result (str): Parameter for result.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `thought` | `str` | Required |
| `action` | `str` | Required |
| `result` | `str` | Required |

**Returns:** `None / Inferred`

[Source: src/agents/workers.py#L179](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L179)

---

### `BaseWorker.clear_scratchpad`

```python
def clear_scratchpad(self)
```

**Description:**  
Clears the worker scratchpad history before starting a new sub-task.

**Returns:** `None / Inferred`

[Source: src/agents/workers.py#L190](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L190)

---

### `SQLWorker.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the SQLWorker specialized in database analytics and session state querying.

**Returns:** `None / Inferred`

[Source: src/agents/workers.py#L199](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L199)

---

### `SQLWorker.execute_task`

```python
async def execute_task(self, prompt: str, tenant_id: str) -> str
```

**Description:**  
Executes a targeted SQL query against relational storage using the tool gateway.

Records observations in its local scratchpad and returns a formatted summary.

Args:
    prompt (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `prompt` | `str` | Required |
| `tenant_id` | `str` | Required |

**Returns:** `str`

[Source: src/agents/workers.py#L205](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L205)

---

### `RAGWorker.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the RAGWorker specialized in hybrid vector, BM25, and knowledge graph retrieval.

**Returns:** `None / Inferred`

[Source: src/agents/workers.py#L230](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L230)

---

### `RAGWorker.execute_task`

```python
async def execute_task(self, query: str, tenant_id: str) -> str
```

**Description:**  
Executes knowledge retrieval via search_knowledge_base tool, synthesizing passages and graph facts.

Args:
    query (str): The natural language query or instruction string.
    tenant_id (str): Unique multi-tenant isolation identifier.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `query` | `str` | Required |
| `tenant_id` | `str` | Required |

**Returns:** `str`

[Source: src/agents/workers.py#L236](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L236)

---

### `ActionWorker.__init__`

```python
def __init__(self)
```

**Description:**  
Initializes the ActionWorker specialized in mutating resources and handling destructive tools.

**Returns:** `None / Inferred`

[Source: src/agents/workers.py#L260](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L260)

---

### `ActionWorker.prepare_destructive_action`

```python
def prepare_destructive_action(self, resource_id: str) -> ToolExecutionRequest
```

**Description:**  
Prepares a destructive tool call that requires HITL approval.

Args:
    resource_id (str): Parameter for resource id.

Returns:
    ToolExecutionRequest: Instance of `ToolExecutionRequest`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `resource_id` | `str` | Required |

**Returns:** `ToolExecutionRequest`

[Source: src/agents/workers.py#L266](file:///D:/Projects/prod-ready-ai/src/agents/workers.py#L266)

---

# Guardrails & Drift Detection

## `src/guardrails/canary.py`
<a id='srcguardrailscanarypy'></a>

*Topic 23: Embedding Canary Startup Check (Fail-Fast Model Drift Defense).

JS/TS Analogy:
    The canary check operates like a critical health check / sanity assertion during server boot:
    ```typescript
    const currentEmbedding = await embed("CANARY_GOLDEN_STRING");
    const similarity = cosineSim(currentEmbedding, EXPECTED_BASELINE_FINGERPRINT);
    if (similarity < 0.999) {
        console.error("FATAL: Embedding model drift or version mismatch!");
        process.exit(1);
    }
    ```*

**Total Definitions:** 2

### `EmbeddingCanaryCheck._cosine_similarity`

```python
def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float
```

**Description:**  
Computes the cosine similarity between two vector embeddings: (a · b) / (||a|| * ||b||).

Used to measure semantic drift between the startup canary vector and reference baseline.

Args:
    vec_a (List[float]): Dense float embedding vector array.
    vec_b (List[float]): Dense float embedding vector array.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `vec_a` | `List[float]` | Required |
| `vec_b` | `List[float]` | Required |

**Returns:** `float`

[Source: src/guardrails/canary.py#L34](file:///D:/Projects/prod-ready-ai/src/guardrails/canary.py#L34)

---

### `EmbeddingCanaryCheck.verify_boot_canary`

```python
def verify_boot_canary(cls) -> bool
```

**Description:**  
Executes embedding canary validation. Raises RuntimeError if drift is detected.

Returns:
    bool: True if the verify boot canary operation succeeded/evaluated positive, False otherwise.

Raises:
    RuntimeError: If an error or invalid state occurs during execution.

**Returns:** `bool`

[Source: src/guardrails/canary.py#L52](file:///D:/Projects/prod-ready-ai/src/guardrails/canary.py#L52)

---

## `src/guardrails/nli_egress.py`
<a id='srcguardrailsnli_egresspy'></a>

*Step 9: Groundedness, Citation Attribution Engine & NLI Egress Guardrails.

MATHEMATICAL FOUNDATION:
1. Natural Language Inference (NLI) Probability Triplet:
   - Evaluates: P(Entailment), P(Neutral), P(Contradiction) such that:
     P(Entailment) + P(Neutral) + P(Contradiction) = 1.0
   - Hallucination Gate Condition: Flag & Intercept if P(Contradiction) >= 0.25

2. Source Citation Attribution Formula:
   - For every claim c_i in generated response C:
     Attributed_Doc(c_i) = argmax_{d_j in Docs} Similarity(c_i, d_j)
   - Formatted inline claim: "c_i [Doc j]" if P(Entailment | c_i, d_j) >= 0.70

JS/TS Analogy:
    Claim decomposition and citation mapping is like AST parsing and source mapping:
    ```typescript
    const claims = extractAtomicClaims(text);
    const verifiedClaims = await Promise.all(claims.map(async (c) => {
        const { pEntailment, pContradiction, matchedDoc } = await evaluateNLI(c, contextDocs);
        if (pContradiction > 0.25) throw new HallucinationAlert();
        return `${c} [${matchedDoc.id}]`;
    }));
    ```*

**Total Definitions:** 3

### `NLIEgressGuardrail._decompose_into_claims`

```python
def _decompose_into_claims(text: str) -> List[str]
```

**Description:**  
Splits composite generated text into atomic, testable propositional claims.

Args:
    text (str): Raw textual content to process, parse, or evaluate.

Returns:
    List[str]: List of matched items, processed chunks, or evaluation results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `text` | `str` | Required |

**Returns:** `List[str]`

[Source: src/guardrails/nli_egress.py#L84](file:///D:/Projects/prod-ready-ai/src/guardrails/nli_egress.py#L84)

---

### `NLIEgressGuardrail._evaluate_claim_probabilities`

```python
def _evaluate_claim_probabilities(cls, claim: str, retrieved_docs: List[Dict[str, Any]]) -> AtomicClaimVerdict
```

**Description:**  
Calculates P(Entailment), P(Neutral), P(Contradiction) across candidate passages.

In production, executes a fine-tuned DeBERTa-v3-large NLI classifier.

Args:
    claim (str): Parameter for claim.
    retrieved_docs (List[Dict[str, Any]]): Parameter for retrieved docs.

Returns:
    AtomicClaimVerdict: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `claim` | `str` | Required |
| `retrieved_docs` | `List[Dict[str, Any]]` | Required |

**Returns:** `AtomicClaimVerdict`

[Source: src/guardrails/nli_egress.py#L98](file:///D:/Projects/prod-ready-ai/src/guardrails/nli_egress.py#L98)

---

### `NLIEgressGuardrail.verify_response`

```python
async def verify_response(cls, generated_response: str, retrieved_context: List[str], doc_metadata: Optional[List[Dict[str, Any]]] = None, trace_id: Optional[str] = None) -> NLIGuardrailReport
```

**Description:**  
Executes egress guardrail evaluation over the LLM output:

1. Decomposes response into discrete factual atomic claims.
2. Computes Natural Language Inference (NLI) probability triplets [Entailment, Contradiction, Neutral].
3. Appends verifiable citations (`[Doc_X]`) for entailed claims.
4. Calculates hallucination score and blocks ungrounded output from exiting the API boundary.

Args:
    generated_response (str): Parameter for generated response.
    retrieved_context (List[str]): Parameter for retrieved context.
    doc_metadata (Optional[List[Dict[str, Any]]]): Arbitrary metadata dictionary associated with the payload or document. (default: None)
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    NLIGuardrailReport: Instance of `NLIGuardrailReport`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `generated_response` | `str` | Required |
| `retrieved_context` | `List[str]` | Required |
| `doc_metadata` | `Optional[List[Dict[str, Any]]]` | Default: `None` |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `NLIGuardrailReport`

[Source: src/guardrails/nli_egress.py#L201](file:///D:/Projects/prod-ready-ai/src/guardrails/nli_egress.py#L201)

---

# Data Operations & Ingestion

## `src/data_ops/blue_green.py`
<a id='srcdata_opsblue_greenpy'></a>

*Topic 14: Zero-Downtime Blue/Green Vector Collection Alias Swap Protocol.

JS/TS Analogy:
    Blue/Green alias swapping is like atomic symlink switching or Kubernetes Service routing:
    ```typescript
    await qdrant.updateAliases({
        actions: [
            { deleteAlias: { aliasName: 'kb_live', collectionName: 'kb_v1_blue' } },
            { createAlias: { aliasName: 'kb_live', collectionName: 'kb_v2_green' } }
        ]
    });
    ```*

**Total Definitions:** 2

### `BlueGreenIndexManager.run_canary_validation`

```python
async def run_canary_validation(cls, target_collection: str, tenant_id: str) -> bool
```

**Description:**  
Executes canary queries against the newly indexed Green collection before promoting to live traffic.

Args:
    target_collection (str): Parameter for target collection.
    tenant_id (str): Unique multi-tenant isolation identifier.

Returns:
    bool: True if the run canary validation operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `target_collection` | `str` | Required |
| `tenant_id` | `str` | Required |

**Returns:** `bool`

[Source: src/data_ops/blue_green.py#L44](file:///D:/Projects/prod-ready-ai/src/data_ops/blue_green.py#L44)

---

### `BlueGreenIndexManager.execute_blue_green_swap`

```python
async def execute_blue_green_swap(cls, alias_name: str = settings.QDRANT_COLLECTION_NAME, blue_name: str = 'kb_v1_blue', green_name: str = 'kb_v2_green', tenant_id: str = 'default_tenant') -> BlueGreenSwapReport
```

**Description:**  
Performs the complete Blue/Green lifecycle:

1. Canary health check on Green collection.
2. Atomic alias swap: delete alias from Blue -> create alias to Green.

Args:
    alias_name (str): Name of the vector collection or alias index. (default: settings.QDRANT_COLLECTION_NAME)
    blue_name (str): Parameter for blue name. (default: 'kb_v1_blue')
    green_name (str): Parameter for green name. (default: 'kb_v2_green')
    tenant_id (str): Unique multi-tenant isolation identifier. (default: 'default_tenant')

Returns:
    BlueGreenSwapReport: Instance of `BlueGreenSwapReport`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `alias_name` | `str` | Default: `settings.QDRANT_COLLECTION_NAME` |
| `blue_name` | `str` | Default: `'kb_v1_blue'` |
| `green_name` | `str` | Default: `'kb_v2_green'` |
| `tenant_id` | `str` | Default: `'default_tenant'` |

**Returns:** `BlueGreenSwapReport`

[Source: src/data_ops/blue_green.py#L74](file:///D:/Projects/prod-ready-ai/src/data_ops/blue_green.py#L74)

---

## `src/data_ops/dedup.py`
<a id='srcdata_opsdeduppy'></a>

*Topic 15: Content Deduplication Worker (SHA-256 Chunk Hashing).

JS/TS Analogy:
    Deduplication acts as an idempotent content-addressed storage filter:
    ```typescript
    const hash = crypto.createHash('sha256').update(`${tenantId}:${chunkText}`).digest('hex');
    const exists = await db.contentHash.findUnique({ where: { hashId: hash } });
    if (exists) return { skipped: true };
    ```*

**Total Definitions:** 3

### `ContentDeduplicator.compute_chunk_hash`

```python
def compute_chunk_hash(tenant_id: str, doc_id: str, chunk_text: str) -> str
```

**Description:**  
Computes deterministic SHA-256 content digest.

Args:
    tenant_id (str): Unique multi-tenant isolation identifier.
    doc_id (str): Unique identifier for the document or chunk entity.
    chunk_text (str): Parameter for chunk text.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tenant_id` | `str` | Required |
| `doc_id` | `str` | Required |
| `chunk_text` | `str` | Required |

**Returns:** `str`

[Source: src/data_ops/dedup.py#L30](file:///D:/Projects/prod-ready-ai/src/data_ops/dedup.py#L30)

---

### `ContentDeduplicator.filter_unchanged_chunks`

```python
async def filter_unchanged_chunks(cls, tenant_id: str, doc_id: str, chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]
```

**Description:**  
Filters out chunks that already exist in PostgreSQL with identical SHA-256 hash.

Returns (new_or_modified_chunks, skipped_count).

Args:
    tenant_id (str): Unique multi-tenant isolation identifier.
    doc_id (str): Unique identifier for the document or chunk entity.
    chunks (List[Dict[str, Any]]): Parameter for chunks.

Returns:
    Tuple[List[Dict[str, Any]], int]: Structured dictionary containing execution metadata or results.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tenant_id` | `str` | Required |
| `doc_id` | `str` | Required |
| `chunks` | `List[Dict[str, Any]]` | Required |

**Returns:** `Tuple[List[Dict[str, Any]], int]`

[Source: src/data_ops/dedup.py#L46](file:///D:/Projects/prod-ready-ai/src/data_ops/dedup.py#L46)

---

### `ContentDeduplicator.record_new_chunk_hashes`

```python
async def record_new_chunk_hashes(cls, tenant_id: str, doc_id: str, new_chunks: List[Dict[str, Any]])
```

**Description:**  
Persists newly embedded chunk hashes into PostgreSQL.

Args:
    tenant_id (str): Unique multi-tenant isolation identifier.
    doc_id (str): Unique identifier for the document or chunk entity.
    new_chunks (List[Dict[str, Any]]): Parameter for new chunks.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `tenant_id` | `str` | Required |
| `doc_id` | `str` | Required |
| `new_chunks` | `List[Dict[str, Any]]` | Required |

**Returns:** `None / Inferred`

[Source: src/data_ops/dedup.py#L94](file:///D:/Projects/prod-ready-ai/src/data_ops/dedup.py#L94)

---

## `src/data_ops/ingestion_pipeline.py`
<a id='srcdata_opsingestion_pipelinepy'></a>

*Topic 13: 50M Documents Ingestion Pipeline Architecture (Kafka / Celery / TEI GPU Batching / Deferred HNSW).

JS/TS Analogy:
    High-throughput stream processing pipeline (e.g. BullMQ / KafkaJS + worker clusters):
    ```typescript
    kafkaConsumer.subscribe({ topic: 'raw_documents' });
    await kafkaConsumer.run({
        eachBatch: async ({ batch }) => {
            const chunks = parallelExtractAndContextualize(batch.messages);
            const embeddings = await teiClient.embedBatch(chunks, { batchSize: 512 });
            await qdrantBulkInsert(embeddings, { disableIndexing: true });
        }
    });
    ```*

**Total Definitions:** 1

### `LargeScaleIngestionPipeline.ingest_document_batch`

```python
async def ingest_document_batch(cls, documents: List[Dict[str, Any]], tenant_id: str) -> IngestionBatchReport
```

**Description:**  
Executes a high-throughput multi-stage document ingestion batch:

1. Classifies document types and selects chunking strategies (Parent-Child, Sentence-Window, Semantic).
2. Applies SHA-256 content deduplication against relational metadata to skip unchanged chunks.
3. Prepends 50-token contextual situation headers to preserve semantic grounding.
4. Writes embeddings in batches to the vector database and records processing telemetry.

Args:
    documents (List[Dict[str, Any]]): Parameter for documents.
    tenant_id (str): Unique multi-tenant isolation identifier.

Returns:
    IngestionBatchReport: Instance of `IngestionBatchReport`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `documents` | `List[Dict[str, Any]]` | Required |
| `tenant_id` | `str` | Required |

**Returns:** `IngestionBatchReport`

[Source: src/data_ops/ingestion_pipeline.py#L50](file:///D:/Projects/prod-ready-ai/src/data_ops/ingestion_pipeline.py#L50)

---

## `src/data_ops/tombstoning.py`
<a id='srcdata_opstombstoningpy'></a>

*Step 10: Change Data Capture (CDC) Write-Ahead Log (WAL) Tombstoning for Vector Freshness.

JS/TS Analogy:
    CDC Tombstoning behaves like an event-driven cache invalidation listener (e.g., Debezium + Kafka consumer):
    ```typescript
    cdcConsumer.on('document_deleted', async (event: CDCPayload) => {
        await Promise.all([
            qdrant.deletePoints('collection', { filter: { must: [{ key: 'doc_id', match: { value: event.docId } }] } }),
            db.contentHash.deleteMany({ where: { docId: event.docId } }),
            redis.del(`cache:exact:${event.docId}`)
        ]);
    });
    ```*

**Total Definitions:** 1

### `CDCTombstoneWorker.process_tombstone_event`

```python
async def process_tombstone_event(cls, event: CDCEvent, trace_id: Optional[str] = None) -> CDCTombstoneReport
```

**Description:**  
Executes an atomic multi-storage purge upon receiving a Change Data Capture (CDC) delete event:

1. Deletes vector embeddings from Qdrant by document and tenant ID.
2. Purges deduplication content hashes from PostgreSQL to prevent orphaned records.
3. Invalidates associated Redis semantic cache entries to prevent serving stale answers.

Args:
    event (CDCEvent): Parameter for event.
    trace_id (Optional[str]): Optional distributed trace ID for Langfuse telemetry and observability. (default: None)

Returns:
    CDCTombstoneReport: Instance of `CDCTombstoneReport`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `event` | `CDCEvent` | Required |
| `trace_id` | `Optional[str]` | Default: `None` |

**Returns:** `CDCTombstoneReport`

[Source: src/data_ops/tombstoning.py#L67](file:///D:/Projects/prod-ready-ai/src/data_ops/tombstoning.py#L67)

---

# Evaluations & Playbooks

## `src/evals/ci_eval_gate.py`
<a id='srcevalsci_eval_gatepy'></a>

*Step 11: CI/CD Evaluation Metrics Engine & Information Retrieval Formulas.

MATHEMATICAL FOUNDATIONS (INFORMATION RETRIEVAL & GENERATION METRICS):
1. Recall@K:
   Recall@K = |Retrieved_K cap Relevant| / |Relevant|

2. Precision@K:
   Precision@K = |Retrieved_K cap Relevant| / K

3. Mean Reciprocal Rank (MRR):
   MRR = (1 / |Q|) * sum_{i=1}^{|Q|} (1 / rank_i)
   where rank_i is the rank position of the FIRST relevant document for query i.

4. Normalized Discounted Cumulative Gain (nDCG@K):
   DCG@K = sum_{i=1}^K ( (2^{rel_i} - 1) / log_2(i + 1) )
   IDCG@K = Ideal DCG (calculated on perfectly sorted relevance grades)
   nDCG@K = DCG@K / IDCG@K

5. Generation Metrics:
   - Faithfulness >= 0.92 (Groundedness ratio)
   - Answer Relevancy >= 0.88 (Intent alignment ratio)

JS/TS Analogy:
    IR metrics evaluation is like calculating performance telemetry across test batches:
    ```typescript
    const mrr = queries.reduce((acc, q) => acc + (1 / q.firstRelevantRank), 0) / queries.length;
    const recall = retrieved.filter(r => relevant.has(r)).length / relevant.size;
    ```*

**Total Definitions:** 7

### `InformationRetrievalEvaluator.compute_recall_at_k`

```python
def compute_recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int = 5) -> float
```

**Description:**  
Recall@K = |Retrieved_K cap Relevant| / |Relevant|

Args:
    retrieved_ids (List[str]): Parameter for retrieved ids.
    relevant_ids (Set[str]): Parameter for relevant ids.
    k (int): Maximum number of candidate records or items to retrieve. (default: 5)

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `retrieved_ids` | `List[str]` | Required |
| `relevant_ids` | `Set[str]` | Required |
| `k` | `int` | Default: `5` |

**Returns:** `float`

[Source: src/evals/ci_eval_gate.py#L91](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L91)

---

### `InformationRetrievalEvaluator.compute_precision_at_k`

```python
def compute_precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int = 5) -> float
```

**Description:**  
Precision@K = |Retrieved_K cap Relevant| / K

Args:
    retrieved_ids (List[str]): Parameter for retrieved ids.
    relevant_ids (Set[str]): Parameter for relevant ids.
    k (int): Maximum number of candidate records or items to retrieve. (default: 5)

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `retrieved_ids` | `List[str]` | Required |
| `relevant_ids` | `Set[str]` | Required |
| `k` | `int` | Default: `5` |

**Returns:** `float`

[Source: src/evals/ci_eval_gate.py#L110](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L110)

---

### `InformationRetrievalEvaluator.compute_mrr`

```python
def compute_mrr(retrieved_ids: List[str], relevant_ids: Set[str]) -> float
```

**Description:**  
MRR = 1 / rank of first relevant document.

Args:
    retrieved_ids (List[str]): Parameter for retrieved ids.
    relevant_ids (Set[str]): Parameter for relevant ids.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `retrieved_ids` | `List[str]` | Required |
| `relevant_ids` | `Set[str]` | Required |

**Returns:** `float`

[Source: src/evals/ci_eval_gate.py#L129](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L129)

---

### `InformationRetrievalEvaluator.compute_ndcg_at_k`

```python
def compute_ndcg_at_k(cls, retrieved_ids: List[str], relevance_grades: Dict[str, int], k: int = 5) -> float
```

**Description:**  
nDCG@K = DCG@K / IDCG@K

DCG@K = sum_{i=1}^K ( (2^{rel_i} - 1) / log_2(i + 1) )

Args:
    retrieved_ids (List[str]): Parameter for retrieved ids.
    relevance_grades (Dict[str, int]): Parameter for relevance grades.
    k (int): Maximum number of candidate records or items to retrieve. (default: 5)

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `retrieved_ids` | `List[str]` | Required |
| `relevance_grades` | `Dict[str, int]` | Required |
| `k` | `int` | Default: `5` |

**Returns:** `float`

[Source: src/evals/ci_eval_gate.py#L148](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L148)

---

### `CIEvaluationRunner._compute_faithfulness`

```python
def _compute_faithfulness(generated_answer: str, context: List[str]) -> float
```

**Description:**  
Calculates factual grounding ratio.

Args:
    generated_answer (str): Parameter for generated answer.
    context (List[str]): Retrieved text contexts or reference document passages.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `generated_answer` | `str` | Required |
| `context` | `List[str]` | Required |

**Returns:** `float`

[Source: src/evals/ci_eval_gate.py#L196](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L196)

---

### `CIEvaluationRunner._compute_answer_relevancy`

```python
def _compute_answer_relevancy(generated_answer: str, query: str) -> float
```

**Description:**  
Calculates query intent alignment ratio.

Args:
    generated_answer (str): Parameter for generated answer.
    query (str): The natural language query or instruction string.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `generated_answer` | `str` | Required |
| `query` | `str` | Required |

**Returns:** `float`

[Source: src/evals/ci_eval_gate.py#L215](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L215)

---

### `CIEvaluationRunner.evaluate_suite`

```python
async def evaluate_suite(cls, test_cases: List[GoldenTestCase], pipeline_runner_fn, k: int = 5) -> CIEvaluationGateSummary
```

**Description:**  
Executes an automated CI/CD evaluation gate over a Golden Dataset:

1. Runs the end-to-end RAG pipeline across test queries.
2. Computes Information Retrieval metrics (Recall@K, Precision@K, MRR, nDCG@K).
3. Measures RAG triad metrics (Faithfulness, Answer Relevancy, Context Recall).
4. Blocks deployment if aggregate metrics violate production quality thresholds.

Args:
    test_cases (List[GoldenTestCase]): Parameter for test cases.
    pipeline_runner_fn (Any): Parameter for pipeline runner fn.
    k (int): Maximum number of candidate records or items to retrieve. (default: 5)

Returns:
    CIEvaluationGateSummary: Instance of `CIEvaluationGateSummary`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `test_cases` | `List[GoldenTestCase]` | Required |
| `pipeline_runner_fn` | `Any` | Required |
| `k` | `int` | Default: `5` |

**Returns:** `CIEvaluationGateSummary`

[Source: src/evals/ci_eval_gate.py#L240](file:///D:/Projects/prod-ready-ai/src/evals/ci_eval_gate.py#L240)

---

## `src/evals/debugging_playbooks.py`
<a id='srcevalsdebugging_playbookspy'></a>

*Topic 23: Production Debugging Playbooks & Evaluation Bias Neutralizers.

JS/TS Analogy:
    Think of these playbooks as architectural runbooks and diagnostic middleware:
    ```typescript
    // Diagnosing eval degradation patterns and applying automated mitigations
    const normalizedScore = applyLengthPenalty(rawJudgeScore, responseLength);
    const debiasedScore = runSwapTest(candidateA, candidateB);
    ```*

**Total Definitions:** 3

### `DebuggingPlaybookRegistry.remediate_overconstrained_prompt`

```python
def remediate_overconstrained_prompt(system_prompt: str) -> str
```

**Description:**  
Removes aggressive refusal patterns and injects helpful grounded synthesis instructions.

Args:
    system_prompt (str): Parameter for system prompt.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `system_prompt` | `str` | Required |

**Returns:** `str`

[Source: src/evals/debugging_playbooks.py#L44](file:///D:/Projects/prod-ready-ai/src/evals/debugging_playbooks.py#L44)

---

### `DebuggingPlaybookRegistry.apply_recency_decay`

```python
def apply_recency_decay(base_score: float, age_in_days: float, decay_rate: float = 0.005) -> float
```

**Description:**  
Applies exponential recency decay to search scores: Score_decayed = Score * exp(-decay_rate * days).

Prevents obsolete documents from outranking newer versions in time-sensitive RAG domains.

Args:
    base_score (float): Parameter for base score.
    age_in_days (float): Parameter for age in days.
    decay_rate (float): Parameter for decay rate. (default: 0.005)

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `base_score` | `float` | Required |
| `age_in_days` | `float` | Required |
| `decay_rate` | `float` | Default: `0.005` |

**Returns:** `float`

[Source: src/evals/debugging_playbooks.py#L76](file:///D:/Projects/prod-ready-ai/src/evals/debugging_playbooks.py#L76)

---

### `DebuggingPlaybookRegistry.execute_swap_test`

```python
def execute_swap_test(cls, eval_fn, query: str, response_a: str, response_b: str) -> Tuple[str, bool]
```

**Description:**  
Executes symmetric swap test to neutralize LLM judge position bias.

Returns (winning_model, is_consistent).

Args:
    eval_fn (Any): Parameter for eval fn.
    query (str): The natural language query or instruction string.
    response_a (str): Parameter for response a.
    response_b (str): Parameter for response b.

Returns:
    Tuple[str, bool]: True if the execute swap test operation succeeded/evaluated positive, False otherwise.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `eval_fn` | `Any` | Required |
| `query` | `str` | Required |
| `response_a` | `str` | Required |
| `response_b` | `str` | Required |

**Returns:** `Tuple[str, bool]`

[Source: src/evals/debugging_playbooks.py#L106](file:///D:/Projects/prod-ready-ai/src/evals/debugging_playbooks.py#L106)

---

## `src/evals/multimodal_eval.py`
<a id='srcevalsmultimodal_evalpy'></a>

*Topic 24: Multimodal RAG Evaluation (Bounding-Box IoU & Tabular Coordinate Alignment).

JS/TS Analogy:
    Multimodal geometry evaluation behaves like DOM/Canvas collision detection:
    ```typescript
    function computeIoU(boxA: BoundingBox, boxB: BoundingBox): number {
        const intersection = getIntersectionArea(boxA, boxB);
        const union = getArea(boxA) + getArea(boxB) - intersection;
        return intersection / union;
    }
    ```*

**Total Definitions:** 3

### `BoundingBox.area`

```python
def area(self) -> float
```

**Description:**  
Computes the 2D surface area of the bounding box for geometric IoU calculations.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Returns:** `float`

[Source: src/evals/multimodal_eval.py#L32](file:///D:/Projects/prod-ready-ai/src/evals/multimodal_eval.py#L32)

---

### `MultimodalEvaluator.compute_iou`

```python
def compute_iou(box_predicted: BoundingBox, box_ground_truth: BoundingBox) -> float
```

**Description:**  
Calculates Intersection-over-Union (IoU) between predicted and ground-truth bounding boxes.

Score >= 0.5 indicates accurate visual region localization.

Args:
    box_predicted (BoundingBox): Parameter for box predicted.
    box_ground_truth (BoundingBox): Parameter for box ground truth.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `box_predicted` | `BoundingBox` | Required |
| `box_ground_truth` | `BoundingBox` | Required |

**Returns:** `float`

[Source: src/evals/multimodal_eval.py#L55](file:///D:/Projects/prod-ready-ai/src/evals/multimodal_eval.py#L55)

---

### `MultimodalEvaluator.evaluate_tabular_alignment`

```python
def evaluate_tabular_alignment(predicted_cells: List[TabularCellCoordinate], ground_truth_cells: List[TabularCellCoordinate]) -> float
```

**Description:**  
Evaluates exact tabular matrix cell extraction accuracy.

Args:
    predicted_cells (List[TabularCellCoordinate]): Parameter for predicted cells.
    ground_truth_cells (List[TabularCellCoordinate]): Parameter for ground truth cells.

Returns:
    float: Computed numerical metric, similarity score, or count.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `predicted_cells` | `List[TabularCellCoordinate]` | Required |
| `ground_truth_cells` | `List[TabularCellCoordinate]` | Required |

**Returns:** `float`

[Source: src/evals/multimodal_eval.py#L85](file:///D:/Projects/prod-ready-ai/src/evals/multimodal_eval.py#L85)

---

# API Routers & Endpoints

## `src/api/billing_router.py`
<a id='srcapibilling_routerpy'></a>

*Billing & Webhook API Endpoints with Cryptographic Signature Verification.*

**Total Definitions:** 3

### `handle_stripe_webhook`

```python
async def handle_stripe_webhook(request: Request, stripe_signature: Optional[str] = Header(None, alias='Stripe-Signature'))
```

**Description:**  
Receives Stripe payment/subscription webhooks with cryptographic HMAC signature verification.

Args:
    request (Request): HTTP request object or incoming endpoint payload model.
    stripe_signature (Optional[str]): Parameter for stripe signature. (default: Header(None, alias='Stripe-Signature'))

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `Request` | Required |
| `stripe_signature` | `Optional[str]` | Default: `Header(None, alias='Stripe-Signature')` |

**Returns:** `None / Inferred`

[Source: src/api/billing_router.py#L18](file:///D:/Projects/prod-ready-ai/src/api/billing_router.py#L18)

---

### `handle_razorpay_webhook`

```python
async def handle_razorpay_webhook(request: Request, x_razorpay_signature: Optional[str] = Header(None, alias='X-Razorpay-Signature'))
```

**Description:**  
Receives Razorpay payment webhooks with HMAC-SHA256 signature verification.

Args:
    request (Request): HTTP request object or incoming endpoint payload model.
    x_razorpay_signature (Optional[str]): Parameter for x razorpay signature. (default: Header(None, alias='X-Razorpay-Signature'))

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `Request` | Required |
| `x_razorpay_signature` | `Optional[str]` | Default: `Header(None, alias='X-Razorpay-Signature')` |

**Returns:** `None / Inferred`

[Source: src/api/billing_router.py#L74](file:///D:/Projects/prod-ready-ai/src/api/billing_router.py#L74)

---

### `record_usage_meter`

```python
async def record_usage_meter(request: Request, x_billing_signature: Optional[str] = Header(None, alias='X-Billing-Signature'), x_billing_timestamp: Optional[float] = Header(None, alias='X-Billing-Timestamp'))
```

**Description:**  
Records signed token usage metering metrics for enterprise tenant billing.

Args:
    request (Request): HTTP request object or incoming endpoint payload model.
    x_billing_signature (Optional[str]): Parameter for x billing signature. (default: Header(None, alias='X-Billing-Signature'))
    x_billing_timestamp (Optional[float]): Parameter for x billing timestamp. (default: Header(None, alias='X-Billing-Timestamp'))

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `Request` | Required |
| `x_billing_signature` | `Optional[str]` | Default: `Header(None, alias='X-Billing-Signature')` |
| `x_billing_timestamp` | `Optional[float]` | Default: `Header(None, alias='X-Billing-Timestamp')` |

**Returns:** `None / Inferred`

[Source: src/api/billing_router.py#L118](file:///D:/Projects/prod-ready-ai/src/api/billing_router.py#L118)

---

## `src/api/dependencies.py`
<a id='srcapidependenciespy'></a>

*FastAPI Dependencies & Context Injections.

JS/TS Analogy:
    FastAPI `Depends` operates as an inversion-of-control (IoC) dependency container
    similar to NestJS injectors or tRPC context builders:
    ```typescript
    export const createContext = async ({ req }: CreateExpressContextOptions) => {
        const principal = await authenticateUser(req);
        return { principal, db, redis };
    };
    ```*

**Total Definitions:** 2

### `get_db_session`

```python
async def get_db_session() -> AsyncGenerator[AsyncSession, None]
```

**Description:**  
Dependency injecting active async SQLAlchemy session.

Returns:
    AsyncGenerator[AsyncSession, None]: Instance of `AsyncGenerator[AsyncSession, None]`.

**Returns:** `AsyncGenerator[AsyncSession, None]`

[Source: src/api/dependencies.py#L23](file:///D:/Projects/prod-ready-ai/src/api/dependencies.py#L23)

---

### `get_authenticated_user`

```python
def get_authenticated_user(principal: AuthenticatedPrincipal = Depends(get_current_principal)) -> AuthenticatedPrincipal
```

**Description:**  
Dependency providing verified multi-tenant principal.

Args:
    principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))

Returns:
    AuthenticatedPrincipal: Instance of `AuthenticatedPrincipal`.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `principal` | `AuthenticatedPrincipal` | Default: `Depends(get_current_principal)` |

**Returns:** `AuthenticatedPrincipal`

[Source: src/api/dependencies.py#L34](file:///D:/Projects/prod-ready-ai/src/api/dependencies.py#L34)

---

## `src/api/eval_router.py`
<a id='srcapieval_routerpy'></a>

*Evaluation Router: Information Retrieval (IR) Metrics & CI Quality Gate.

Exposes endpoints for computing mathematical IR evaluation metrics:
- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)
- CI Evaluation Golden Gate Test Suite*

**Total Definitions:** 3

### `compute_ir_metrics`

```python
async def compute_ir_metrics(payload: IRMetricsRequest)
```

**Description:**  
Computes formal Information Retrieval (IR) metrics on a retrieved document ranking:

- **Recall@K**: Proportion of ground-truth relevant documents retrieved in top-K.
- **Precision@K**: Proportion of top-K retrieved documents that are relevant.
- **Mean Reciprocal Rank (MRR)**: Reciprocal of the rank position of the first relevant document.
- **nDCG@K**: Normalized Discounted Cumulative Gain factoring in graded relevance and logarithmic position discounting.

Args:
    payload (IRMetricsRequest): Arbitrary metadata dictionary associated with the payload or document.

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `IRMetricsRequest` | Required |

**Returns:** `None / Inferred`

[Source: src/api/eval_router.py#L85](file:///D:/Projects/prod-ready-ai/src/api/eval_router.py#L85)

---

### `compute_batch_ir_metrics`

```python
async def compute_batch_ir_metrics(payload: BatchIRMetricsRequest)
```

**Description:**  
Evaluates an entire batch of query retrieval rankings and returns aggregate means

for Recall@K, Precision@K, MRR, and nDCG@K.

Args:
    payload (BatchIRMetricsRequest): Arbitrary metadata dictionary associated with the payload or document.

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `payload` | `BatchIRMetricsRequest` | Required |

**Returns:** `None / Inferred`

[Source: src/api/eval_router.py#L144](file:///D:/Projects/prod-ready-ai/src/api/eval_router.py#L144)

---

### `run_ci_gate`

```python
async def run_ci_gate(custom_golden_set: Optional[List[GoldenTestCase]] = None)
```

**Description:**  
Executes the automated CI/CD evaluation gate measuring both:

1. IR Metrics: Mean Recall@K, Mean Precision@K, Mean MRR, Mean nDCG@K.
2. Generation Quality: Faithfulness (>=0.92) & Answer Relevancy (>=0.88).

Args:
    custom_golden_set (Optional[List[GoldenTestCase]]): Parameter for custom golden set. (default: None)

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `custom_golden_set` | `Optional[List[GoldenTestCase]]` | Default: `None` |

**Returns:** `None / Inferred`

[Source: src/api/eval_router.py#L223](file:///D:/Projects/prod-ready-ai/src/api/eval_router.py#L223)

---

## `src/api/stream_router.py`
<a id='srcapistream_routerpy'></a>

*Step 12: FastAPI Server-Sent Events (SSE) Streaming Router (Module 8).

JS/TS Analogy:
    `async def` with `yield` in Python is identical to an Async Generator in TypeScript / Node.js:
    ```typescript
    async function* sseStreamGenerator(req: Request): AsyncGenerator<string> {
        yield `event: trace_init
data: ${JSON.stringify({ traceId })}

`;
        for (const token of tokenStream) {
            yield `event: token
data: ${JSON.stringify({ token })}

`;
        }
        yield `event: citation_verified
data: ${JSON.stringify({ citations })}

`;
        yield `event: trace_complete
data: ${JSON.stringify({ status: 'done' })}

`;
    }
    ```*

**Total Definitions:** 11

### `format_sse`

```python
def format_sse(event: str, data: Dict[str, Any]) -> str
```

**Description:**  
Formats payload as a standard SSE wire frame.

Args:
    event (str): Parameter for event.
    data (Dict[str, Any]): Parameter for data.

Returns:
    str: Output string or serialized payload.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `event` | `str` | Required |
| `data` | `Dict[str, Any]` | Required |

**Returns:** `str`

[Source: src/api/stream_router.py#L65](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L65)

---

### `_step_security_sanitization`

```python
async def _step_security_sanitization(prompt: str, session_id: str, trace_id: str) -> tuple[List[str], bool, str]
```

**Description:**  
Step 1: Ingress Security Sanitization & PII Redaction (Module 1).
Returns (events, is_safe, sanitized_prompt).

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `prompt` | `str` | Required |
| `session_id` | `str` | Required |
| `trace_id` | `str` | Required |

**Returns:** `tuple[List[str], bool, str]`

[Source: src/api/stream_router.py#L84](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L84)

---

### `_stream_cached_response`

```python
async def _stream_cached_response(cached_text: str, session_id: str, trace_id: str, similarity: float, latency_ms: float) -> AsyncGenerator[str, None]
```

**Description:**  
Streams a cached response in fast chunks.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `cached_text` | `str` | Required |
| `session_id` | `str` | Required |
| `trace_id` | `str` | Required |
| `similarity` | `float` | Required |
| `latency_ms` | `float` | Required |

**Returns:** `AsyncGenerator[str, None]`

[Source: src/api/stream_router.py#L117](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L117)

---

### `_step_retrieve_and_refine_context`

```python
async def _step_retrieve_and_refine_context(prompt: str, document_text: Optional[str], principal: AuthenticatedPrincipal, use_crag: bool, trace_id: str) -> tuple[List[str], List[str], List[Dict[str, Any]]]
```

**Description:**  
Step 3: Long-Context Gate, Hybrid RRF Retrieval, and CRAG Recovery.
Returns (events, refined_context, doc_metadata_items).

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `prompt` | `str` | Required |
| `document_text` | `Optional[str]` | Required |
| `principal` | `AuthenticatedPrincipal` | Required |
| `use_crag` | `bool` | Required |
| `trace_id` | `str` | Required |

**Returns:** `tuple[List[str], List[str], List[Dict[str, Any]]]`

[Source: src/api/stream_router.py#L140](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L140)

---

### `_step_optimize_attention_layout`

```python
def _step_optimize_attention_layout(refined_context: List[str]) -> tuple[str, List[str]]
```

**Description:**  
Step 4: Token Window Budgeting & Attention Layout Optimization.
Prevents context length exceed errors and eliminates the U-shaped 'Lost-in-the-Middle' dip.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `refined_context` | `List[str]` | Required |

**Returns:** `tuple[str, List[str]]`

[Source: src/api/stream_router.py#L211](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L211)

---

### `_step_run_resilient_supervisor`

```python
async def _step_run_resilient_supervisor(prompt: str, principal: AuthenticatedPrincipal, trace_id: str) -> tuple[List[str], Optional[SupervisorExecutionResponse], bool]
```

**Description:**  
Step 5: Resilient LLM Supervisor Execution with Exponential Backoff and Circuit Breaker.
Returns (events, agent_res, is_paused_for_hitl).

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `prompt` | `str` | Required |
| `principal` | `AuthenticatedPrincipal` | Required |
| `trace_id` | `str` | Required |

**Returns:** `tuple[List[str], Optional[SupervisorExecutionResponse], bool]`

[Source: src/api/stream_router.py#L249](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L249)

---

### `_step_verify_egress_and_stream`

```python
async def _step_verify_egress_and_stream(agent_res: SupervisorExecutionResponse, refined_context: List[str], doc_metadata_items: List[Dict[str, Any]], sanitized_prompt: str, principal: AuthenticatedPrincipal, session_id: str, trace_id: str, enable_semantic_cache: bool) -> AsyncGenerator[str, None]
```

**Description:**  
Step 6: Egress NLI Guardrail, Citation Verification, Token Streaming & Persistence.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `agent_res` | `SupervisorExecutionResponse` | Required |
| `refined_context` | `List[str]` | Required |
| `doc_metadata_items` | `List[Dict[str, Any]]` | Required |
| `sanitized_prompt` | `str` | Required |
| `principal` | `AuthenticatedPrincipal` | Required |
| `session_id` | `str` | Required |
| `trace_id` | `str` | Required |
| `enable_semantic_cache` | `bool` | Required |

**Returns:** `AsyncGenerator[str, None]`

[Source: src/api/stream_router.py#L324](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L324)

---

### `stream_agent_execution`

```python
async def stream_agent_execution(request: AgentStreamRequest, principal: AuthenticatedPrincipal = Depends(get_current_principal))
```

**Description:**  
Asynchronous Server-Sent Events (SSE) streaming endpoint.

Emits typed event stream envelopes covering the full lifecycle:
`trace_init`, `status`, `guardrail_notice`, `retrieval_complete`, `tool_call`,
`hitl_checkpoint`, `token`, `citation_verified`, and `trace_complete`.

Args:
    request (AgentStreamRequest): HTTP request object or incoming endpoint payload model.
    principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `AgentStreamRequest` | Required |
| `principal` | `AuthenticatedPrincipal` | Default: `Depends(get_current_principal)` |

**Returns:** `None / Inferred`

[Source: src/api/stream_router.py#L388](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L388)

---

### `resume_hitl_task`

```python
async def resume_hitl_task(request: HITLResumeRequest, principal: AuthenticatedPrincipal = Depends(get_current_principal))
```

**Description:**  
Resumes a paused Human-In-The-Loop task with explicit operator sign-off.

Args:
    request (HITLResumeRequest): HTTP request object or incoming endpoint payload model.
    principal (AuthenticatedPrincipal): Parameter for principal. (default: Depends(get_current_principal))

Raises:
    HTTPException: If an error or invalid state occurs during execution.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `HITLResumeRequest` | Required |
| `principal` | `AuthenticatedPrincipal` | Default: `Depends(get_current_principal)` |

**Returns:** `None / Inferred`

[Source: src/api/stream_router.py#L520](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L520)

---

### `orchestrate_agent_plan`

```python
async def orchestrate_agent_plan(request: OrchestrateRequest, principal: AuthenticatedPrincipal = Depends(get_current_principal))
```

**Description:**  
2026 Bounded Multi-Agent Orchestration Endpoint.
Executes ReWOO dependency planning, Typed Blackboard updates,
and Policy Engine governance.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `OrchestrateRequest` | Required |
| `principal` | `AuthenticatedPrincipal` | Default: `Depends(get_current_principal)` |

**Returns:** `None / Inferred`

[Source: src/api/stream_router.py#L572](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L572)

---

### `commit_or_reject_hitl_proposal`

```python
async def commit_or_reject_hitl_proposal(request: CommitProposalRequest, principal: AuthenticatedPrincipal = Depends(get_current_principal))
```

**Description:**  
2026 Propose-Then-Commit Endpoint.
Re-verifies live user permissions before executing mutating tools.

**Parameters:**

| Name | Type / Annotation | Description / Default |
| :--- | :--- | :--- |
| `request` | `CommitProposalRequest` | Required |
| `principal` | `AuthenticatedPrincipal` | Default: `Depends(get_current_principal)` |

**Returns:** `None / Inferred`

[Source: src/api/stream_router.py#L593](file:///D:/Projects/prod-ready-ai/src/api/stream_router.py#L593)

---
