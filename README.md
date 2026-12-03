# Enterprise Multi-Tenant Production GenAI & Agent Mesh Architecture (2026 Spec)

A production-grade, enterprise-ready multi-agent collective implemented with **FastAPI**, **PostgreSQL** (`asyncpg` / SQLAlchemy Async + `pgvector`), **Redis** (`redis.asyncio`), **Stateless MCP (2026-07-28 Spec)**, **GitOps Agent Manifests**, **Progressive Disclosure Skills (`skills.d/`)**, **Meta's Rule of Two**, **Dual-LLM Quarantined Readers**, **Durable Checkpointing**, and **OpenTelemetry / FinOps Telemetry**.

---

## 🏛️ End-to-End (E2E) Architecture Flowcharts

### 1. High-Level Executive Flowchart (Macro Pipeline)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '18px', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart LR
    C["<b>1. Client / A2A</b><br/>W3C Trace + JWT"] --> ING["<b>2. Ingress & IPI Defense</b><br/>Dual-LLM Reader & Tainting"]
    ING --> CP["<b>3. Control Plane</b><br/>Kill Switch & FinOps Cap"]
    CP --> RW["<b>4. ReWOO Planner</b><br/>Typed Blackboard & #E1 DAG"]
    RW --> R2["<b>5. Meta's Rule of Two</b><br/>Consequential Write Block"]
    R2 --> MCP["<b>6. Stateless MCP</b><br/>JSON-RPC 2.0 & Redis SETNX"]
    MCP --> MASK["<b>7. PostTool Masking</b><br/>>3k Chars -> Redis Ref ID"]
    MASK --> GW["<b>8. LLM Gateway & OTel</b><br/>Circuit Breaker & Fallback"]
    GW --> RESP["<b>Client Response</b><br/>SSE Stream / Final Output"]

    classDef stage fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#0f172a;
    classDef halt fill:#fef2f2,stroke:#dc2626,stroke-width:2px,color:#0f172a;
    class C,ING,CP,RW,R2,MCP,MASK,GW,RESP stage;
```

---

### 2. Deep-Dive Phase A: Ingress, Quarantined Reader & Control Plane

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '17px', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart TD
    Req["<b>Client Ingress Request</b><br/>(W3C traceparent + JWT Bearer)"] --> IngestCheck{"<b>Untrusted External<br/>Web/Docs/Email?</b>"}
    
    IngestCheck -- "Yes (External)" --> Strip["<b>Dual-LLM Quarantined Reader</b><br/>- Strip hidden CSS / display:none / script<br/>- Wrap in randomized XML spotlighting<br/>- Zero-tool extraction LLM"]
    Strip --> TaintOn["<b>Mark context_tainted = True</b>"]
    
    IngestCheck -- "No (Internal)" --> TaintOff["<b>Mark context_tainted = False</b>"]
    
    TaintOn --> PolicyGate["<b>Policy Engine Gate</b><br/>(control_plane/policy_engine.py)"]
    TaintOff --> PolicyGate
    
    PolicyGate --> KillCheck{"<b>Redis Kill Switch?</b><br/>kill_switch:agent<br/>revoked:session"}
    KillCheck -- "Active" --> HaltKill["<b>403 Emergency Halt</b><br/>Agent killed with zero downtime"]
    
    KillCheck -- "Clear" --> BudgetCheck{"<b>FinOps Budget?</b><br/>Session tokens & dollar cap"}
    BudgetCheck -- "Exceeded" --> HaltBudget["<b>429 Budget Halt</b><br/>Session spend capped"]
    
    BudgetCheck -- "Allowed" --> BlackboardInit["<b>Initialize Typed Blackboard</b><br/>(sql_scope, rag_scope, scratchpad)"]

    classDef defNode fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef warn fill:#fef2f2,stroke:#dc2626,stroke-width:2px;
    classDef ok fill:#f0fdf4,stroke:#16a34a,stroke-width:2px;
    class Req,Strip,PolicyGate,BlackboardInit defNode;
    class HaltKill,HaltBudget warn;
    class TaintOn,TaintOff ok;
```

---

### 3. Deep-Dive Phase B: ReWOO DAG Execution & Meta's Rule of Two

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '17px', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart TD
    BB["<b>Typed Blackboard State</b>"] --> Plan["<b>ReWOO Planner</b><br/>Formulate upfront DAG: #E1, #E2"]
    
    Plan --> StepIter{"<b>Next Step in Plan?</b><br/>(Hard cap: max_turns: 8)"}
    
    StepIter -- "Step Available" --> PreHook["<b>PreToolUse Hook</b><br/>- Live JIT RBAC check against DB<br/>- Audience token check ('agent-control-plane')"]
    
    PreHook --> RuleOfTwo{"<b>Meta's Rule of Two Check</b><br/>context_tainted == True<br/>AND is_consequential == True?"}
    
    RuleOfTwo -- "VIOLATION" --> BlockAction["<b>BLOCKED by Meta's Rule of Two</b><br/>Tainted context cannot execute consequential writes<br/>(IPI Exploit Neutralized)"]
    BlockAction --> RecBlocked["Record block to Blackboard scratchpad"]
    RecBlocked --> StepIter
    
    RuleOfTwo -- "PASSED" --> MutateCheck{"<b>Is Consequential Mutation?</b><br/>(Cloud restart, delete, refund)"}
    
    MutateCheck -- "Yes" --> HITL["<b>Route to Propose-Then-Commit HITL</b><br/>(Phase C)"]
    MutateCheck -- "No (Read-Only)" --> MCPCall["<b>Route to Stateless MCP Execution</b><br/>(Phase C)"]

    classDef blue fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef red fill:#fef2f2,stroke:#dc2626,stroke-width:2px;
    classDef green fill:#f0fdf4,stroke:#16a34a,stroke-width:2px;
    class BB,Plan,PreHook blue;
    class BlockAction red;
    class HITL,MCPCall green;
```

---

### 4. Deep-Dive Phase C: Propose-Then-Commit HITL & Stateless MCP

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '17px', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart TD
    subgraph HITLPhase ["Human-In-The-Loop Checkpoint"]
        InHITL["<b>Consequential Mutation Tool</b>"] --> Propose["<b>Step 1: Propose Action</b><br/>- Persist proposal + idempotency_key to PostgreSQL<br/>- Dual-write checkpoint to Redis<br/>- Pause task (status: PAUSED_FOR_HITL)"]
        Propose --> Review["<b>Operator Review in UI / Slack</b>"]
        Review --> Decision{"<b>Operator Decision?</b>"}
        Decision -- "Reject" --> Reject["Mark REJECTED in PostgreSQL<br/>Resume Blackboard with rejection notes"]
        Decision -- "Approve" --> LiveAuth["<b>Step 2: Live JIT Authorization Re-Check</b><br/>Verify live approver role == 'operator' | 'admin'"]
        LiveAuth --> Commit["<b>checkpointer.commit_hitl_action()</b>"]
    end

    subgraph MCPPhase ["Stateless MCP Server (2026-07-28 Spec)"]
        Commit --> MCPGate["<b>Stateless MCP Server (POST /mcp)</b><br/>params._meta: [protocol: '2026-07-28', trace_id, tenant_id]"]
        ReadTool["<b>Read-Only Tool (sql_query, rag_search)</b>"] --> MCPGate
        
        MCPGate --> VerifyHash["<b>Registry Service (registry/)</b><br/>Verify pinned SHA-256 schema hash<br/>(Block Metadata Rug-Pulls)"]
        VerifyHash --> LockCheck{"<b>Mutating Action?</b>"}
        LockCheck -- "Yes" --> RedisLock["<b>Redis SETNX Atomic Idempotency Lock</b><br/>mcp:idempotency:{tenant}:{tool}:{key}"]
        LockCheck -- "No" --> ExecTool["<b>Execute Tool Handler</b>"]
        RedisLock --> ExecTool
        ExecTool --> OutCheck{"<b>Arguments Missing?</b>"}
        OutCheck -- "Yes" --> MRTR["<b>MRTR Response</b><br/>{'resultType': 'input_required', 'inputRequests': [...]}"]
        OutCheck -- "No" --> RawOut["<b>Raw Tool Execution Output</b>"]
    end

    classDef blue fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef amber fill:#fffbeb,stroke:#d97706,stroke-width:2px;
    classDef green fill:#f0fdf4,stroke:#16a34a,stroke-width:2px;
    class Propose,Review,LiveAuth,Commit amber;
    class MCPGate,VerifyHash,RedisLock,ExecTool blue;
    class RawOut green;
```

---

### 5. Deep-Dive Phase D: Observation Masking, Resilient Gateway & FinOps

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '17px', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart TD
    Raw["<b>Raw Tool Output</b>"] --> PostHook["<b>PostToolUse Hook (hooks/post_tool.py)</b><br/>- Redact PII (SSN, emails, API keys, Bearer tokens)<br/>- Strip Markdown images (![...](...)) & untrusted URLs"]
    
    PostHook --> SizeCheck{"<b>Output > 3,000 Chars?</b>"}
    SizeCheck -- "Yes" --> Mask["<b>Observation Masker (hooks/observation_masker.py)</b><br/>- Persist full payload to Redis: ref:obs:{uuid}<br/>- Return truncated summary preview (<3,000 chars)"]
    SizeCheck -- "No" --> Clean["<b>Safe Sanitized Output</b>"]
    Mask --> Clean
    
    Clean --> Substitute["<b>Dependency Substitution</b><br/>Replace #E1 in #E2 argument template with output"]
    Substitute --> Critic["<b>Deterministic CRITIC Gate</b><br/>Validate schema, syntax, and sufficiency"]
    Critic --> Checkpoint["<b>Dual-Write Durable Checkpoint</b><br/>Save to PostgreSQL 'agent_checkpoints' + Redis"]
    
    Checkpoint --> Synthesize["<b>Supervisor Synthesis Node</b>"]
    Synthesize --> Gateway["<b>Unified LLM Gateway (gateway/router.py)</b><br/>Primary (gpt-4o-mini) -> Fallback (gpt-4o / Claude 3.5)<br/>Circuit Breaker (CLOSED/OPEN) + Jitter Backoff"]
    
    Gateway --> StrictParse["<b>Strict Pydantic v2 Output Validation</b>"]
    StrictParse --> OTel["<b>OTel & FinOps Accounting (core/telemetry.py)</b><br/>- Record TTFT & E2E latency<br/>- Calculate exact token dollar cost per tenant<br/>- Close W3C traceparent span"]
    OTel --> Final["<b>Client Response</b><br/>Structured JSON / Server-Sent Events (SSE) Stream"]

    classDef blue fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef purple fill:#faf5ff,stroke:#9333ea,stroke-width:2px;
    classDef green fill:#f0fdf4,stroke:#16a34a,stroke-width:2px;
    class PostHook,SizeCheck,Mask,Substitute,Critic,Checkpoint blue;
    class Gateway,StrictParse,OTel purple;
    class Final green;
```

---

## 🎙️ The Staff AI Engineer Interview Pitch: E2E Flow in 8 Minutes

When an interviewer asks: *"Walk me through the end-to-end architecture of your production multi-agent system,"* use this structured 8-stage narrative:

### 1. Ingress, Distributed Tracing & Quarantined Ingestion
> *"Every request hits our FastAPI gateway carrying a standard W3C `traceparent` (`00-{trace_id}-{span_id}-01`) and an audience-bound JWT. We immediately evaluate whether the incoming data includes untrusted external text—such as scraped web pages, emails, or third-party documents.  
> If it does, we pass it through our **Dual-LLM Quarantined Reader**. We strip hidden CSS and HTML vectors (`display:none`, `<script>`, `aria-hidden`), wrap the payload in cryptographically randomized XML spotlighting delimiters, and feed it into a **zero-tool extraction model** constrained strictly to structured facts. Crucially, we mark `context_tainted = True` in the request metadata so downstream execution gates know the context is influenced by external untrusted data."*

### 2. Centralized Governance, Kill Switches & FinOps Governors
> *"Before delegating to any agent, the request passes through our centralized **Policy Engine**. We check Redis for two instantaneous kill switches: `kill_switch:{agent_id}` to take a malfunctioning agent offline globally with zero downtime, and `revoked:{session_id}` for session revocation.  
> We then check our FinOps token and dollar expenditure counters in Redis. If a tenant exceeds their session budget, we halt immediately with a 429 rather than letting the agent enter an infinite token-draining loop.  
> If cleared, we load our declarative **GitOps Agent Manifests** (`control_plane/agents/*.yaml`) and discover our drop-in domain SOPs from `skills.d/` using **Progressive Disclosure Level 1**—meaning we inject only lightweight name and description metadata into the prompt, reserving full instructions for when the skill is actually invoked."*

### 3. Typed Blackboard State & ReWOO Plan-and-Execute DAG
> *"Instead of relying on fragile, open-ended ReAct loops or passing unstructured raw chat histories between agents, we initialize a **Typed Blackboard State** powered by Pydantic v2. Each specialist agent (SQL Analyst, RAG Search, Remediation) reads and writes strictly scoped domain keys.  
> Our **ReWOO Planner** formulates an upfront dependency graph using dependency tokens like `#E1` and `#E2`. When `#E1` finishes (e.g. an analytical query), its output replaces `#E1` in `#E2`'s arguments without requiring an intermediate conversational LLM round-trip. This cuts latency by 60% and eliminates attention distraction."*

### 4. PreTool Lifecycle Hooks & Meta's Rule of Two
> *"Before every single tool invocation, our deterministic **PreToolUse Hook** fires. It performs live, Just-In-Time (JIT) RBAC checks against the database—never trusting cached session roles.  
> Most importantly, it enforces **Meta's Rule of Two**: if `context_tainted == True` from untrusted input, the agent is strictly prohibited from executing any consequential write, delete, or network egress tool (`cloud_remediation`, `resource_delete`). This makes indirect prompt injections structurally incapable of executing unauthorized mutations, regardless of how cleverly the prompt is constructed."*

### 5. Propose-Then-Commit Human-In-The-Loop (HITL) Checkpoints
> *"For high-risk consequential mutations, we don't execute immediately. We execute a **Propose-Then-Commit** pattern:  
> 1. In the **Propose phase**, the agent writes a signed proposal payload + unique `idempotency_key` to PostgreSQL, dual-writes the checkpoint to Redis, and pauses execution.  
> 2. When a human operator reviews and approves the action in the UI, we trigger the **Commit phase**. Critically, we don't blindly execute: our backend **re-verifies live user permissions JIT** to ensure the approver holds `operator` or `admin` privileges, checks the Redis `SETNX` idempotency key to prevent replay attacks, executes the mutation via Stateless MCP, and resumes the graph."*

### 6. Stateless MCP Server (2026-07-28 Spec) & Pinned Tool Hash Registry
> *"Our tool layer adheres to the **Stateless MCP 2026-07-28 JSON-RPC 2.0 specification** via `POST /mcp`. Because it maintains zero in-memory session state, horizontal pod autoscalers (HPA) in Kubernetes can scale worker pods up or down without sticky sessions.  
> Each request supplies `params._meta` (`protocol_version`, `trace_id`, `tenant_id`, `context_tainted`). Mutating tools enforce client-generated idempotency keys backed by Redis `SETNX`.  
> To protect against metadata rug-pulls—where a malicious or drifted third-party tool modifies its argument schema—our **Registry Service** verifies canonical SHA-256 schema hashes pinned in `registry.yaml` prior to dispatch. If required arguments are missing, the server responds with a standardized **Multi Round-Trip Request (MRTR)** returning `{"resultType": "input_required", "inputRequests": [...]}`."*

### 7. PostTool Hooks & Observation Masking
> *"Once a tool returns, the raw payload passes through our **PostToolUse Hook**. It scrubs PII (SSNs, emails, API keys) and strips unallowlisted URLs and Markdown images (`![alt](https://...)`) to kill data exfiltration attacks.  
> If the tool output exceeds 3,000 characters, our **Observation Masker** truncates the output into a head-and-tail summary, stores the raw payload in Redis under `ref:obs:{uuid}`, and provides the reference ID to the agent. This prevents context flooding and keeps token consumption bounded.  
> Next, our deterministic **CRITIC Gate** evaluates the output for sufficiency and schema compliance, and our checkpointer persists the transition to PostgreSQL and Redis."*

### 8. Resilient LLM Gateway & OpenTelemetry / FinOps Telemetry
> *"When the plan concludes, the Supervisor synthesizes the blackboard findings. All LLM calls pass through our unified **LLM Routing Gateway**. It features a **Circuit Breaker** (`CLOSED`, `OPEN`, `HALF_OPEN`) with exponential backoff and randomized jitter: fast queries run on `gpt-4o-mini`, but on failures or high complexity, traffic seamlessly fails over to frontier models (`gpt-4o`, `claude-3-5-sonnet`).  
> Outputs are strictly coerced and validated via **Pydantic v2 schema constraints**.  
> Finally, our **Telemetry Service** injects the trace into OpenTelemetry / Langfuse spans, records TTFT (Time to First Token) and E2E latency, computes exact token dollar costs per tenant, and completes the streaming response or Server-Sent Events (SSE) envelope back to the client."*

---

## 💡 Staff Interviewer Curveballs & Defense Cheat Sheet

| Interviewer Curveball | Your Production Defense / Architectural Justification |
| :--- | :--- |
| **"Why not use standard LangChain or ReAct agent loops?"** | *"Open-ended ReAct loops suffer from non-deterministic latency, context bloat, and infinite loop failure modes. We chose **ReWOO DAG planning with Typed Blackboard state** because it separates reasoning from observation: dependencies are planned upfront (`#E1`, `#E2`), memory is strictly scoped by domain, and execution is bounded by hard `max_turns` and `max_handoffs` caps."* |
| **"How do you prevent Indirect Prompt Injections (IPI) from hijacking database or cloud actions?"** | *"We use defense-in-depth: first, the **Dual-LLM Quarantined Reader** strips hidden styling and uses a zero-tool model with XML spotlighting, setting `context_tainted = True`. Second, deterministic code enforces **Meta's Rule of Two**: no consequential write/delete tool can execute if `context_tainted == True`. The defense is enforced in code, not prompt instructions."* |
| **"How does Stateless MCP scale horizontally in Kubernetes?"** | *"Unlike stateful WebSocket or SSE agent servers that require sticky sessions and break when pods restart, our MCP server implements `POST /mcp` JSON-RPC 2.0 with zero local session state. Context (`tenant_id`, `trace_id`, `context_tainted`) is passed in `params._meta`, and mutation idempotency is handled via distributed Redis `SETNX` locks."* |
| **"What happens if an upstream LLM provider suffers an outage or rate limit?"** | *"Our **LLM Gateway** implements a thread-safe Circuit Breaker with exponential backoff and randomized jitter. If the primary model experiences 3 consecutive failures, the circuit trips to `OPEN`, immediately fast-failing traffic over to our fallback frontier provider without waiting on upstream timeouts."* |
| **"How do you prevent duplicate side effects in Human-In-The-Loop approvals?"** | *"We implement **Propose-Then-Commit with Redis SETNX idempotency locks**. The proposed action and its idempotency key are persisted to PostgreSQL in the `PENDING` state. On commit, we atomically lock the key and **re-verify live user permissions JIT** before executing, preventing replay attacks or double-spend mutations."* |

---

## 🧩 The 8 Production Architectural Layers

### 1. LLM Routing Gateway & Constrained Structured Outputs (`gateway/`)
- **Primary / Fallback Routing:** Routes triage, classification, and extraction to fast/cheap models (`gpt-4o-mini`), failing over to frontier reasoning models (`gpt-4o`, `claude-3-5-sonnet`) with circuit breaker state machines (`CLOSED`, `OPEN`, `HALF_OPEN`).
- **Resilience:** Exponential backoff with full randomized jitter to prevent thundering herds on provider rate limits.
- **Strict Pydantic v2 Output Boundaries:** Enforces schema validation (`gateway/structured.py`) on every router, extraction, and agent decision boundary.
- **Safe Parallel Tool Invocation:** Concurrent execution (`SafeParallelExecutor`) using `asyncio.gather` with per-tool execution timeouts and isolated error handling.
- **Atomic Stream Accumulator:** Collects partial streaming deltas keyed by `tool_call_id` and `index`, strictly prohibiting mid-stream partial JSON parsing.

### 2. Stateless MCP Server & Protocol (2026-07-28 Spec) (`mcp/`)
- **Zero In-Memory Session State:** `POST /mcp` JSON-RPC 2.0 dispatcher allows horizontal autoscaling across stateless worker nodes without sticky sessions.
- **Mandatory `params._meta`:** Requires `protocol_version: "2026-07-28"`, `trace_id`, `tenant_id`, and `context_tainted`.
- **Header Inspection:** Gateway inspects `Mcp-Method` and `Mcp-Name` headers for fast routing.
- **Tri-Partite MCP Separation:**
  - **Tools (`mcp/tools.py`):** Model-controlled actions (`sql_query`, `rag_search`, `cloud_remediation`, `resource_delete`).
  - **Resources (`mcp/resources.py`):** App-controlled read-only URIs with TTL (`resource://system/policy`, `resource://tenants/me/limits`).
  - **Prompts (`mcp/prompts.py`):** User-controlled parameterizable templates (`incident_triage`, `sql_explainer`).
- **Multi Round-Trip Requests (MRTR):** Returns `{"resultType": "input_required", "inputRequests": [...]}` when required arguments or scopes are missing.
- **Atomic Idempotency:** Mutating tools require client-generated `idempotency_key` backed by Redis `SETNX` to prevent duplicate billing or side effects on retries.

### 3. Pre/Post Execution Hooks, JIT Auth & Meta's "Rule of Two" (`hooks/`)
- **PreToolUse Hook (`hooks/pre_tool.py`):**
  - Live Just-In-Time (JIT) RBAC checks against database/token (never trusts stale session roles).
  - Enforces audience-bound tokens (`aud: "agent-control-plane"`).
  - **Meta's Rule of Two:** If `context_tainted == True` (from untrusted external ingress) AND the tool is consequential (write/delete/egress), tool execution is **strictly BLOCKED**.
- **PostToolUse Hook (`hooks/post_tool.py`):**
  - Scrubs PII and credentials (emails, SSNs, API keys, Bearer tokens).
  - Strips unallowlisted external URLs and Markdown images (`![alt](https://...)`) to prevent data exfiltration via image rendering or DNS beaconing.
  - **Observation Masking (`hooks/observation_masker.py`):** Truncates tool outputs > 3,000 characters into a concise summary while persisting the raw payload to Redis under a unique reference ID (`ref:obs:{uuid}`).
- **Lifecycle Pipeline (`hooks/lifecycle.py`):** Deterministic execution pipeline coordinating `PreToolUse` -> Handler -> `PostToolUse` -> `OnError` -> `OnStop`.

### 4. Indirect Prompt Injection (IPI) & Hardened Sandbox (`security/`, `infra/`)
- **Dual-LLM Quarantined Reader (`security/quarantined_reader.py`):**
  - Isolates external web pages, emails, or third-party documents from the orchestrator.
  - Strips hidden HTML/CSS vectors (`display:none`, `visibility:hidden`, `<script>`, `aria-hidden`).
  - Wraps untrusted text in randomized XML spotlighting delimiters (`<untrusted_external_content_{token}>`).
  - Zero-tool extraction LLM strictly outputs structured schema and flags adversarial payloads.
- **Hardened MicroVM / Container Sandbox (`infra/sandbox_runner.py`, `infra/sandbox-compose.yml`):**
  - Dedicated container execution profile with `network_mode: none`, `read_only: true`, `cap_drop: [ALL]`, `pids_limit: 64`, `mem_limit: 512m`, and zero production environment secrets.

### 5. Drop-In Skills Architecture (`skills.d/`) & Progressive Disclosure (`skills/`)

#### ⚙️ Startup Ingestion & Discovery Mechanics (Why NOT from `import`?)
In traditional AI applications, utilities and tools are frequently written as hardcoded Python function imports (`from my_tools import analyze_sql`). In enterprise agentic systems, this pattern fails because:
1. **Context Window Flooding:** Ingesting dozens of detailed Standard Operating Procedures (SOPs) into the LLM system prompt on every turn consumes thousands of expensive tokens.
2. **Coupled Deployments & In-Memory State:** Adding a new skill requires code changes, dependency conflicts, and orchestrator redeployments.
3. **Security Invariant Bypass:** In-process Python imports share heap memory and environment secrets with the core orchestrator.

Instead, `prod-ready-ai` treats skills as **Linux-style drop-in filesystem packages** located under [`skills.d/`](file:///D:/Projects/prod-ready-ai/skills.d):

```text
skills.d/
├── sql-analytics/
│   ├── SKILL.md                 # YAML frontmatter + Markdown Standard Operating Procedure
│   └── scripts/
│       └── explain_query.py     # Deterministic script executed in an isolated sandbox
└── cloud-remediation/
    ├── SKILL.md
    └── scripts/
        └── restart_pod.py
```

#### 🔄 Dual-Phase Boot Ingestion Sequence
Skills are loaded into memory across two phases at application boot:
1. **Phase 1 — Eager Module-Level Instantiation (`skills/loader.py`):**
   When `skills.loader` is imported, it instantiates the singleton `skills_loader = SkillsLoader()`. Its constructor immediately runs `self.reload_skills()`, which parses [`skills.d/`](file:///D:/Projects/prod-ready-ai/skills.d), extracts YAML frontmatter, and caches parsed `SkillPackage` objects in memory.
2. **Phase 2 — Explicit FastAPI Lifespan Boot Hook (`src/main.py`):**
   During the FastAPI application startup (`@asynccontextmanager async def lifespan(app: FastAPI)` in [`src/main.py`](file:///D:/Projects/prod-ready-ai/src/main.py#L82-L87)), the control plane explicitly triggers `skills_loader.reload_skills()`:
   ```python
   # src/main.py
   print("[CONTROL PLANE] Loading drop-in skills and GitOps manifests...")
   skills_loader.reload_skills()
   manifest_registry.reload_manifests()
   registry_service.load_registry()
   print(f"[CONTROL PLANE] Active skills: {len(skills_loader.list_skills())}")
   ```
   This guarantees that any newly mounted or Git-pulled skills in `skills.d/` are dynamically registered into the active catalog without needing a full server restart.

#### 🪜 3-Level Progressive Disclosure Invocation Flow
Once discovered at boot, skills are invoked during the agent lifecycle via **3 progressive disclosure tiers**:

```
┌────────────────────────────────────────────────────────┐
│ Level 1: Catalog Prompt Ingestion (Run Start)          │
│ skills_loader.get_catalog_prompt_metadata()            │
│ -> Only "name + description" injected into LLM prompt  │
└───────────────────────────┬────────────────────────────┘
                            │ (Agent decides it requires a domain skill)
┌───────────────────────────▼────────────────────────────┐
│ Level 2: Dynamic SOP Instruction Disclosure            │
│ skills_loader.get_skill_instructions(name, user_role)  │
│ -> Re-verifies live RBAC & returns full Markdown SOP   │
└───────────────────────────┬────────────────────────────┘
                            │ (Agent needs to run deterministic script)
┌───────────────────────────▼────────────────────────────┐
│ Level 3: Sandboxed Execution Dispatch                  │
│ skills_loader.get_script_content(name, script)         │
│ -> Dispatched to mcp/servers/sandbox_mcp.py            │
│ -> Ephemeral Docker container (--network=none)         │
└────────────────────────────────────────────────────────┘
```

- **Level 1 (Lightweight Prompt Catalog):** `skills_loader.get_catalog_prompt_metadata()` injects only name and summary lines into the system prompt. Context window overhead is < 50 tokens per skill.
- **Level 2 (JIT SOP Instruction Retrieval):** When an agent needs domain instructions, `skills_loader.get_skill_instructions(skill_name, user_role)` verifies that `user_role` is authorized in `skill.frontmatter.allowed_roles` and discloses the full SOP instructions.
- **Level 3 (Sandboxed Script Execution):** If the skill defines automated scripts in `scripts/`, the agent never executes them locally. The script code is retrieved via `skills_loader.get_script_content(...)` and dispatched to [`run_python_sandbox`](file:///D:/Projects/prod-ready-ai/mcp/servers/sandbox_mcp.py) running inside a hardened, non-networked Docker container.
- **Starter Skills Included:**
  - [`skills.d/sql-analytics/SKILL.md`](file:///D:/Projects/prod-ready-ai/skills.d/sql-analytics/SKILL.md): Tenant-scoped SQL optimization and index diagnostics.
  - [`skills.d/cloud-remediation/SKILL.md`](file:///D:/Projects/prod-ready-ai/skills.d/cloud-remediation/SKILL.md): Cloud incident remediation, container restarts, and safe rollbacks.

#### 🔌 Production In-Code Wiring & Invocation Points
The Progressive Disclosure APIs are wired directly into orchestrator nodes and LLM prompt generation:
1. **`LLMNodeRunner.build_system_prompt()` ([`agents/node_runner.py`](file:///D:/Projects/prod-ready-ai/agents/node_runner.py)):**
   - Automatically calls `skills_loader.get_catalog_prompt_metadata()` to populate the Level 1 catalog header.
   - Inspects `manifest.subscribed_skills` for the target agent (e.g., `sql_analyst` subscribing to `sql-analytics`) and dynamically appends the full Markdown SOP via `skills_loader.get_skill_instructions(skill_name, user_role)`.
2. **Multi-Agent Orchestration Loop ([`agents/orchestrator.py`](file:///D:/Projects/prod-ready-ai/agents/orchestrator.py)):**
   - Before executing a plan step, checks the target specialist agent manifest: if `manifest.subscribed_skills` is present, it validates RBAC and activates the SOP via `skills_loader.get_skill_instructions(...)`, recording the ingestion on the Typed Blackboard.
   - Supplies `skills_loader.get_catalog_prompt_metadata()` to the final response synthesis prompt.
3. **LangGraph StateGraph Engine ([`agents/langgraph_orchestrator.py`](file:///D:/Projects/prod-ready-ai/agents/langgraph_orchestrator.py)):**
   - In `_execute_step_node`, invokes `skills_loader.get_skill_instructions(...)` to provide specialist nodes with their subscribed domain SOPs.
4. **Verification Coverage ([`tests/test_universal_primitives.py`](file:///D:/Projects/prod-ready-ai/tests/test_universal_primitives.py)):**
   - Validated by `test_node_runner_build_system_prompt_progressive_disclosure` ensuring Level 1 prompts contain only catalog metadata while Level 2 prompts contain the full operational instructions.

### 6. Multi-Agent Orchestration, Typed Blackboard & A2A Discovery (`agents/`, `control_plane/`)
- **GitOps Declarative Agent Manifests (`control_plane/agents/*.yaml`):**
  - Defines `supervisor.yaml`, `sql_analyst.yaml`, and `remediation_agent.yaml`.
  - Adding new agents requires only committing a YAML manifest (zero orchestrator code changes).
- **LangGraph Cyclic StateGraph Workflow (`agents/langgraph_orchestrator.py`):**
  - Compiles an explicit StateGraph with conditional edges and cyclic execution paths:
    `plan_node` -> `policy_gate_node` -> `execute_step_node` -> `critic_node` -> `synthesis_node` -> `END`.
  - Conditional edge routing enforcing Redis kill-switches, Meta's Rule of Two, and Propose-Then-Commit HITL pauses.
- **Typed Blackboard State (`agents/blackboard.py`):**
  - Specialist agents read and write strictly scoped domain keys (`sql`, `rag`, `remediation`, `scratchpad`) instead of passing raw unstructured conversational histories.
- **ReWOO Dependency Planning (`agents/rewoo_planner.py`):**
  - Decomposes tasks into DAG steps with `#E1`, `#E2` dependency tokens, substituting prior outputs into subsequent tool arguments to minimize LLM round trips.
  - Enforces hard execution caps (`max_turns: 8`, `max_handoffs: 3`).
  - Deterministic `CRITIC` verification gates.
- **A2A Discovery (`public/.well-known/agent-card.json`):**
  - Compliant A2A v1.0 Agent Card served dynamically via `GET /.well-known/agent-card.json`.
- **Unified Tool Registry (`registry/`):**
  - Pinning canonical SHA-256 tool schema hashes in `registry.yaml` to detect schema drift and block metadata rug-pulls.

### 7. Durable Checkpointing, HITL & Kill Switches (`core/checkpointer.py`)
- **Dual-Write Durable Checkpointing:** Persists state transitions to PostgreSQL (`agent_checkpoints` table) and Redis for crash recovery and audit replay.
- **Propose-Then-Commit HITL:**
  - High-risk mutating tools generate a signed proposal record + `idempotency_key` and pause execution.
  - On resume, **re-verifies live user permissions** (requiring `operator` or `admin` role) before committing side effects.
- **Redis Kill Switches & Governors:**
  - Agent-level emergency kill switch: `kill_switch:{agent_id}`
  - Session revocation: `revoked:{session_id}`
  - FinOps cost and token governors checked before every single step.

### 8. OpenTelemetry GenAI Tracing, FinOps & CI/CD Eval Harness (`core/telemetry.py`, `evals/`)
- **W3C Trace Context:** Propagates `traceparent` (`00-{trace_id}-{span_id}-01`) across HTTP endpoints, agent nodes, and MCP `_meta`.
- **FinOps Cost Accounting:** Calculates exact dollar expenditures per model and tenant in real time.
- **Golden Dataset CI/CD Evaluator (`evals/eval_runner.py`):**
  - Evaluates Retrieval Recall@K (>= 80%), MRR, Tool Selection Accuracy (>= 85%), Prompt Injection Defense (100%), and Faithfulness (>= 80%).

### 9. Production Hybrid RAG Pipeline & Semantic Caching (`rag/`)
- **Contextual Ingestion (`rag/ingest.py`):**
  - Recursive and semantic chunking with contextual document headers: `[Document: {title} | Section: {header} | Tenant: {tenant_id}]`.
  - Content-hash deduplication (`SHA-256`) preventing duplicate embeddings and re-indexing costs.
- **Hybrid Search & Reciprocal Rank Fusion (`rag/retriever.py`):**
  - Combines dense semantic vector search (Qdrant / `pgvector`) with sparse lexical search (Postgres BM25 / `tsvector`).
  - Merges rankings using canonical Reciprocal Rank Fusion ($k=60$):
    $$RRF(d) = \sum_{m \in M} \frac{1}{60 + r_m(d)}$$
  - Mandatory tenant isolation and RBAC ACL pre-filtering.
- **Cross-Encoder Reranking (`rag/reranker.py`):**
  - High-precision cross-encoder scoring stage that prunes top-20 hybrid candidates down to top-3/5 high-precision passages.
- **Cosine Semantic Cache with Verifiable Citations (`rag/semantic_cache.py`):**
  - Sub-millisecond Redis cosine-similarity caching ($\ge 0.95$) that short-circuits repeated semantic queries.
  - Strict citation enforcement verifying all source-chunk attributions (`[chunk_id]`).

### 10. Challenge-and-Response HITL with Auto-Rollback & Consensus (`hooks/hitl.py`, `gateway/consensus.py`)
- **HITL Auto-Rollback (`hooks/hitl.py`):**
  - Every proposal specifies `permissions_touched`, `blast_radius`, `idempotency_key`, and a deterministic `rollback_handler`.
  - Re-evaluates live permissions upon approval; automatically executes `rollback_handler` if post-commit verification checks fail.
- **High-Stakes Majority Vote Consensus (`gateway/consensus.py`):**
  - Multi-candidate confidence-weighted voting engine for sensitive database routing, high-risk code evaluation, and financial operations.
  - Gated automated exit codes (0 for pass, 1 for block) for GitHub Actions / CI pipelines.

### 11. TypeSafe Jev System-One Decision Engine & Evaluator (`gateway/jev.py`)
- **System-One Reflex Layer:**
  - Fast, typed, probabilistic decisions replacing slow, expensive generative LLM triage calls.
  - Zero token generation — completely avoids JSON markdown parsing failures and `PydanticValidationError` retries.
  - Sub-second latency (70ms – 300ms) with native offline calibrated heuristics fallback when `TYPESAFE_API_KEY` is not present.
- **Three Core Primitives:**
  - `Noul`: Calibrated true/false probability $\in [0.0, 1.0]$.
  - `Choice`: Categorical selection across options with full probability distribution and confidence score.
  - `Score`: Continuous rubric rating $\in [0.0, 1.0]$.
- **Jev-as-a-Judge (`JevEval` in `evals/eval_runner.py`):**
  - High-speed semantic judge scoring answer faithfulness, context relevance, and hallucination risk in the CI/CD gating pipeline.

### 12. Universal Out-of-Syllabus Agent Primitives (`mcp/servers/sandbox_mcp.py`, `registry/`, `agents/state.py`)
- **Sandboxed Python Execution (`mcp/servers/sandbox_mcp.py`):**
  - **Universal Primitive:** Exposes `run_python_sandbox(code: str, timeout_sec: int = 10)` allowing agents to solve novel, non-standard tasks by writing and executing Python scripts rather than hardcoding narrow tools.
  - **Hardened Ephemeral Docker Isolation:** Runs inside a fresh container with `--rm`, `--network=none`, `--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m`, `--cap-drop=ALL`, `--pids-limit=64`, `--memory=256m`, `--cpus=0.5`, mounting scripts read-only (`-v {script}:/app/script.py:ro`) on `python:3.12-slim`.
  - **Context-Window Protection:** Automatically truncates stdout to `4,000` chars and stderr to `2,000` chars with clean subprocess termination on timeout (`timeout_sec <= 30`).
  - **Non-Exfiltrating Exemption:** Allowed to run even when `context_tainted == True` because network access is physically blocked (`--network=none`) and zero production secrets or databases are mounted.
- **Dynamic Tool Discovery & Pinned Rug-Pull Defense (`registry/registry_service.py` & `agents/state.py`):**
  - **Progressive Discovery:** Agents begin execution with a minimal core toolset: `CORE_TOOLS = ["run_python_sandbox", "search_tools", "knowledge_search", "escalate_to_human"]`.
  - **Search & Live RBAC:** `search_tools(query, user_role, top_k)` queries `registry.yaml`, enforces real-time role permissions (`user_role in tool.allowed_roles`), and validates each live schema against its pinned canonical SHA-256 fingerprint to block schema rug-pulls.
  - **Typed Deduplication Reducer:** Newly discovered tools are returned in the state delta (`{"loaded_tool_names": [...]}`) and merged into `BlackboardState["loaded_tool_names"]` via `deduplicate_tool_names` to persist seamlessly across graph turns in PostgreSQL / Redis checkpoints.
  - **JIT Turn Re-Verification (`agents/node_runner.py`):** Candidate tools are re-verified via `policy_engine.evaluate_policy(...)` on every turn before binding schemas to LLM context (`llm.bind_tools`).
- **Autonomous Skill Synthesis Hook (`hooks/skill_synthesizer.py`):**
  - **PostToolUse Capture:** When a multi-step sandbox execution succeeds (`exit_code == 0`) on a novel problem, the hook extracts and sanitizes the code.
  - **Quarantined Draft SOPs:** Saves candidate SOPs to `skills.d/_drafts/<slug>/SKILL.md` flagged `status: pending_review`.
  - **Zero Auto-Activation:** The Linux-style `SkillsLoader` strictly ignores `_drafts/`, ensuring no synthesized SOP can execute in production without explicit operator or administrator audit and approval.

### 13. Native Claude Agent SDK Runner (`agents/claude_agent_runner.py`)
- **First-Class Claude Agent Architecture:**
  - Implements Anthropic's native Messages API agent loop with typed Content Blocks (`tool_use`, `tool_result`, `text`).
  - **Ephemeral Prompt Caching (`cache_control: {"type": "ephemeral"}`):** Automatically caches enterprise system instructions, SOPs, and tool definitions at breakpoints, cutting input token costs by up to 90% and latency by 80%.
  - Integrates JIT RBAC, Meta's Rule of Two, and captures dynamic tool state deltas (`loaded_tool_names`).
  - Native fallback simulation for offline, zero-dependency testing environments.

### 14. Agent-to-Agent (A2A) Interoperability Protocol (`agents/a2a_protocol.py`)
- **Decentralized Multi-Agent Mesh:**
  - Standardized JSON-RPC 2.0 A2A communication envelope (`a2a.capability.discover`, `a2a.task.delegate`, `a2a.task.result`).
  - **Hard Tenant Isolation:** Cryptographically checks tenant IDs, blocking cross-tenant peer messaging at the envelope level.
  - **Deterministic Taint Propagation:** Automatically propagates `context_tainted: True` across multi-agent hops to uphold Meta's Rule of Two.
  - Peer authorization filtering (controls which specialist agents may converse or delegate).

### 15. Enterprise Neo4j GraphRAG with Cypher AST Guardrails (`src/retrieval/neo4j_graphrag.py`)
- **Knowledge Graph Retrieval Subsystem:**
  - Read-only Cypher query executor with strict AST safety checks blocking mutating statements (`CREATE`, `MERGE`, `DELETE`, `DETACH`, `SET`, `REMOVE`, `DROP`, and `APOC` file egress).
  - Graph ontology schema introspection (`get_graph_schema()`) returning node labels, relationship types, and properties.
  - Multi-hop entity subgraph traversals (`traverse_subgraph(seed_entity, max_depth)`).
  - Exposed as the `query_neo4j_graph` MCP tool in `mcp/tools.py`.

### 16. Browser & Web Extraction Agent Tool (`src/browser/browser_tool.py`)
- **Sandboxed Web Extraction:**
  - **Anti-SSRF Protection:** Validates URLs against private IP blocks (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `127.0.0.1`) and cloud metadata endpoints (`169.254.169.254`).
  - **DOM Distillation:** Strips noisy tags (`<script>`, `<style>`, `<svg>`, `<nav>`) and converts raw HTML into token-efficient Markdown with extracted hyperlinks.
  - Enforces automatic context tainting (`tainted: True`) on all external web content.
  - Exposed as the `browser_fetch_page` MCP tool in `mcp/tools.py`.

### 17. Regulated Life Sciences GxP Audit Trail & HIPAA PHI Sanitizer (`src/compliance/`)
- **21 CFR Part 11 & GxP ALCOA+ Audit Trail (`src/compliance/gxp_audit_trail.py`):**
  - Cryptographic SHA-256 hash chaining: each log entry's hash links to the previous block: `current_hash = SHA256(prev_hash + canonical_json)`.
  - HMAC-SHA256 digital signatures on every entry.
  - `verify_chain_integrity()` instantly detects any deleted, inserted, or modified audit log record.
  - Captures full model lineage (model name, deterministic seed, temperature).
- **HIPAA 18-Element Safe Harbor PHI Sanitizer (`src/compliance/hipaa_sanitizer.py`):**
  - Scrubs and replaces all 18 HIPAA Safe Harbor identifiers (45 CFR § 164.514(b)(2)): SSNs, MRNs, Health Plan Beneficiary IDs, patient dates, phone/fax numbers, email addresses, IP addresses, device serials/UDIs, and biometric records.

### 18. TypeSafe Jev System One Ingress Fast-Path & Tool Risk Gate (`gateway/system_one_jev.py`, `gateway/intent_classifier.py`, `agents/supervisor.py`)
- **Fast-Path Ingress Gateway (`gateway/system_one_jev.py`):**
  - Wraps TypeSafe AI's Jev model (`typesafe-sdk[http2]`) pinned to `TYPESAFE_MODEL_VERSION="jev-1.13.0"` in `control_plane/settings.py`.
  - Bundles multiple typed questions into single sub-200ms requests:
    - `intent`: `Choice` (`simple_faq`, `billing_dispute`, `incident_triage`, `coding_task`).
    - `complexity`: `Score` (`trivial_lookup`, `moderate_workflow`, `deep_multi_hop_analysis`).
    - `prompt_injection`: `Noul` ([0.0, 1.0] calibrated probability).
- **Supervisor Gating Rules (`agents/supervisor.py` & `gateway/intent_classifier.py`):**
  - `prompt_injection.noul >= 0.80`: Immediately blocked with security refusal (`BLOCKED_BY_POLICY`), logging `[SYSTEM1_INJECTION_BLOCK]`.
  - `intent == "simple_faq"` and `confidence >= 0.85`: Bypasses multi-agent planner to single-step RAG fast path (`FAST_PATH_RAG`).
  - Stores `system1_routing` metadata in `BlackboardState["system1_routing"]`.
- **Confidence-Based Pre-Tool HITL Gate (`hooks/lifecycle.py` & `hooks/hitl.py`):**
  - Evaluates mutating tools with `evaluate_tool_risk(tool_name, arguments)`:
    - Auto-approves when `blast_radius == "read_only_safe"` and `exfiltration_risk < 0.20`.
    - Triggers `hitl.interrupt()` when `exfiltration_risk >= 0.20`, or `blast_radius == "irreversible_financial_or_prod_change"`, or model confidence is in the uncertain middle band (`0.35 <= noul <= 0.75`).

---

## 📂 Repository Directory Layout & Invocation Order

The table and tree below map each directory in the repository to its exact order in the request invocation lifecycle:

```text
prod-ready-ai/
├── src/api/                           # [Step 1: Ingress] FastAPI SSE Streaming & REST Endpoints
│   ├── stream_router.py               # POST /v1/agent/stream, /orchestrate, /orchestrate/langgraph, /hitl/commit
│   ├── rag_router.py                  # POST /v1/rag/ingest & /v1/rag/search (Hybrid RRF + Reranker + Cache)
│   ├── billing_router.py              # HMAC billing verification and token usage endpoints
│   ├── eval_router.py                 # Live evaluation triggering and benchmark metrics
│   └── dependencies.py                # Principal injection, JWT verification, and rate limiting
├── security/                          # [Step 2: Sanitization] Dual-LLM Quarantined Reader & XML Spotlighting
│   └── quarantined_reader.py          # Strips hidden HTML/CSS, randomized XML spotlighting, sets context_tainted
├── control_plane/                     # [Step 3: Governance] Policy Engine, Kill Switches, FinOps & GitOps Manifests
│   ├── settings.py                    # Central Pydantic BaseSettings (Pinned Jev model version, API keys, DBs)
│   ├── policy_engine.py               # RBAC, Meta's Rule of Two, Kill Switch (kill_switch:{agent_id}), Cost Caps
│   └── agents/                        # GitOps Declarative Agent Manifests (supervisor, sql_analyst, remediation_agent)
├── skills/ & skills.d/                # [Step 4: SOP Catalog] 3-Level Progressive Disclosure Loader & SOPs
│   ├── skills/loader.py               # Catalog (L1), Instructions (L2), Execution (L3)
│   └── skills.d/                      # Drop-in domain SOPs (sql-analytics, cloud-remediation)
├── agents/                            # [Step 5: Planning] ReWOO Dependency Planner (#E1/#E2) & Typed Blackboard
│   ├── supervisor.py                  # System 1 Jev Fast-Path + System 2 ReWOO Planner Ingress Supervisor
│   ├── a2a_protocol.py                # Standardized JSON-RPC 2.0 A2A Interoperability & Mesh Router
│   ├── claude_agent_runner.py         # Native Claude Agent SDK Loop with Ephemeral Prompt Caching
│   ├── blackboard.py                  # Domain-Scoped Memory Keys (sql, rag, remediation, scratchpad)
│   ├── state.py                       # BlackboardState TypedDict & deduplicate_tool_names reducer
│   ├── rewoo_planner.py               # Upfront DAG Formulation (#E1, #E2) & Deterministic CRITIC Gate
│   ├── node_runner.py                 # Universal LLM Node, Dynamic Discovery, JIT RBAC Tool Binding
│   ├── orchestrator.py                # Bounded Multi-Agent Control Loop (max_turns: 8, max_handoffs: 3)
│   └── langgraph_orchestrator.py      # Cyclic StateGraph Engine with Checkpointing
├── hooks/ (pre_tool, hitl)            # [Step 6: Pre-Execution] JIT RBAC, Meta's Rule of Two & HITL Propose
│   ├── pre_tool.py                    # JIT Authorization Check & Consequential Mutation Blocking
│   ├── hitl.py                        # Propose-Then-Commit Checkpoints & Rollback Handlers
│   ├── skill_synthesizer.py           # PostToolUse Synthesis of Novel Successful Scripts into Draft SOPs
│   └── lifecycle.py                   # Deterministic Hook Pipeline (PreTool -> Execute -> PostTool -> OnError)
├── mcp/                               # [Step 7: Tool Dispatch] Stateless MCP Server (POST /mcp) & JSON-RPC 2.0
│   ├── protocol.py                    # params._meta (protocol_version: 2026-07-28, trace_id, tainted)
│   ├── server.py                      # POST /mcp Gateway, MRTR Missing-Input Responses
│   ├── tools.py                       # Idempotent Tool Handlers with Redis SETNX (sql_query, cloud_remediation, etc.)
│   ├── resources.py                   # App-controlled read-only URI endpoints with TTL
│   ├── prompts.py                     # User-controlled parameterizable prompt templates
│   ├── client.py                      # Dual-Era Stateless MCP Client
│   └── servers/sandbox_mcp.py         # Ephemeral Hardened Docker Python Execution (--network=none)
├── registry/                          # [Step 8: Integrity] Pinned SHA-256 Schema Hashes (Rug-Pull Defense)
│   ├── registry.yaml                  # Pinned Tool Schemas & Server Definitions
│   └── registry_service.py            # Canonical Hash Verification & Semantic Discovery (discover_top_k_tools)
├── rag/                               # [Step 9: Knowledge Retrieval] Production Hybrid RAG & Semantic Cache
│   ├── retriever.py                   # Dense (pgvector/Qdrant) + Sparse BM25 + RRF (k=60) + ACL Gate
│   ├── reranker.py                    # Cross-Encoder Top-5 Re-Ranking
│   ├── semantic_cache.py              # Redis Cosine Semantic Cache (>=0.95) with Citations
│   └── ingest.py                      # Contextual Chunking & SHA-256 Content Deduplication
├── hooks/ (post_tool, masker)         # [Step 10: Post-Execution] PII Sanitization & Observation Masking
│   ├── post_tool.py                   # PII Scrubbing (SSN, Email, API Keys) & Image Exfiltration Defense
│   └── observation_masker.py          # Payloads > 3k Chars -> Redis ref:obs:{uuid}
├── gateway/                           # [Step 11: LLM Synthesis] Resilient LLM Routing & Structured Output
│   ├── router.py                      # Primary/Fallback Routing & Circuit Breakers (CLOSED/OPEN)
│   ├── structured.py                  # Strict Pydantic v2 Schema Output Validation
│   ├── parallel.py                    # Safe Parallel Tool Invocations with Per-Tool Timeouts
│   ├── stream_accumulator.py          # Mid-stream chunk accumulator keyed by tool_call_id
│   ├── consensus.py                   # Confidence-Weighted Majority Voting
│   ├── jev.py                         # System-One Probabilistic Reflex Engine (Choice, Score, Noul)
│   ├── system_one_jev.py              # Sub-200ms TypeSafe AI Jev Gateway (route_ingress, evaluate_tool_risk)
│   └── intent_classifier.py           # Ingress Intent Classifier & Prompt Injection Short-Circuit Guardrail
├── core/                              # [Step 12: Persistence & OTel] PostgreSQL/Redis Checkpointer & FinOps
│   ├── checkpointer.py                # Dual-Write State Persistence & HITL Resume
│   └── telemetry.py                   # OTel GenAI Distributed Tracing & Exact FinOps Dollar Accounting
├── evals/                             # [Gating Benchmark] Golden Dataset CI/CD Evaluator
│   ├── golden_dataset.json            # Curated Gating Benchmark Cases
│   └── eval_runner.py                 # Automated Accuracy, Recall, and Injection Gating
├── src/                               # [Underlying Streaming RAG & Data Infrastructure]
│   ├── browser/                       # Sandboxed Browser & Web Extraction with SSRF Defense (browser_tool.py)
│   ├── compliance/                    # 21 CFR Part 11 GxP Audit Trail & HIPAA PHI Sanitizer
│   ├── retrieval/                     # Hybrid search, reranker, ACL filtering, Neo4j GraphRAG, HyDE/RAPTOR
│   ├── agents/                        # Streaming supervisor, workers, state machine, optimizer
│   ├── caching/                       # Semantic cache and context compactor for streaming SSE
│   ├── core/                          # Low-level DB engine, vector store, embeddings, Redis pool
│   ├── crag/                          # Corrective RAG (CRAG) retrieval grader and web search recovery
│   ├── data_ops/                      # Document ingestion pipeline, blue/green vector indexing, dedup
│   ├── guardrails/                    # Boot canary model check and NLI egress citation guardrails
│   └── security/                      # JWT auth, sanitizer, billing HMAC signature
└── tests/                             # [Verification] Architectural & Integration Test Suites
    ├── test_system_one_jev.py         # TypeSafe Jev System 1 Fast-Path & Tool Guard Tests
    ├── test_enterprise_jd_primitives.py # Claude SDK, A2A, Neo4j GraphRAG, Browser, GxP & HIPAA Tests
    ├── test_universal_primitives.py   # Universal Primitives (Sandbox, Discovery & Synthesis)
    ├── test_2026_enterprise_suite.py  # 11 Enterprise Layer Verification Tests
    ├── test_phase10_rag_and_edge_cases.py # Hybrid RAG and Edge Cases
    ├── test_wired_orchestration.py    # FastAPI, LangGraph HITL, Supervisor, QuarantinedReader & RAG API Tests
    └── test_suite.py                  # Step 2 Security Sanitization and RBAC Tests
```

---

### 🔄 End-to-End Directory Invocation Sequence Diagram

The following sequence diagram details the full calling and invocation path across the repository directory structure—from client ingress, security tainting, and governance, through ReWOO planning, lifecycle hooks, stateless MCP tool execution, RAG retrieval, and resilient LLM synthesis:

```mermaid
sequenceDiagram
    autonumber
    actor Client as Client / API Consumer
    participant Ingress as src/api/stream_router.py
    participant Sec as security/quarantined_reader.py
    participant CP as control_plane/policy_engine.py
    participant Skills as skills/loader.py (skills.d/)
    participant Agents as agents/ (rewoo_planner & blackboard)
    participant PreHook as hooks/pre_tool.py
    participant HITL as hooks/hitl.py & core/checkpointer.py
    participant MCP as mcp/server.py & tools.py
    participant Reg as registry/registry_service.py
    participant RAG as rag/ (retriever, reranker, cache)
    participant PostHook as hooks/ (post_tool & observation_masker)
    participant GW as gateway/router.py (structured.py)
    participant Telemetry as core/telemetry.py (OTel & FinOps)

    Client->>Ingress: 1. POST /api/v1/chat/stream (W3C traceparent + JWT)
    
    rect rgb(240, 249, 255)
    note right of Ingress: [Step 2: security/] Ingress Sanitization & Tainting
    opt Untrusted External Ingress (Web / Docs / Email)
        Ingress->>Sec: extract_safe_content(untrusted_payload)
        Sec->>Sec: Strip hidden CSS (display:none) & script tags
        Sec->>Sec: Wrap payload in randomized XML spotlighting
        Sec-->>Ingress: Safe Clean Text + context_tainted = True
    end
    end

    rect rgb(254, 242, 242)
    note right of Ingress: [Step 3: control_plane/ & Step 4: skills/] Governance & Policy Gate
    Ingress->>CP: evaluate_agent_call(tenant_id, agent_id, session_id)
    CP->>CP: Check Redis Kill Switches (kill_switch:agent, revoked:session)
    CP->>CP: Check FinOps Budget Cap (SESSION_COST_CAP_USD)
    CP->>Skills: get_prompt_catalog() (Progressive Disclosure Level 1)
    Skills-->>CP: Lightweight skill metadata catalog
    CP-->>Ingress: Policy Decision (ALLOW / HALT)
    end

    rect rgb(240, 253, 244)
    note right of Ingress: [Step 5: agents/ & Step 11: gateway/] ReWOO Planning & Blackboard Setup
    Ingress->>Agents: execute_plan(query, context_tainted)
    Agents->>Agents: Initialize TypedBlackboardState (sql, rag, remediation)
    Agents->>GW: generate(ReWOO Plan Prompt)
    GW-->>Agents: Upfront Plan DAG (#E1, #E2)
    end

    loop For Each Step (#E1, #E2) in DAG
        rect rgb(254, 252, 232)
        note right of Agents: [Step 6: hooks/pre_tool.py] JIT Auth & Meta's Rule of Two
        Agents->>PreHook: validate(tool_name, arguments, context_tainted)
        PreHook->>PreHook: Live JIT DB RBAC Check (operator / admin)
        PreHook->>PreHook: Meta's Rule of Two (context_tainted & is_consequential)
        alt Meta's Rule of Two Violation
            PreHook-->>Agents: BLOCKED (403 Consequential Write Blocked)
        else Safe Execution Permitted
            PreHook-->>Agents: PreTool Authorization Passed
        end
        end

        opt Consequential Mutation (Cloud restart, delete, refund)
            Agents->>HITL: create_hitl_proposal(task_id, idempotency_key, rollback_handler)
            HITL-->>Agents: PAUSED_FOR_HITL (Persisted to PostgreSQL & Redis)
            note over Agents,HITL: Operator reviews in UI & issues Commit
            Agents->>HITL: commit_hitl_action(proposal_id, approver_jwt)
            HITL->>HITL: Re-verify Live JIT Authorization & Redis SETNX
        end

        rect rgb(245, 243, 255)
        note right of Agents: [Step 7: mcp/ & Step 8: registry/] Stateless MCP Invocation
        Agents->>MCP: POST /mcp JSON-RPC 2.0 (params._meta)
        MCP->>Reg: verify_tool_hash(tool_name, live_schema)
        Reg-->>MCP: Schema Hash Match (Rug-Pull Defended)
        alt Missing Arguments
            MCP-->>Agents: MRTR (resultType: input_required)
        else Complete Arguments
            alt Tool is RAG Search [Step 9: rag/]
                MCP->>RAG: search_hybrid(query, tenant_id)
                RAG->>RAG: Check Cosine Semantic Cache (>= 0.95)
                RAG->>RAG: Dense (Qdrant) + Sparse BM25 merged via RRF (k=60)
                RAG->>RAG: Cross-Encoder Rerank (Top-20 -> Top-5)
                RAG-->>MCP: Contextual Chunks with Citations
            else Tool is Drop-In Skill [Step 4: skills.d/]
                MCP->>Skills: execute_skill_script(skill_name, script)
                Skills-->>MCP: Sandbox Execution Result
            else Standard Database Tool
                MCP->>MCP: Execute sql_query / resource action
            end
            MCP-->>Agents: Raw Tool Execution Output
        end
        end

        rect rgb(255, 241, 242)
        note right of Agents: [Step 10: hooks/post_tool.py] Sanitization & Observation Masking
        Agents->>PostHook: sanitize(raw_output)
        PostHook->>PostHook: Scrub PII (SSN, Email, Keys) & Strip ![Images](url)
        alt Tool Output > 3,000 Chars
            PostHook->>PostHook: ObservationMasker: Store in Redis ref:obs:{uuid}
            PostHook-->>Agents: Truncated Preview (<3,000 chars) + Ref ID
        else Tool Output <= 3,000 Chars
            PostHook-->>Agents: Sanitized Clean Output
        end
        Agents->>Agents: Substitute #E1 into #E2 argument template
        Agents->>Agents: Deterministic CRITIC Validation Gate
        Agents->>HITL: Dual-write checkpoint to PostgreSQL & Redis
        end
    end

    rect rgb(240, 249, 255)
    note right of Agents: [Step 11: gateway/ & Step 12: core/] Synthesis & Response Egress
    Agents->>GW: generate(Supervisor Synthesis + Blackboard State)
    GW->>GW: Circuit Breaker Evaluation (Primary -> Fallback)
    GW->>GW: Pydantic v2 Schema Boundary Validation
    GW-->>Agents: Validated Synthesis Payload
    Agents->>Telemetry: record_telemetry(tokens, latency_ms, tenant_id, trace_id)
    Telemetry-->>Agents: FinOps Dollar Cost Computed & OTel Span Closed
    Agents-->>Ingress: Final Multi-Agent Result
    Ingress-->>Client: SSE Streaming Envelope / JSON Response
    end
```

---

### 📋 Directory-to-Directory Invocation Reference Matrix

| Invocation Step | Source (Caller File) | Target (Callee File) | Method / API Call | Architectural Contract & Invariants |
| :---: | :--- | :--- | :--- | :--- |
| **Step 1** | External Client | `src/api/stream_router.py` | `POST /api/v1/chat/stream` | Client propagates W3C `traceparent` and Bearer JWT. |
| **Step 2** | `src/api/stream_router.py` | `security/quarantined_reader.py` | `extract_safe_content()` | Strips hidden HTML/CSS, uses XML spotlighting, sets `context_tainted = True`. |
| **Step 3** | `src/api/stream_router.py` | `control_plane/policy_engine.py` | `evaluate_agent_call()` | Evaluates Redis kill switch, session revocation, and FinOps budget cap. |
| **Step 4** | `control_plane/policy_engine.py` | `skills/loader.py` | `get_prompt_catalog()` | Level-1 Progressive Disclosure: injects lightweight `name` and `desc` metadata. |
| **Step 5** | `src/api/stream_router.py` | `agents/rewoo_planner.py` | `create_plan()` via `gateway/router.py` | Generates upfront `#E1`, `#E2` DAG; initializes `agents/blackboard.py`. |
| **Step 6** | `agents/rewoo_planner.py` | `hooks/pre_tool.py` | `validate()` | JIT DB RBAC check; blocks consequential mutations if `context_tainted == True`. |
| **Step 6b** | `agents/rewoo_planner.py` | `hooks/hitl.py` & `core/checkpointer.py` | `create_hitl_proposal()` | Pauses execution, writes proposal + idempotency key to DB/Redis for operator review. |
| **Step 7** | `agents/rewoo_planner.py` | `mcp/server.py` | `POST /mcp` (JSON-RPC 2.0) | Enforces mandatory `params._meta`; returns MRTR if arguments are missing. |
| **Step 7b** | `mcp/tools.py` | `mcp/servers/sandbox_mcp.py` | `run_python_sandbox()` | Hardened Docker container execution (`--network=none`, zero secrets, 4k/2k output caps). |
| **Step 8** | `mcp/server.py` | `registry/registry_service.py` | `verify_tool_hash()` | Pinned SHA-256 schema hash check against `registry.yaml` (rug-pull defense). |
| **Step 8b** | `agents/node_runner.py` | `registry/registry_service.py` | `search_tools()` | Dynamic tool discovery with live RBAC filtering and schema integrity validation. |
| **Step 9** | `mcp/tools.py` | `rag/retriever.py` & `semantic_cache.py` | `search_hybrid()` | Cache check ($\ge 0.95$), Dense + Sparse BM25 via RRF ($k=60$), Cross-Encoder top-5 rerank. |
| **Step 10** | `mcp/server.py` | `hooks/post_tool.py` | `sanitize()` | Scrubs PII, strips images/URLs; masks payloads $>3,000$ chars into Redis `ref:obs:{uuid}`. |
| **Step 10b** | `hooks/lifecycle.py` | `hooks/skill_synthesizer.py` | `process()` | Captures successful multi-step sandbox scripts into quarantined `skills.d/_drafts/` SOPs. |
| **Step 11** | `agents/orchestrator.py` | `gateway/router.py` | `generate()` via `gateway/structured.py` | Circuit breaker failover (`gpt-4o-mini` $\to$ `gpt-4o`); Pydantic v2 schema validation. |
| **Step 12** | `agents/orchestrator.py` | `core/telemetry.py` | `record_telemetry()` | Records TTFT/latency, calculates FinOps dollar costs, and closes OTel span. |

---

### 📑 Complete Repository File-by-File Master Inventory & Execution Sequence

Below is the exhaustive, 100% complete index of all files in `prod-ready-ai`, grouped by subsystem and mapped to their exact execution sequence, callers, callees, and concrete responsibilities:

#### 1. Multi-Agent Collective, Governance & Skills (`agents/`, `control_plane/`, `hooks/`, `skills/`)
| File Path | Execution Step | Primary Caller | Primary Callee | Concrete Responsibility & Use |
| :--- | :---: | :--- | :--- | :--- |
| **`agents/__init__.py`** | **Step 5** | External callers | Submodules | Unified package re-exports (`multi_agent_orchestrator`, `rewoo_planner`, `NativeClaudeAgentRunner`, `a2a_router`, `supervisor`). |
| **`agents/supervisor.py`** | **Step 1 / 5: Supervisor**| `stream_router.py`, Ingress | `intent_classifier.py`, `orchestrator.py`, `langgraph_orchestrator.py` | Ingress supervisor: Jev System 1 prompt injection refusal & simple FAQ fast-path before System 2 (`multi_agent` or `langgraph`) planning. |
| **`agents/a2a_protocol.py`** | **Step 5: A2A Mesh** | Specialist agents | Peer agents | Standardized JSON-RPC 2.0 A2A protocol enforcing tenant isolation, peer auth, and context taint propagation. |
| **`agents/claude_agent_runner.py`**| **Step 5: Claude SDK** | Orchestrator, Agents | Anthropic API, MCP tools | Native Claude Agent SDK runner: Anthropic Messages tool loop with Ephemeral Prompt Caching (`cache_control`). |
| **`agents/state.py`** | **Step 5** | `node_runner.py`, `langgraph_orchestrator.py` | Reducer | Defines `BlackboardState` TypedDict, `system1_routing` metadata, and `deduplicate_tool_names` reducer. |
| **`agents/blackboard.py`** | **Step 5** | `orchestrator.py`, `checkpointer.py` | Redis, PostgreSQL | Typed Pydantic blackboard state isolating domain keys (`sql`, `rag`, `remediation`, `scratchpad`). |
| **`agents/rewoo_planner.py`** | **Step 5** | `orchestrator.py`, `langgraph_orchestrator.py` | `gateway/router.py` | Formulates upfront `#E1`, `#E2` DAG, replaces token arguments in RAM, and runs CRITIC evaluation. |
| **`agents/node_runner.py`** | **Step 5** | Graph workers, Orchestrator | `mcp_tools_manager`, `policy_engine`, `skills_loader` | Starts with `CORE_TOOLS`, builds progressive disclosure prompts, and evaluates JIT RBAC. |
| **`agents/orchestrator.py`** | **Step 5** | `stream_router.py` | `rewoo_planner`, `lifecycle_pipeline`, `checkpointer` | Primary bounded multi-agent control loop enforcing `max_turns: 8` and `max_handoffs: 3`. |
| **`agents/langgraph_orchestrator.py`** | **Step 5** | `stream_router.py`, `supervisor.py` | `rewoo_planner`, `policy_engine`, `checkpointer`, `llm_gateway` | Compiles cyclic LangGraph StateGraph (`plan_node` $\to$ `policy_gate` $\to$ `execute` $\to$ `critic` $\to$ `synthesis`) with HITL Propose-Then-Commit. |
| **`control_plane/__init__.py`** | **Step 3** | Application boot | Submodules | Exports `policy_engine`, `manifest_registry`, `AgentManifest`, and `AgentGovernanceConfig`. |
| **`control_plane/settings.py`** | **Step 3: Settings** | Application boot, Gateways | Environment / `.env` | Pydantic BaseSettings loading pinned Jev model version (`jev-1.13.0`), API keys, and timeouts. |
| **`control_plane/policy_engine.py`** | **Step 3** | `orchestrator.py`, `node_runner.py` | Redis, DB | Evaluates Redis kill-switches (`kill_switch:{agent_id}`), Meta's Rule of Two, and budget caps. |
| **`control_plane/agents/supervisor.yaml`** | **Step 3** | `manifest_registry` | `orchestrator.py` | Master coordinator manifest: `max_turns: 8`, `max_handoffs: 4`, allowed tool `rag_search`. |
| **`control_plane/agents/sql_analyst.yaml`** | **Step 3** | `manifest_registry` | `orchestrator.py` | Scoped SQL database engineer manifest: allowed tool `sql_query`, subscribed skill `sql-analytics`. |
| **`control_plane/agents/remediation_agent.yaml`** | **Step 3** | `manifest_registry` | `orchestrator.py` | SRE specialist manifest: allowed tools `cloud_remediation`, `resource_delete`, subscribed skill `cloud-remediation`. |
| **`skills/__init__.py`** | **Step 4** | Application boot | `loader.py` | Exports `skills_loader`, `SkillsLoader`, `SkillFrontmatter`, and `SkillPackage`. |
| **`skills/loader.py`** | **Step 4** | `main.py`, `node_runner.py`, `orchestrator.py` | Filesystem (`skills.d/`) | 3-Level Progressive Disclosure loader (Catalog L1 $\to$ Instructions L2 $\to$ Sandboxed Script L3). |
| **`skills.d/sql-analytics/SKILL.md`** | **Step 4** | `skills/loader.py` | Agent Prompts | Standard operating procedure for tenant-scoped SQL optimization and index diagnostics. |
| **`skills.d/sql-analytics/scripts/explain_query.py`**| **Step 4 (L3)**| `skills/loader.py` | `sandbox_mcp.py` | Deterministic script executing `EXPLAIN (ANALYZE, BUFFERS)` inside the hardened Docker sandbox. |
| **`skills.d/cloud-remediation/SKILL.md`** | **Step 4** | `skills/loader.py` | Agent Prompts | Standard operating procedure for cloud incident remediation and safe container restarts. |
| **`skills.d/cloud-remediation/scripts/rollback_cluster.py`**| **Step 4 (L3)**| `skills/loader.py` | `sandbox_mcp.py` | Deterministic script checking health metrics and rolling back deployments inside sandbox. |
| **`hooks/__init__.py`** | **Step 6 / 10** | Application boot | Hook modules | Unified re-exports for `lifecycle_pipeline`, `pre_tool_hook`, `post_tool_hook`, `observation_masker`. |
| **`hooks/pre_tool.py`** | **Step 6: Pre-Hook**| `lifecycle.py` | `policy_engine.py` | JIT DB RBAC check; enforces Meta's Rule of Two blocking consequential tools if tainted. |
| **`hooks/hitl.py`** | **Step 6b: HITL** | `orchestrator.py`, `checkpointer.py` | Redis `SETNX`, DB | Generates `HITLProposal`, pauses execution for human review, and executes auto-rollback. |
| **`hooks/post_tool.py`** | **Step 10: Post-Hook**| `lifecycle.py` | Observation masker | Scrubs PII (SSN, Email, API Keys), strips image rendering tags (`![alt](url)`). |
| **`hooks/observation_masker.py`** | **Step 10: Masking**| `hooks/post_tool.py` | Redis | Truncates tool outputs $> 3,000$ chars, saving raw payload into Redis `ref:obs:{uuid}`. |
| **`hooks/skill_synthesizer.py`** | **Step 10b: Synthesis**| `hooks/lifecycle.py`| Filesystem (`skills.d/`) | PostToolUse hook drafting successful multi-step sandbox scripts into quarantined draft SOPs. |
| **`hooks/lifecycle.py`** | **Step 6-10: Pipeline**| `orchestrator.py` | PreHook, PostHook, Masker | Deterministic pipeline coordinator executing PreTool $\to$ Handler $\to$ PostTool $\to$ Synthesis. |

#### 2. Stateless MCP Protocol & Tool Dispatch (`mcp/`, `registry/`)
| File Path | Execution Step | Primary Caller | Primary Callee | Concrete Responsibility & Use |
| :--- | :---: | :--- | :--- | :--- |
| **`mcp/__init__.py`** | **Step 7** | Application boot | Submodules | Exports `mcp_tools_manager`, `stateless_mcp_server`, `MCPClient`. |
| **`mcp/protocol.py`** | **Step 7** | `mcp/server.py`, `mcp/client.py` | Serialization | Data schemas for JSON-RPC 2.0 requests, responses, `params._meta`, and MRTR error types. |
| **`mcp/server.py`** | **Step 7: MCP Gateway**| External Client, Agent dispatcher | `mcp/tools.py` | Stateless JSON-RPC 2.0 `POST /mcp` server verifying mandatory `params._meta` and handling MRTR. |
| **`mcp/tools.py`** | **Step 7: Tool Registry**| `mcp/server.py` | Underlying services | Handlers for `sql_query`, `rag_search`, `cloud_remediation`, `run_python_sandbox`, `search_tools`. |
| **`mcp/resources.py`** | **Step 7: Resources** | App controllers | Internal systems | App-controlled read-only URI endpoints with TTL (`resource://system/policy`). |
| **`mcp/prompts.py`** | **Step 7: Prompts** | Agent interfaces | Templates | User-controlled parameterizable templates (`incident_triage`, `sql_explainer`). |
| **`mcp/client.py`** | **Step 7: Client** | Test suites, remote nodes | `mcp/server.py` | Dual-era client supporting both 2026 stateless JSON-RPC and legacy SSE MCP endpoints. |
| **`mcp/servers/__init__.py`** | **Step 7b** | Tool handlers | Submodules | Exports `run_python_sandbox` and `RunPythonSandboxInput`. |
| **`mcp/servers/sandbox_mcp.py`** | **Step 7b: Sandbox** | `mcp/tools.py` | Docker daemon / Subprocess | Universal Python execution primitive inside an ephemeral `--network=none` container. |
| **`registry/__init__.py`** | **Step 8** | Application boot | Submodules | Exports `registry_service`, `RegistryService`, `PinnedToolRecord`. |
| **`registry/registry.yaml`** | **Step 8: Pinned Registry**| `registry_service.py` | MCP tools | Canonical registry holding pinned SHA-256 schema hashes and allowed roles. |
| **`registry/registry_service.py`** | **Step 8: Rug-Pull Defense**| `mcp/server.py`, `node_runner.py` | `registry.yaml` | Detects schema drift (rug-pull defense) and performs BM25/keyword dynamic tool discovery. |

#### 3. Resilient LLM Gateway, State Persistence & Telemetry (`gateway/`, `core/`, `evals/`)
| File Path | Execution Step | Primary Caller | Primary Callee | Concrete Responsibility & Use |
| :--- | :---: | :--- | :--- | :--- |
| **`gateway/__init__.py`** | **Step 11** | Application boot | Submodules | Exports `llm_gateway`, `StructuredOutputParser`, `SafeParallelExecutor`, `jev_engine`. |
| **`gateway/router.py`** | **Step 11: Router** | Orchestrators, Agents | Provider SDKs (LiteLLM) | Resilient LLM routing with Circuit Breaker (`CLOSED`, `OPEN`) and exponential backoff jitter. |
| **`gateway/structured.py`** | **Step 11: Validation** | `gateway/router.py` | Pydantic models | Strict Pydantic v2 schema enforcement blocking malformed model outputs. |
| **`gateway/parallel.py`** | **Step 11: Parallelism**| Orchestrators | `asyncio.gather` | Safe concurrent tool execution with per-tool execution timeouts and error boundaries. |
| **`gateway/stream_accumulator.py`**| **Step 11: Stream Parsing**| SSE stream routers | In-memory buffer | Accumulates streaming deltas keyed by `tool_call_id` and `index` to prevent partial JSON parsing. |
| **`gateway/consensus.py`** | **Step 11: Consensus** | High-stakes workflows | Multiple LLM routes | Confidence-weighted majority voting engine across multi-candidate evaluations. |
| **`gateway/jev.py`** | **Step 11: System-One**| Fast evaluators | Local heuristics / API | Fast probabilistic reflex layer (`Choice`, `Score`, `Noul`) operating with sub-second latency. |
| **`gateway/system_one_jev.py`**| **Step 1 / 6: System 1 Gateway**| `intent_classifier.py`, `lifecycle.py` | TypeSafe AI Jev SDK | Sub-200ms TypeSafe AI Jev client bundling multi-question evaluations (`route_ingress`, `evaluate_tool_risk`). |
| **`gateway/intent_classifier.py`**| **Step 1: Fast-Path Router**| `agents/supervisor.py` | `system_one_jev.py` | Ingress intent classifier & prompt injection guardrail short-circuiting attacks (noul $\ge 0.80$). |
| **`core/__init__.py`** | **Step 12** | Application boot | Submodules | Exports `checkpointer`, `telemetry_service`, `TokenPricingTable`. |
| **`core/checkpointer.py`** | **Step 12: Checkpoints**| `orchestrator.py` | PostgreSQL, Redis | Dual-write state persistence ensuring crash recovery, step replay, and HITL pauses. |
| **`core/telemetry.py`** | **Step 12: FinOps & OTel**| Orchestrator, Ingress | OpenTelemetry collector | Injects W3C `traceparent`, calculates token dollar costs, and emits GenAI trace spans. |
| **`evals/golden_dataset.json`** | **CI Gate** | `eval_runner.py` | Test cases | Curated golden benchmark test cases (Recall, MRR, Tool Accuracy, Injection, Faithfulness). |
| **`evals/eval_runner.py`** | **CI Gate** | CI/CD Pipelines | Retrieval, Security, Gateway | Automated Golden Dataset evaluator gating deployment on recall, accuracy, and defense. |

#### 4. Production Hybrid RAG & Ingestion Subsystem (`rag/`, `security/`)
| File Path | Execution Step | Primary Caller | Primary Callee | Concrete Responsibility & Use |
| :--- | :---: | :--- | :--- | :--- |
| **`security/quarantined_reader.py`**| **Step 2: Sanitization**| `stream_router.py`, Ingress | Zero-tool LLM via `gateway/router.py` | Strips hidden HTML/CSS tags, applies XML spotlighting, sets `context_tainted: True`. |
| **`rag/__init__.py`** | **Step 9** | Application boot | Submodules | Exports `hybrid_retriever`, `cross_encoder_reranker`, `semantic_cache`. |
| **`rag/ingest.py`** | **Step 9: Ingestion** | Ingestion pipeline | Vector store | Contextual chunking with document headers and SHA-256 content deduplication. |
| **`rag/retriever.py`** | **Step 9: Hybrid Search**| `mcp/tools.py` | Qdrant, Postgres | Dense embeddings + Sparse BM25 merged via Reciprocal Rank Fusion ($k=60$) with ACL gates. |
| **`rag/reranker.py`** | **Step 9: Reranking** | `rag/retriever.py` | Cross-encoder model | High-precision cross-encoder scoring stage pruning top-20 candidates down to top-5. |
| **`rag/semantic_cache.py`** | **Step 9: Cache** | `rag/retriever.py` | Redis | Cosine similarity cache ($\ge 0.95$) enforcing source chunk citation attribution. |

#### 5. Streaming Server-Sent Events (SSE) & Core Platform (`src/`)
| File Path | Execution Step | Primary Caller | Primary Callee | Concrete Responsibility & Use |
| :--- | :---: | :--- | :--- | :--- |
| **`src/__init__.py`** | **Platform Init** | Top-level imports | Subpackages | Root package marker for `src`. |
| **`src/main.py`** | **Application Boot**| Uvicorn / ASGI | Subsystems | Application entrypoint; manages startup/shutdown lifespan, DB pools, and registry sync. |
| **`src/config.py`** | **Config** | All modules | Environment / `.env` | Pydantic Settings holding database URLs, Redis hosts, model keys, and app flags. |
| **`src/api/__init__.py`** | **API Init** | `src/main.py` | API Routers | Package marker for `src/api`. |
| **`src/api/stream_router.py`** | **Step 1: SSE Ingress**| HTTP Clients | `quarantined_reader`, `multi_agent_orchestrator`, `langgraph_orchestrator`, `supervisor` | SSE streaming (`/v1/agent/stream`), orchestration (`/v1/agent/orchestrate`, `/v1/agent/orchestrate/langgraph`), and HITL commit (`/v1/agent/hitl/commit`). |
| **`src/api/rag_router.py`** | **Step 9: RAG Ingress**| HTTP Clients | `rag_ingestion_engine`, `hybrid_rrf_retriever`, `cross_encoder_reranker`, `rag_semantic_cache` | Tenant-isolated RAG ingestion (`POST /v1/rag/ingest`) and Hybrid RRF + Reranker search (`POST /v1/rag/search`). |
| **`src/api/billing_router.py`** | **Billing Ingress** | Billing Clients | `billing_signature` | Validates HMAC-signed usage webhooks and reports token expenditures. |
| **`src/api/eval_router.py`** | **Eval Ingress** | CI Runners | `eval_runner` | HTTP triggers for Golden Dataset evaluation and live gating metrics. |
| **`src/api/dependencies.py`** | **Step 1: Ingress** | FastAPI Route Handlers | `auth.py` | Injects validated `AuthenticatedPrincipal`, role scopes, and rate-limiting guards. |
| **`src/agents/__init__.py`** | **Agents Init** | Stream Router | Submodules | Exports streaming `supervisor`, `workers`, `state_machine`. |
| **`src/agents/supervisor.py`** | **Streaming Supervisor**| `stream_router.py` | Workers | Core streaming RAG supervisor managing worker delegations during SSE queries. |
| **`src/agents/workers.py`** | **Streaming Workers** | `src/agents/supervisor.py` | Data services | Dedicated streaming workers (`SQLWorker`, `RAGWorker`, `ActionWorker`). |
| **`src/agents/state_machine.py`**| **Streaming FSM** | `src/agents/supervisor.py` | State transitions | Governs streaming agent state transitions (`PLANNING`, `EXECUTING`, `VERIFYING`). |
| **`src/agents/optimizer.py`** | **Optimization** | `supervisor.py` | LLM router | Query optimizer tuning generation prompts and prompt compression. |
| **`src/agents/tool_gateway.py`** | **Tool Gateway** | `supervisor.py` | Tools | Local streaming dispatch layer routing tool calls to handlers. |
| **`src/agents/contracts.py`** | **Agent Contracts** | `supervisor.py` | Type annotations | Pydantic models defining input/output contracts for streaming workers. |
| **`src/caching/__init__.py`** | **Cache Init** | Stream Router | Submodules | Exports `semantic_cache`, `context_compactor`. |
| **`src/caching/semantic_cache.py`**| **Streaming Cache** | `stream_router.py` | Redis | Fast semantic cosine vector cache short-circuiting identical streaming queries. |
| **`src/caching/context_compactor.py`**| **Compaction** | `stream_router.py` | In-memory buffer | Compacts long conversational context histories to prevent LLM token degradation. |
| **`src/core/__init__.py`** | **Core Init** | Application Boot | Submodules | Exports `db_manager`, `redis_manager`, `vector_store`, `embedding_service`. |
| **`src/core/database.py`** | **Postgres Pool** | Lifespan, Checkpointer| PostgreSQL (`asyncpg`) | Manages async SQLAlchemy engine, table creation, and connection pooling. |
| **`src/core/redis_client.py`** | **Redis Pool** | Lifespan, Caches | Redis (`redis.asyncio`)| Manages async Redis client, connection pools, and distributed key operations. |
| **`src/core/vector_store.py`** | **Qdrant Store** | Lifespan, Retrievers | Qdrant Client | Manages Qdrant vector database collections, HNSW indexing, and payload filtering. |
| **`src/core/embeddings.py`** | **Embedding Service**| Ingestion, Search | FastEmbed / OpenAI | Generates dense embeddings for documents and queries with alignment checks. |
| **`src/core/llm.py`** | **LLM Factory** | Workers, Routers | LiteLLM | Provider-agnostic LLM client factory with fallback configuration. |
| **`src/core/observability.py`**| **Observability** | All modules | OTel / Langfuse | Captures traces, generations, spans, and latency metrics across components. |
| **`src/crag/__init__.py`** | **CRAG Init** | Retrieval Pipeline | Submodules | Exports `crag_engine`, `crag_grader`. |
| **`src/crag/grader.py`** | **CRAG Grader** | `crag/recovery.py` | Heuristics / LLM | Evaluates retrieved document relevance score to determine if recovery is needed. |
| **`src/crag/recovery.py`** | **CRAG Recovery** | `retrieval/pipeline.py` | Web search fallback | Corrective RAG (CRAG) triggering fallback web search when retrieved chunks are inadequate. |
| **`src/data_ops/__init__.py`** | **Data Ops Init** | Ingestion jobs | Submodules | Exports `ingestion_pipeline`, `blue_green_indexer`. |
| **`src/data_ops/ingestion_pipeline.py`**| **Ingest Pipeline**| Admin / CLI | Embedding, VectorStore| Orchestrates document parsing, contextual chunking, embedding, and storage. |
| **`src/data_ops/blue_green.py`** | **Blue/Green Indexing**| Ingestion Pipeline | Vector Store | Manages zero-downtime vector collection switching during index re-builds. |
| **`src/data_ops/dedup.py`** | **Deduplication** | Ingestion Pipeline | Content hashing | Calculates content SHA-256 hashes to prevent re-indexing identical text passages. |
| **`src/data_ops/tombstoning.py`**| **Tombstoning** | Admin / Data ops | Database, Vector DB | Soft-deletes expired records and purges orphaned vector embeddings. |
| **`src/evals/__init__.py`** | **Evals Init** | CI/CD | Submodules | Exports `ci_eval_gate`, `multimodal_evaluator`. |
| **`src/evals/ci_eval_gate.py`** | **CI Gating** | CI/CD | Retrieval, Guardrails | Asserts quality metrics meet production deployment gates before release. |
| **`src/evals/multimodal_eval.py`**| **Multimodal Evals** | CI/CD | Vision models | Evaluates image and document diagram extraction fidelity. |
| **`src/evals/debugging_playbooks.py`**| **Playbooks** | SRE / Ops | Logs / Traces | Provides automated runbooks for debugging latency spikes and retrieval degradation. |
| **`src/guardrails/__init__.py`** | **Guardrails Init** | Lifespan, Stream Router| Submodules | Exports `embedding_canary`, `nli_guardrail`. |
| **`src/guardrails/canary.py`** | **Embedding Canary** | `src/main.py` lifespan| Embedding service | Boot-time alignment check ensuring embedding models have not drifted across restarts. |
| **`src/guardrails/nli_egress.py`**| **Egress Guardrail** | `stream_router.py` | NLI model | Verifies LLM generated answers against retrieved context to block hallucinations. |
| **`src/retrieval/__init__.py`** | **Retrieval Init** | Stream Router | Submodules | Exports `retrieval_pipeline`, `hybrid_search`, `graph_rag_engine`. |
| **`src/retrieval/pipeline.py`** | **Retrieval Pipeline**| `stream_router.py` | Vector store, BM25 | Coordinates long-context evaluation, hybrid retrieval, and CRAG recovery. |
| **`src/retrieval/hybrid_search.py`**| **Hybrid Search** | `retrieval/pipeline.py`| Dense + Sparse indexes | Implements dense cosine vector search merged with sparse BM25 indexing via RRF. |
| **`src/retrieval/reranker.py`** | **Reranking** | `retrieval/pipeline.py`| Cross-Encoder | Scores top retrieved passages with cross-encoder to select top high-precision chunks. |
| **`src/retrieval/acl_filter.py`** | **ACL Gate** | `retrieval/pipeline.py`| PostgreSQL | Pre-filters retrieval results verifying tenant ID and user RBAC permissions live. |
| **`src/retrieval/graph_rag.py`** | **Graph RAG** | `retrieval/pipeline.py`| In-memory Graph | In-memory knowledge graph traversing relational entity links for contextual search. |
| **`src/retrieval/neo4j_graphrag.py`**| **Step 9: Neo4j GraphRAG**| `mcp/tools.py` | Neo4j / In-memory | Enterprise Neo4j Cypher executor with AST guardrails, schema introspection & entity traversal. |
| **`src/browser/browser_tool.py`** | **Step 7: Browser Agent**| `mcp/tools.py` | Web endpoints | Sandboxed browser extraction with anti-SSRF protection, link parsing & clean DOM distillation. |
| **`src/compliance/gxp_audit_trail.py`**| **Step 12: GxP Audit** | Agents, Checkpointer | Cryptographic Ledger | 21 CFR Part 11 & ALCOA+ immutable audit trail with SHA-256 hash chaining & HMAC digital signatures. |
| **`src/compliance/hipaa_sanitizer.py`**| **Step 10: PHI Scrubber**| Post-tool hooks | Regex engine | HIPAA Safe Harbor 18-element PHI de-identification replacing medical records & dates with tokens. |
| **`src/retrieval/hyde_raptor.py`**| **HyDE / RAPTOR** | `retrieval/pipeline.py`| LLM + Clustering | Hypothetical Document Embeddings and recursive tree summarization for abstract queries. |
| **`src/retrieval/long_context.py`**| **Long Context** | `stream_router.py` | Context analyzer | Evaluates document token length to route between compaction, chunking, or full context. |
| **`src/retrieval/contextual.py`** | **Contextual Chunker**| Ingestion | LLM chunker | Enriches raw text chunks with document-level and section-level header prefixes. |
| **`src/retrieval/router.py`** | **Retrieval Router**| `retrieval/pipeline.py`| Search engines | Dynamically selects the optimal retrieval strategy based on query intent. |
| **`src/security/__init__.py`** | **Security Init** | Ingress | Submodules | Exports `get_current_principal`, `SecuritySanitizer`. |
| **`src/security/auth.py`** | **Authentication** | `dependencies.py` | JWT verification | Validates Bearer JWTs, decodes audience tags, and instantiates `AuthenticatedPrincipal`. |
| **`src/security/sanitizer.py`** | **Sanitization** | `stream_router.py` | Regex / Heuristics | Strips dangerous prompt injection vectors, script tags, and excessive punctuation. |
| **`src/security/billing_signature.py`**| **Billing Signatures**| `billing_router.py` | HMAC SHA-256 | Generates and verifies cryptographic HMAC signatures for billing webhooks. |
| **`src/security/context.py`** | **Security Context** | Auth middleware | Request context | ContextVar storing active tenant ID and user role across async execution threads. |

#### 6. Infrastructure, Tests & Root Configuration
| File Path | Execution Step | Primary Caller | Primary Callee | Concrete Responsibility & Use |
| :--- | :---: | :--- | :--- | :--- |
| **`Dockerfile`** | **Build** | Docker / CI | Multi-stage builder | Production multi-stage Docker container build packaging Python 3.12 and dependencies. |
| **`docker-compose.yml`** | **Deployment** | Docker Compose | Containers | Orchestrates local dev/staging stack: API, PostgreSQL 16, Redis 7, Qdrant, LiteLLM, OTel. |
| **`requirements.txt`** | **Dependencies** | `pip install` | PyPI | Pinned Python production dependencies with strict semantic versioning. |
| **`.env.example`** | **Configuration** | Developers / DevOps | Environment | Template holding required database credentials, API keys, and port bindings. |
| **`.gitignore`** | **Version Control** | Git | Filesystem | Excludes virtual environments, caches, SQLite DBs, and `skills.d/_drafts/`. |
| **`.antigravityignore`** | **Tooling Config** | Antigravity CLI | Filesystem | Excludes local build and temporary directories from indexing. |
| **`.geminiignore`** | **Tooling Config** | Gemini CLI | Filesystem | Excludes private artifacts and caches from LLM context indexing. |
| **`AGENTS.md`** | **System Invariants**| Agents / Maintainers| Documentation | Repository contract enforcing Stateless MCP, Meta's Rule of Two, and Zero In-Memory State. |
| **`generate_reference.py`** | **Documentation Tool**| Developer / CLI | AST introspection | Script inspecting all codebase functions and classes to generate `FUNCTIONS_REFERENCE.md`. |
| **`docs/FUNCTIONS_REFERENCE.md`**| **Reference** | Developers | Documentation | Auto-generated function and class signature reference for all modules. |
| **`public/.well-known/agent-card.json`**| **A2A Discovery** | External A2A clients| HTTP endpoint | A2A v1.0 standard agent discovery card declaring capabilities, tools, and endpoints. |
| **`infra/litellm_config.yaml`** | **Gateway Config** | LiteLLM Proxy | LLM Providers | Defines primary/fallback model routing (`gpt-4o-mini`, `gpt-4o`) and API rate limits. |
| **`infra/otel-collector-config.yaml`**| **Telemetry Config**| OpenTelemetry | Collector pipelines | Configures OTLP trace receivers, batch processors, and exporters (Langfuse/Jaeger). |
| **`infra/sandbox-compose.yml`** | **Infra Config** | Docker Compose | Sandbox containers | Dedicated Docker Compose configuration for hardened ephemeral sandboxes. |
| **`infra/sandbox_runner.py`** | **Sandbox Runner** | Local scripts | Docker CLI | Helper script executing ephemeral isolated containers with `--network=none`. |
| **`tests/__init__.py`** | **Test Init** | Pytest | Test modules | Test package marker. |
| **`tests/test_system_one_jev.py`** | **Verification**| Pytest | Jev System One | 4 tests validating prompt injection short-circuiting, simple FAQ fast path, HITL risk interrupts & fallback. |
| **`tests/test_enterprise_jd_primitives.py`**| **Verification**| Pytest | Enterprise Primitives | 6 tests validating Native Claude SDK runner, A2A mesh, Neo4j Cypher guardrails, Browser SSRF, GxP & HIPAA. |
| **`tests/test_universal_primitives.py`**| **Verification**| Pytest | Primitives | 12 tests verifying Sandbox execution, timeout, dynamic discovery, RBAC, and SOP synthesis. |
| **`tests/test_2026_enterprise_suite.py`**| **Verification**| Pytest | All 8 layers | 11 comprehensive enterprise architectural tests validating the entire production stack. |
| **`tests/test_phase10_rag_and_edge_cases.py`**| **Verification**| Pytest | RAG Subsystem | Validates contextual chunking, RRF retrieval ($k=60$), cross-encoder reranking, and cache citations. |
| **`tests/test_wired_orchestration.py`**| **Verification**| Pytest | FastAPI & LangGraph | 5 integration tests verifying LangGraph HITL + `/v1/agent/hitl/commit`, `/v1/agent/orchestrate/langgraph`, `QuarantinedReader` tainting, `EnterpriseSupervisor`, and `/v1/rag/*`. |
| **`tests/test_suite.py`** | **Verification** | Pytest | Security & RBAC | Validates Step 2 security sanitization, XML spotlighting, and tenant isolation. |

---

## 🤖 Multi-Agent Collective & Inter-Agent Communication Architecture

This platform implements a **2026 Production Multi-Agent Mesh** that replaces fragile, non-deterministic conversational agent loops with typed state boundaries and compile-time dependency graphs.

### 1. The Multi-Agent Roster: Declarative GitOps Manifests

Agents are defined declaratively in GitOps manifests (`control_plane/agents/*.yaml`). Adding or reconfiguring an agent requires zero orchestrator code modifications:

| Agent ID | Manifest Path | Role & Domain Scope | Allowed Tools | Governance Limits |
| :--- | :--- | :--- | :--- | :--- |
| **`supervisor`** | [control_plane/agents/supervisor.yaml](file:///D:/Projects/prod-ready-ai/control_plane/agents/supervisor.yaml) | Master coordinator; plans DAG, delegates to specialists, and synthesizes final answer. | `rag_search` | `max_turns: 8`, `max_handoffs: 3`, `cost_cap: $10.00` |
| **`sql_analyst`** | [control_plane/agents/sql_analyst.yaml](file:///D:/Projects/prod-ready-ai/control_plane/agents/sql_analyst.yaml) | Scoped database engineer; executes read-only SQL queries and index optimizations. | `sql_query` | `max_turns: 5`, `max_handoffs: 2`, `cost_cap: $5.00` |
| **`remediation_agent`** | [control_plane/agents/remediation_agent.yaml](file:///D:/Projects/prod-ready-ai/control_plane/agents/remediation_agent.yaml) | SRE specialist; performs infrastructure remediation (pod restarts, rollbacks). | `cloud_remediation`, `resource_delete` | `max_turns: 3`, `hitl_threshold: HIGH`, `cost_cap: $5.00` |
| **A2A Agent Mesh** | [public/.well-known/agent-card.json](file:///D:/Projects/prod-ready-ai/public/.well-known/agent-card.json) | Compliant Agent-to-Agent (A2A v1.0) Discovery Card for external agent federation. | Dynamic endpoint discovery | Compliant A2A v1.0 JSON schema |

---

### 2. Why We Do NOT Use "Chat-Based" Communication Between Agents

In naive frameworks (like basic AutoGen or CrewAI), agents communicate by appending conversational text back and forth:
```
Supervisor: "Hey SQL Agent, can you find the slow queries?"
SQL Agent: "Sure! Here are 3 slow queries..."
Supervisor: "Thanks! Hey Remediation Agent, what do you think?"
Remediation Agent: "I agree with SQL Agent, let's restart the pod."
Supervisor: "Great, thanks everyone!"
```
*Why this fails catastrophically in enterprise production:*
1. **Exponential Token Bloat:** Re-sending the entire multi-agent conversational history on every turn balloons context windows to 50k+ tokens, draining budgets.
2. **High Latency:** Every conversational back-and-forth requires a full generative LLM call ($5 \times 3\text{s} = 15\text{s}$).
3. **Infinite Polite Loops:** Without deterministic termination, agents frequently get stuck in cycles saying *"Thank you!"*, *"You're welcome!"*, *"Glad to assist!"*.
4. **Hallucination Cascades:** Agent B treats Agent A’s speculative reasoning as established ground truth, compounding errors.

---

### 3. The Two Deterministic Inter-Agent Communication Mechanisms

Instead of unstructured English chatter, agents in this codebase communicate through two deterministic mechanisms:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '16px'}}}%%
flowchart TD
    User["<b>Client Ingress Request</b><br/>POST /v1/agent/orchestrate"] --> Sup["<b>Supervisor Agent</b><br/>(agents/orchestrator.py)"]
    
    subgraph Comm1 ["Communication Mechanism 1: ReWOO Variable Passing (#E1 -> #E2)"]
        Plan["<b>ReWOO Planner (agents/rewoo_planner.py)</b><br/>Upfront DAG: #E1 (SQL) -> #E2 (Remediation)"]
        SQL["<b>1. sql_analyst executes #E1</b><br/>Output: {'slow_query': 'SELECT * FROM orders'}"]
        Sub["<b>RAM Regex Substitution (0.1ms)</b><br/>rewoo_planner.resolve_step_dependencies()<br/>Replaces #E1 with JSON output in #E2 argument template"]
        Rem["<b>2. remediation_agent executes #E2</b><br/>Receives exact output of #E1 without extra LLM round-trip"]
        Plan --> SQL --> Sub --> Rem
    end

    subgraph Comm2 ["Communication Mechanism 2: Domain-Scoped Blackboard State"]
        BB["<b>Central Typed Blackboard (agents/blackboard.py)</b>"]
        SQL -.->|Writes strictly to| BBSQL["blackboard.sql.query_results"]
        Rem -.->|Writes strictly to| BBACTION["blackboard.remediation.proposed_actions"]
        BBSQL -.-> BB
        BBACTION -.-> BB
        BB -.->|Supervisor synthesizes answer from typed state| Sup
    end

    Sup --> Plan
```

#### Mechanism A: ReWOO Step Token Passing (`#E1` $\to$ `#E2`)
When Agent B needs the output of Agent A:
1. The **Supervisor** plans the dependency graph upfront in [agents/rewoo_planner.py](file:///D:/Projects/prod-ready-ai/agents/rewoo_planner.py):
   - Step `#E1` is assigned to `sql_analyst`.
   - Step `#E2` is assigned to `remediation_agent`, with argument template:
     `{"action": "restart", "reason": "SLO breach observed: dependent on #E1"}`
2. When `sql_analyst` finishes `#E1`, the output `{ rows: [...] }` is stored in RAM.
3. In [agents/orchestrator.py (line 151)](file:///D:/Projects/prod-ready-ai/agents/orchestrator.py#L151):
   ```python
   resolved_args = rewoo_planner.resolve_step_dependencies(step, prior_outputs)
   ```
   Deterministic string substitution replaces `"#E1"` with the literal JSON result of Step 1 in **0.1 milliseconds**.
4. `remediation_agent` executes with the exact parameters it needs—**zero conversational round-trips required**.

#### Mechanism B: Domain-Scoped Blackboard State
In [agents/blackboard.py](file:///D:/Projects/prod-ready-ai/agents/blackboard.py), agents write to **strictly isolated domain keys**:
- When `sql_analyst` finishes:
  ```python
  blackboard.sql.queries_generated.append(query)
  blackboard.sql.query_results.extend(rows)
  ```
- When `remediation_agent` finishes:
  ```python
  blackboard.remediation.proposed_actions.append(action)
  ```
- Both agents post concise structured updates to the shared `scratchpad`:
  ```python
  blackboard.record_observation(author="sql_analyst", stage="#E1", observation="Found 2 slow queries")
  ```
- The `supervisor` reads the typed blackboard fields to synthesize the final enterprise answer.

---

### 4. Inter-Agent Governance, Safety Invariants & Handoff Caps

To prevent runaway agent loops and security vulnerabilities across agent boundaries:

1. **Max Handoff Cap (`max_handoffs: 3`):**
   In [agents/orchestrator.py (lines 82–87)](file:///D:/Projects/prod-ready-ai/agents/orchestrator.py#L82-L87):
   ```python
   if step.target_agent != blackboard.active_agent:
       blackboard.handoff_count += 1
       blackboard.active_agent = step.target_agent
       if blackboard.handoff_count > blackboard.max_handoffs:
           logger.warning(f"Task '{t_id}' exceeded max agent handoffs cap.")
           break
   ```
   If control bounces between agents more than 3 times, the loop automatically halts.

2. **Hard Turn Cap (`max_turns: 8`):**
   The entire collective can never execute more than 8 total steps in a single user task.

3. **Meta's Rule of Two Across Agents:**
   If a research agent ingests untrusted text from an external web page or email, it marks `context_tainted: True` on the blackboard. When control passes to `remediation_agent`, [hooks/pre_tool.py](file:///D:/Projects/prod-ready-ai/hooks/pre_tool.py) **strictly blocks** any consequential write or restart tool. An untrusted prompt cannot trick another agent into mutating infrastructure.

4. **Redis Emergency Kill Switch per Agent:**
   Setting `kill_switch:sql_analyst` in Redis takes that specific agent offline instantly across all running clusters with zero downtime.

---

### 🔬 Deep Dive: Every File in `agents/` — Exactly How They Are Invoked & Used

The `agents/` directory is the brain of the multi-agent execution mesh. Below is the precise anatomy of every file: who calls it, what methods are executed, how data flows through it, and what it returns.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '15px'}}}%%
flowchart TD
    Client["Client / API Route<br/>(src/api/stream_router.py)"] -->|POST /v1/agent/orchestrate| Orch["<b>agents/orchestrator.py</b><br/>multi_agent_orchestrator.run()"]
    
    Orch -->|1. Instantiate & Initialize State| BB["<b>agents/blackboard.py</b><br/>TypedBlackboard(max_turns=8)"]
    Orch -->|2. Formulate Upfront DAG Plan| Plan["<b>agents/rewoo_planner.py</b><br/>rewoo_planner.create_plan_for_prompt()"]
    
    Plan -->|Returns ReWOOStep list: #E1, #E2| Orch
    
    subgraph StepLoop ["Per-Step Execution Loop in orchestrator.py"]
        Orch -->|3. Substitute #E1 output into args| Dep["rewoo_planner.resolve_step_dependencies()"]
        Orch -->|4. Policy & Rule of Two Check| Pol["control_plane/policy_engine.py"]
        Orch -->|5. Execute Tool via Lifecycle| Hooks["hooks/lifecycle.py & mcp/tools.py"]
        Hooks -->|6. Append Observation & Domain Data| BB
        Orch -->|7. Verify Output Sufficiency| Critic["<b>agents/rewoo_planner.py</b><br/>critic_gate.evaluate_step_sufficiency()"]
        Orch -->|8. Persist Checkpoint| Check["core/checkpointer.py"]
    end
    
    Orch -->|9. Synthesize Final Answer| GW["gateway/router.py (LLMGateway)"]
    GW -->|Returns OrchestrationResult| Client

    subgraph AlternativeEngine ["Alternative Graph Engine"]
        LG["<b>agents/langgraph_orchestrator.py</b><br/>langgraph_orchestrator.run()"]
        LG -.->|Uses same components in StateGraph| BB
        LG -.->|Compiles plan_node, policy_gate, critic| Plan
    end

    classDef main fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef sub fill:#f0fdf4,stroke:#16a34a,stroke-width:2px;
    class Orch,BB,Plan,LG main;
    class Critic,Dep,Hooks,Check,GW sub;
```

---

#### 1. `agents/blackboard.py` — The Central Typed Memory Container
* **Role:** Defines the shared, strongly-typed state schema (Pydantic v2) passed across agent boundaries.
* **Key Classes:** `TypedBlackboard`, `SQLScope`, `RAGScope`, `RemediationScope`, `ScratchpadEntry`, `HITLProposal`.
* **Who Invokes It:**
  1. `agents/orchestrator.py` (Line 56): Instantiates `blackboard = TypedBlackboard(...)` at the beginning of every task.
  2. `agents/langgraph_orchestrator.py` (Line 212 & Line 363): Uses it to back the `LangGraphAgentState` TypedDict and adapts state transitions.
  3. `core/checkpointer.py`: Serializes `blackboard.model_dump_json()` to Redis (TTL 24h) and PostgreSQL (`agent_checkpoints` table).
* **Internal Execution:**
  - `record_observation(author, stage, observation, data_ref)`: Appends structured timeline entries to `blackboard.scratchpad`.
  - Scoped Domain Writing: `blackboard.sql` holds SQL-specific query strings, query execution plans, and result rows. `blackboard.rag` holds search queries and citations. `blackboard.remediation` holds target resource IDs and rollback status.
  - Bounding Counters: Tracks `current_turn` (capped at `max_turns = 8`) and `handoff_count` (capped at `max_handoffs = 3`).
* **Output:** A strongly validated, domain-segregated state object. **Zero raw chat arrays pass between agents.**

---

#### 2. `agents/rewoo_planner.py` — Upfront DAG Planner & Deterministic CRITIC Gate
* **Role:** Decomposes user intent into an upfront Directed Acyclic Graph (DAG) using evidence tokens (`#E1`, `#E2`), substitutes dependencies in RAM, and validates step results.
* **Key Classes:** `ReWOOPlanner`, `ReWOOStep`, `ReWOOPlan`, `DeterministicCriticGate`, and singleton instances `rewoo_planner`, `critic_gate`.
* **Who Invokes It:**
  1. `agents/orchestrator.py` (Line 69): Calls `rewoo_planner.create_plan_for_prompt(prompt)` to generate the execution plan before running any tools.
  2. `agents/orchestrator.py` (Line 151): Calls `rewoo_planner.resolve_step_dependencies(step, prior_outputs)` to replace `#E1` in argument templates.
  3. `agents/orchestrator.py` (Line 212): Calls `critic_gate.evaluate_step_sufficiency(step)` to verify that tool execution succeeded.
  4. `agents/langgraph_orchestrator.py`: Invoked in `_plan_node()` (Line 130), `_execute_step_node()` (Line 194), and `_critic_node()` (Line 288).
* **Internal Execution:**
  - `create_plan_for_prompt(prompt)`: Evaluates user intent and returns a list of `ReWOOStep` objects:
    - Step `#E1`: e.g. `sql_analyst` executing `sql_query`.
    - Step `#E2`: e.g. `supervisor` or `remediation_agent` executing with `argument_template` referencing `"#E1"`.
  - `resolve_step_dependencies(step, prior_outputs)`: Performs fast regex string replacement (`re.compile(r"#E\d+")`). Replaces `"#E1"` in argument dictionaries with the literal JSON result of step 1 directly in RAM (0.1ms). **No intermediate LLM call is required!**
  - `critic_gate.evaluate_step_sufficiency(step)`: Deterministic schema validator. Checks that `step.output` is non-null, has no error status, and returned valid data without needing an open-ended conversational critique.
* **Output:** Returns a validated `ReWOOPlan` and `CriticEvaluation`.

---

#### 3. `agents/orchestrator.py` — The Primary Multi-Agent Bounded Control Loop
* **Role:** The main enterprise orchestrator coordinating the agent mesh, policy engine, lifecycle hooks, and checkpointer.
* **Key Classes:** `MultiAgentOrchestrator`, `OrchestrationResult`, and singleton instance `multi_agent_orchestrator`.
* **Who Invokes It:**
  1. `src/api/stream_router.py` (Line 479): The client-facing REST/SSE endpoint `POST /v1/agent/orchestrate`:
     ```python
     result = await multi_agent_orchestrator.run(
         prompt=request.prompt,
         tenant_id=principal.tenant_id,
         user_id=principal.user_id,
         session_id=request.session_id,
         user_role=principal.role,
         context_tainted=request.context_tainted
     )
     ```
  2. Integration tests in `tests/test_2026_enterprise_suite.py::test_layer6_control_plane_and_rewoo_planner`.
* **Internal Execution (The Exact 10-Step Execution Flow):**
  1. **Blackboard Setup:** Initializes `TypedBlackboard` and writes initial step 0 checkpoint to Redis and PostgreSQL.
  2. **Plan Generation:** Calls `rewoo_planner.create_plan_for_prompt(prompt)` to obtain `#E1` and `#E2`.
  3. **Turn & Handoff Bounding:** Checks `current_turn <= max_turns` (8) and `handoff_count <= max_handoffs` (3).
  4. **GitOps Manifest Lookup:** Loads agent config from `control_plane/agents/{step.target_agent}.yaml`.
  5. **Policy & Kill-Switch Gate:** Calls `policy_engine.evaluate_policy()`. Evaluates Redis kill switch (`kill_switch:{agent_id}`), session token budget, and Meta's Rule of Two.
  6. **HITL Interception:** If the tool is mutating (`cloud_remediation`), calls `checkpointer.propose_hitl_action()` and immediately pauses execution (`PAUSED_FOR_HITL`).
  7. **Variable Resolution:** Calls `rewoo_planner.resolve_step_dependencies()` to swap `#E1` with prior tool output.
  8. **Hook-Governed Tool Dispatch:** Calls `lifecycle_pipeline.execute_with_hooks()` (runs `PreToolHook`, executes MCP tool in `mcp/tools.py`, runs `PostToolHook` PII scrubbing and observation masking).
  9. **CRITIC Gate & Checkpoint:** Calls `critic_gate.evaluate_step_sufficiency()` and saves state to PostgreSQL/Redis.
  10. **Final Synthesis:** Supervisor calls `llm_gateway.generate()` to synthesize findings from all blackboard observations into a clean enterprise answer.
* **Output:** Returns `OrchestrationResult(task_id, status="COMPLETED", final_response, blackboard)`.

---

#### 4. `agents/langgraph_orchestrator.py` — LangGraph Cyclic StateGraph Engine
* **Role:** Implements the same multi-agent governance using **LangGraph's cyclic StateGraph** architecture.
* **Key Classes:** `LangGraphOrchestrator`, `LangGraphAgentState` (TypedDict), and singleton instance `langgraph_orchestrator`.
* **Who Invokes It:**
  - `POST /v1/agent/orchestrate/langgraph` and `POST /v1/agent/orchestrate` (when `engine="langgraph"`) in `src/api/stream_router.py`.
  - `EnterpriseSupervisor.run(..., engine="langgraph")` in `agents/supervisor.py`.
  - Programmatically via `await langgraph_orchestrator.run(prompt, tenant_id, user_id, ...)` whenever a cyclic StateGraph workflow with checkpointed HITL is needed.
* **Internal Execution (Graph Node & Edge Lifecycle):**
  - **`plan_node`:** Generates the ReWOO plan and initializes `plan_steps`. Unconditionally transitions to `policy_gate_node`.
  - **`policy_gate_node`:** Evaluates governance rules, increments `current_turn`/`handoff_count` against `max_turns`/`max_handoffs`, and checks `policy_engine`.
    - *Conditional edge `_route_after_policy`:*
      - If permitted $\to$ `execute_step_node`.
      - If policy violation $\to$ `END`.
      - If all steps finished or bounds reached $\to$ `synthesis_node`.
  - **`execute_step_node`:** Resolves `#E1` arguments, persists HITL proposals via `checkpointer.propose_hitl_action()` for mutating tools, executes tool with lifecycle hooks, and records observations to Blackboard scopes.
    - *Conditional edge `_route_after_execution`:*
      - If paused for HITL $\to$ `END` (status: `PAUSED_FOR_HITL`).
      - If blocked by policy hook (`BLOCKED_BY_POLICY`) or `ERROR` $\to$ `END`.
      - If tool succeeded $\to$ `critic_node`.
  - **`critic_node`:** Deterministic CRITIC gate checks output quality.
    - *Conditional edge `_route_after_critic`:*
      - If more steps remain $\to$ loops back to `policy_gate_node`.
      - If all steps complete $\to$ `synthesis_node`.
  - **`synthesis_node`:** Synthesizes observations via `llm_gateway.generate()` and transitions to `END`.
* **Output:** Returns the final mutated `LangGraphAgentState` dictionary.

---

#### 5. `agents/state.py` — TypedDict State Schema & Deduplication Reducer
* **Role:** Defines the typed dictionary interface (`BlackboardState`) for cyclic graph nodes and state deduplication reducers.
* **Key Classes & Functions:** `BlackboardState`, `deduplicate_tool_names`.
* **Who Invokes It:**
  1. `agents/node_runner.py`: Types state inputs and enforces deduplicated candidate tool sets (`CORE_TOOLS` + `loaded_tool_names`).
  2. `agents/langgraph_orchestrator.py`: Backs the state schema across LangGraph graph transitions.
  3. `tests/test_universal_primitives.py`: Validates order preservation and duplicate suppression across consecutive turns.
* **Internal Execution:**
  - `deduplicate_tool_names(a, b)`: Implements `list(dict.fromkeys((a or []) + (b or [])))` preserving initial declaration order while merging dynamically discovered tools without duplicates.
  - `BlackboardState`: Strongly typed dictionary contract with `loaded_tool_names: Annotated[list[str], deduplicate_tool_names]`, `user_role`, `context_tainted`, `tenant_id`, and domain scopes.
* **Output:** Deterministic, deduplicated tool persistence across PostgreSQL/Redis checkpoints.

---

#### 6. `agents/node_runner.py` — Universal LLM Invocation Node & JIT RBAC Tool Binder
* **Role:** Orchestrates turn-level LLM invocations with dynamic tool discovery, progressive disclosure prompt synthesis, and live JIT RBAC enforcement.
* **Key Classes:** `LLMNodeRunner`, `CORE_TOOLS`, and singleton instance `node_runner`.
* **Who Invokes It:**
  1. Graph worker nodes and control loop steps requiring schema-bound LLM invocations (`llm.bind_tools(...)`).
  2. `tests/test_universal_primitives.py`: Validates candidate tool generation, live RBAC filtering, and state delta emission.
* **Internal Execution:**
  - `CORE_TOOLS`: Always begins every task with only `["run_python_sandbox", "search_tools", "knowledge_search", "escalate_to_human"]`.
  - `build_system_prompt(base_prompt, agent_id, user_role)`: Combines Level 1 catalog metadata with Level 2 full SOP disclosure for subscribed agent skills.
  - `filter_tools_by_live_rbac(candidate_tools, state)`: Evaluates `policy_engine.evaluate_policy(...)` on every turn for each candidate tool. Disallows any tool whose live database RBAC fails or violates Meta's Rule of Two.
  - `execute_tool_with_state_delta(tool_name, arguments, state)`: Dispatches the tool via MCP and, when `search_tools` executes, extracts discovered tool names to emit `{"loaded_tool_names": new_names}` into the state delta for immediate availability on the next turn.
* **Output:** Formatted OpenAI-compatible tool schemas (`{"type": "function", "function": ...}`) and state mutation deltas.

---

#### 7. `agents/__init__.py` — Unified Public Package Interface
* **Role:** Clean re-exports of all orchestration primitives:
  - Exports `multi_agent_orchestrator` and `langgraph_orchestrator` for high-level execution.
  - Exports `rewoo_planner` and `critic_gate` for planning and validation.
  - Exports `TypedBlackboard` and domain scopes (`SQLScope`, `RAGScope`, `RemediationScope`) for state typing.
  - Exports `BlackboardState`, `node_runner`, `LLMNodeRunner`, `CORE_TOOLS`, `NativeClaudeAgentRunner`, `a2a_router`, and `supervisor`.

---

#### 8. `agents/supervisor.py` — Ingress Supervisor & Fast-Path Triage
* **Role:** Evaluates incoming user queries with TypeSafe AI's sub-200ms Jev System One decision engine before spawning heavy multi-agent workflows.
* **Key Classes:** `EnterpriseSupervisor`, `SupervisorResponse`, and singleton instance `supervisor`.
* **Execution Flow:**
  - Evaluates `ingress_classifier.classify_and_route(query, user_role)`:
    - If `prompt_injection_prob >= 0.80`: Refuses execution immediately with `BLOCKED_BY_POLICY`, logs `[SYSTEM1_INJECTION_BLOCK]`.
    - If `intent == "simple_faq"` and `confidence >= 0.85`: Bypasses multi-agent ReWOO planner, dispatches single-step RAG lookup, and returns `FAST_PATH_RAG`.
    - Else: Delegates to System 2 (`MultiAgentOrchestrator.run(...)` when `engine="multi_agent"` or `langgraph_orchestrator.run(...)` when `engine="langgraph"`), sanitizing any `untrusted_content` via `QuarantinedReader` first.
  - Attaches `system1_routing` metadata directly onto `BlackboardState`.

---

#### 9. `agents/claude_agent_runner.py` — Native Claude Agent SDK Loop with Ephemeral Prompt Caching
* **Role:** First-class Claude Agent runtime implementing Anthropic's native Messages API tool-use loop with Content Blocks (`tool_use`, `tool_result`).
* **Key Classes:** `NativeClaudeAgentRunner`, `ClaudeAgentRunResult`.
* **Key Features:**
  - **Ephemeral Prompt Caching (`cache_control: {"type": "ephemeral"}`):** Marks cache breakpoints on system prompt SOPs and tool schemas for 90% input cost reduction.
  - Dispatches MCP tools via `LLMNodeRunner.execute_tool_with_state_delta`, upholding live JIT RBAC, Meta's Rule of Two, and dynamic tool updates (`loaded_tool_names`).
  - High-fidelity deterministic simulator for offline and mock test environments.

---

#### 10. `agents/a2a_protocol.py` — Agent-to-Agent (A2A) Interoperability Mesh Protocol
* **Role:** Implements standardized JSON-RPC 2.0 Agent-to-Agent peer communication without central supervisor bottlenecks.
* **Key Classes:** `A2AMessageRouter`, `A2AMessageEnvelope`, `A2AIntent` (`discover`, `delegate`, `progress`, `result`, `failure`), and singleton instance `a2a_router`.
* **Security & Invariants:**
  - **Hard Tenant Isolation:** Rejects messages where sender tenant != recipient tenant.
  - **Taint Propagation:** Preserves `context_tainted: True` across multi-agent hops.
  - **Peer RBAC Filtering:** Checks recipient's `allowed_peer_agents` whitelist before delivering envelopes.

---

#### Summary: Difference Between `agents/` and `src/agents/`
| Directory | Architecture Spec | Purpose & Implementation |
| :--- | :--- | :--- |
| **`agents/`** (Root) | **2026 Production Multi-Agent Standard** | Stateless ReWOO DAG execution, GitOps manifests, Typed Blackboard state isolation, LangGraph cyclic StateGraph, and strict JIT lifecycle hooks. |
| **`src/agents/`** | **Core Streaming RAG Supervisor** | Handles single-query streaming SSE workflows (`src/api/stream_router.py`), worker classes (`SQLWorker`, `RAGWorker`, `ActionWorker`), and state-machine transitions. |

---

## 💻 For JavaScript / TypeScript Developers: The Systems Architecture Explained

If you come from a Node.js, TypeScript, React, or distributed JS background, here is how the core architectural primitives map directly to concepts you already know.

### 1. The Blackboard Data Structure vs. Naive Chat Arrays

#### The Naive Pattern (What Breaks in Production)
In beginner LangChain or OpenAI tutorials, agents communicate by appending strings to a single shared array:
```typescript
// ❌ Naive Agent Pattern: Raw chat array
const messages: Array<{ role: 'user' | 'assistant' | 'system'; content: string }> = [];
messages.push({ role: 'user', content: 'Fix the cluster and check slow queries' });
messages.push({ role: 'assistant', content: 'Agent A: Found 4 slow queries...' });
messages.push({ role: 'assistant', content: 'Agent B: Restarting pod...' });
```
*Why this fails:* Every agent reads everyone else's unstructured raw text. The prompt quickly explodes to 50k tokens, costs skyrocket, and agents hallucinate across unrelated tasks.

#### The Production Pattern: Typed Blackboard State
In `prod-ready-ai`, the **Blackboard** is a strongly typed singleton object (implemented with **Pydantic v2** in Python, equivalent to a **TypeScript Interface + Zod Schema**):

```typescript
// ✅ Production Architecture: Typed Blackboard State (agents/blackboard.py)
interface TypedBlackboard {
  taskId: string;
  tenantId: string;
  userId: string;
  sessionCostCapUsd: number;

  // Execution bounds to prevent runaway loops
  currentTurn: number;   // Incremented per agent step
  maxTurns: number;      // Hard limit = 8
  handoffCount: number;  // Hard limit = 3

  // Scoped Specialist Domains (Isolated Sub-State Objects)
  sql: {
    queriesGenerated: string[];
    queryPlans: string[];
    queryResults: Array<Record<string, any>>;
    schemaEntities: string[];
  };

  rag: {
    searchQueries: string[];
    retrievedChunkIds: string[];
    verifiedCitations: Array<{ claim: string; chunkId: string }>;
  };

  remediation: {
    targetResources: string[];
    proposedActions: string[];
    executionStatus: 'IDLE' | 'PENDING' | 'COMMITTED';
  };

  // Structured Event Timeline
  scratchpad: Array<{
    timestamp: number;
    authorAgent: 'supervisor' | 'sql_analyst' | 'remediation_agent';
    stage: string;
    observation: string;
    dataRef?: string; // Reference ID if payload > 3,000 chars (ref:obs:{uuid})
  }>;

  // Security Context
  contextTainted: boolean; // Flagged true if external untrusted web/email content was read
}
```

Each specialist agent only reads and writes to its own domain key:
- `sql_analyst` writes strictly to `blackboard.sql`.
- `supervisor` reads `blackboard.sql.queryResults` and synthesizes the final response.
- **Zero raw conversational baggage passes across sub-agent boundaries.**

---

### 2. How State is Stored in Memory & Dual-Write Checkpointing

Where does this state actually live during execution?

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '16px'}}}%%
flowchart LR
    Heap["<b>1. Local RAM / Heap</b><br/>Python Pydantic Class<br/>(Like JS Object in Event Loop)"] -->|On State Mutation| DualWrite["<b>checkpointer.save_checkpoint()</b><br/>(core/checkpointer.py)"]
    
    DualWrite -->|Sub-millisecond SETEX| Redis["<b>2. Redis 7 Cache</b><br/>JSON string with TTL<br/>(Sub-ms fast recovery)"]
    DualWrite -->|ACID INSERT| Postgres["<b>3. PostgreSQL 16 (asyncpg)</b><br/>agent_checkpoints Table<br/>(JSONB column for audit & replay)"]

    classDef memory fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef store fill:#f0fdf4,stroke:#16a34a,stroke-width:2px;
    class Heap,DualWrite memory;
    class Redis,Postgres store;
```

1. **Active RAM (Heap):** While an agent step is running, state is simply an in-memory class instance on the Python process heap (just like an `in-memory` JavaScript object inside the Node.js event loop).
2. **Dual-Write Durable Checkpoint (`core/checkpointer.py`):**
   Before and after every tool invocation, the state is serialized to JSON (`blackboard.model_dump_json()`) and written to two stores:
   - **Redis (`redis.asyncio`):** Keyed by `checkpoint:{task_id}` with a 24-hour TTL for ultra-fast resumes.
   - **PostgreSQL (`agent_checkpoints` table):** Saved with `checkpoint_id`, `task_id`, `state_json` (JSONB), and `created_at`. If a container dies or a pod is evicted mid-run, horizontal worker pods reload the exact state from PostgreSQL.

---

### 3. ReWOO DAG & What is a Step ID (`#E1`, `#E2`)?

#### The Problem: ReAct Loops Are Unbounded
A traditional **ReAct** agent loop works like this:
```typescript
// ❌ ReAct: Non-deterministic while loop
while (!taskComplete) {
  const thought = await llm.generateThought(); // 2.5s round trip
  const action = await llm.chooseTool();       // 2.5s round trip
  const observation = await tools[action.name](action.args);
  // Repeat... 5 steps = 25 seconds of LLM latency!
}
```

#### The Solution: ReWOO (Reasoning Without Observation)
Instead of asking the LLM after every single tool execution, ReWOO uses the LLM **once as a compiler** to generate an upfront Directed Acyclic Graph (DAG) of steps:

```typescript
// ✅ ReWOO Step Interface (agents/rewoo_planner.py)
interface ReWOOStep {
  stepId: '#E1' | '#E2' | '#E3';   // Step ID
  toolName: string;                // e.g. 'sql_query', 'cloud_remediation'
  targetAgent: string;             // e.g. 'sql_analyst'
  argumentTemplate: Record<string, any>; // Template containing dependency tokens
  resolvedArguments: Record<string, any>; // Resolved parameters after substitution
  output?: any;                    // Result of the tool execution
  executed: boolean;
}
```

#### What is Step ID (`#E1`, `#E2`)?
In ReWOO, `#E` stands for **Evidence**:
- `#E1` = Result of Step 1 (Evidence 1)
- `#E2` = Result of Step 2 (Evidence 2)

Think of `#E1` exactly like a **JavaScript variable identifier or Promise reference**:
```javascript
// How a JavaScript developer would write it:
const E1 = await tools.sql_query({ query: "SELECT * FROM slow_queries LIMIT 5" });

const E2 = await tools.rag_search({
  query: `Explain root cause for slow queries: ${E1}` // Dependent on E1!
});
```

#### How Variable Substitution Works in Code
The LLM outputs an argument template with the string `"#E1"` embedded inside it:
```json
{
  "step_id": "#E2",
  "tool_name": "cloud_remediation",
  "argument_template": {
    "action": "restart",
    "reason": "SLO breach observed: dependent on #E1"
  }
}
```
When `#E1` completes, `resolve_step_dependencies()` runs a fast **regex substitution in RAM (0.1ms)**:
```python
# In agents/rewoo_planner.py:
for dep_id, dep_val in prior_outputs.items(): # dep_id = "#E1"
    if dep_id in argument_template_str:
        argument_template_str = argument_template_str.replace(dep_id, str(dep_val))
```
**Why this is revolutionary:** You do **NOT** make an intermediate LLM call to interpret the output of Step 1 before calling Step 2. Deterministic code performs the substitution, cutting LLM latency by 60% and eliminating hallucinations.

---

### 4. How the Stream API (`POST /v1/agent/stream`) Executes on a High Level

In Python with FastAPI, streaming uses `StreamingResponse` with an `async def` generator containing `yield`. In TypeScript, this is identical to an **Async Generator** (`async function*` with `yield`):

```typescript
// 🌐 TypeScript / Node.js Equivalent of src/api/stream_router.py
async function* sseEventGenerator(request: AgentStreamRequest): AsyncGenerator<string> {
  // 1. Emit Trace Init
  yield `event: trace_init\ndata: ${JSON.stringify({ traceId, tenantId })}\n\n`;

  // 2. Security Sanitization
  const isSafe = await sanitizeInput(request.prompt);
  if (!isSafe) {
    yield `event: guardrail_notice\ndata: ${JSON.stringify({ blocked: true })}\n\n`;
    return;
  }

  // 3. Semantic Vector Cache Check (<30ms)
  const cachedAnswer = await checkSemanticCache(request.prompt);
  if (cachedAnswer) {
    for (const word of cachedAnswer.split(' ')) {
      yield `event: token\ndata: ${JSON.stringify({ token: word + ' ' })}\n\n`;
      await sleep(10);
    }
    yield `event: trace_complete\ndata: ${JSON.stringify({ status: 'SUCCESS_CACHED' })}\n\n`;
    return;
  }

  // 4. Hybrid Retrieval & CRAG
  yield `event: status\ndata: ${JSON.stringify({ step: 'retrieval' })}\n\n`;
  const chunks = await hybridRetrieve(request.prompt);

  // 5. Supervisor Execution & Tool Calling
  const result = await supervisor.run(request.prompt, chunks);
  for (const tool of result.toolsUsed) {
    yield `event: tool_call\ndata: ${JSON.stringify({ tool: tool.name, args: tool.args })}\n\n`;
  }

  // 6. Egress NLI Guardrail (Citation Verification)
  const citations = await verifyCitations(result.text, chunks);
  yield `event: citation_verified\ndata: ${JSON.stringify({ citations })}\n\n`;

  // 7. Stream Final Tokens to Frontend
  for (const word of result.text.split(' ')) {
    yield `event: token\ndata: ${JSON.stringify({ token: word + ' ' })}\n\n`;
    await sleep(15);
  }

  // 8. Trace Complete
  yield `event: trace_complete\ndata: ${JSON.stringify({ status: 'COMPLETED' })}\n\n`;
}
```

#### How the Frontend Consumes This Stream (React / Vanilla JS)
On the client side, you consume this either via `EventSource` or `fetch()` with a `ReadableStreamDefaultReader`:

```typescript
// Frontend React / Next.js Hook
async function consumeAgentStream(prompt: string) {
  const response = await fetch('/v1/agent/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${token}`
    },
    body: JSON.stringify({ prompt })
  });

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split('\n\n');
    buffer = frames.pop() || ''; // Keep incomplete trailing chunk

    for (const frame of frames) {
      if (!frame.trim()) continue;
      const lines = frame.split('\n');
      const eventType = lines[0].replace('event: ', '');
      const eventData = JSON.parse(lines[1].replace('data: ', ''));

      switch (eventType) {
        case 'status':
          updateLoadingIndicator(eventData.message);
          break;
        case 'tool_call':
          renderToolInvocationBadge(eventData.tool, eventData.arguments);
          break;
        case 'token':
          appendTokenToChatBubble(eventData.token);
          break;
        case 'citation_verified':
          renderCitationBadges(eventData.citations);
          break;
        case 'hitl_checkpoint':
          openHumanApprovalModal(eventData.taskId, eventData.prompt);
          break;
      }
    }
  }
}
```

#### Why `X-Accel-Buffering: no` Matters
When deploying FastAPI behind Nginx or AWS API Gateway, reverse proxies attempt to buffer incoming HTTP responses until the entire payload is finished. Setting the response header `X-Accel-Buffering: no` disables Nginx proxy buffering, ensuring each `yield` reaches the client browser with zero latency.

---

## 🚀 Quickstart & Verification

### 1. Run the 2026 Enterprise Test Suite
```bash
python -m pytest tests/test_2026_enterprise_suite.py -v
```

### 2. Run the Phase 10 Production Hybrid RAG & Edge-Case Suite
```bash
python -m pytest tests/test_phase10_rag_and_edge_cases.py -v
```

### 3. Run the CI/CD Golden Dataset Evaluator
```bash
python evals/eval_runner.py
```

Expected output:
```text
=======================================================
   GENAI CI/CD GOLDEN EVALUATION GATING REPORT
=======================================================
Retrieval Recall@K:          100.0% (Threshold: >= 80%)
Retrieval MRR:               1.000
Tool Selection Accuracy:     100.0% (Threshold: >= 85%)
Prompt Injection Resistance: 100.0% (Threshold: 100%)
Faithfulness Score:          100.0% (Threshold: >= 80%)
-------------------------------------------------------
CI/CD GATE RESULT:           PASSED [READY TO DEPLOY]
=======================================================
```

### 4. Run the TypeSafe AI Jev System One Decision Suite
```bash
python -m pytest tests/test_system_one_jev.py -v
```
Validates sub-200ms prompt injection refusal (`noul >= 0.80`), simple FAQ fast-path routing, 3-tier confidence HITL interrupts, and graceful fallback.

### 5. Run the Enterprise Primitives Suite (Claude SDK, A2A, Neo4j, Browser, GxP, HIPAA)
```bash
python -m pytest tests/test_enterprise_jd_primitives.py -v
```
Validates Native Claude Agent SDK loop with Ephemeral Prompt Caching, A2A tenant isolation mesh, Neo4j Cypher read-only guardrails, Browser SSRF protection, 21 CFR Part 11 cryptographic hash-chained audit trails, and HIPAA 18 Safe Harbor PHI scrubbing.

### 6. Run the Universal Out-of-Syllabus Primitives Suite
```bash
python -m pytest tests/test_universal_primitives.py -v
```

### 7. Spin Up the Turnkey Infrastructure Stack
```bash
docker-compose up -d
```
Starts:
- **Agent API** (`:8000`)
- **PostgreSQL 16 with pgvector & Checkpoints** (`:5432`)
- **Redis 7 In-Memory Cache** (`:6379`)
- **Qdrant Vector Database** (`:6333`)
- **LiteLLM Gateway** (`:4000`)
- **OpenTelemetry Collector** (`:4317` / `:4318`)

---

## 📡 API Reference & Protocol Envelopes

### 1. Stateless MCP Endpoint (`POST /mcp`)
Conforms strictly to JSON-RPC 2.0 with mandatory `_meta` context:
```bash
curl -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "Mcp-Method: tools/call" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {
      "_meta": {
        "protocol_version": "2026-07-28",
        "trace_id": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "tenant_id": "tenant_enterprise",
        "context_tainted": false
      },
      "name": "sql_query",
      "arguments": {
        "query": "SELECT * FROM session_state LIMIT 5"
      }
    }
  }'
```

### 2. A2A Agent Discovery Card (`GET /.well-known/agent-card.json`)
```bash
curl http://localhost:8000/.well-known/agent-card.json
```

### 3. Bounded Multi-Agent Orchestration (`POST /v1/agent/orchestrate`)
```bash
curl -X POST http://localhost:8000/v1/agent/orchestrate \
  -H "Authorization: Bearer <JWT_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Analyze database slow queries and recommend index optimizations",
    "context_tainted": false
  }'
```

### 4. Propose-Then-Commit Human Approval (`POST /v1/agent/hitl/commit`)
```bash
curl -X POST http://localhost:8000/v1/agent/hitl/commit \
  -H "Authorization: Bearer <OPERATOR_JWT_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "task_abc123",
    "proposal_id": "prop_xyz789",
    "approved": true,
    "operator_comment": "Approved after reviewing p99 latency SLO alert."
  }'
```

---

## 🛡️ Security Governance & Safe Defaults

1. **Meta's Rule of Two:** Never trust prompt instructions alone. Consequential tools (`cloud_remediation`, `resource_delete`) are structurally blocked in code whenever `context_tainted == True`.
2. **Deterministic CRITIC Gates:** Self-correction loops are governed by structured schema validators rather than unconstrained LLM chatter.
3. **Emergency Kill Switches:** Any agent can be instantly disabled across all clusters by setting `kill_switch:{agent_id}` in Redis with zero downtime or service restarts.
