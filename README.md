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
- **Linux-style `skills.d/` Loader:** Scans `skills.d/<skill-name>/SKILL.md` at startup, validates YAML frontmatter (`name`, `description`, `required_scopes`, `allowed_roles`).
- **3-Level Progressive Disclosure:**
  - **Level 1 (Catalog):** Injects only lightweight `name` + `description` metadata into the system prompt catalog, saving context window space.
  - **Level 2 (Instructions):** Discloses full SOP instructions dynamically only when an authorized agent invokes the skill.
  - **Level 3 (Execution):** Executes specialized scripts in `scripts/` inside the hardened sandbox.
- **Starter Skills Included:**
  - `skills.d/sql-analytics/SKILL.md`: Tenant-scoped SQL optimization and index diagnostics.
  - `skills.d/cloud-remediation/SKILL.md`: Cloud incident remediation, container restarts, and safe rollbacks.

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

---

## 📂 Repository Directory Layout

```text
prod-ready-ai/
├── control_plane/                     # Multi-Agent Control Plane & Governance
│   ├── policy_engine.py               # RBAC, Meta's Rule of Two, Kill Switch, Cost Caps
│   └── agents/                        # GitOps Declarative Agent Manifests
│       ├── supervisor.yaml
│       ├── sql_analyst.yaml
│       └── remediation_agent.yaml
├── skills.d/                          # Drop-In Skills Architecture
│   ├── sql-analytics/                 # SQL SOP & Analysis Script
│   │   ├── SKILL.md
│   │   └── scripts/explain_query.py
│   └── cloud-remediation/             # SRE Remediation & Rollback SOP
│       ├── SKILL.md
│       └── scripts/rollback_cluster.py
├── skills/
│   └── loader.py                      # 3-Level Progressive Disclosure Loader
├── rag/                               # Production Hybrid RAG Subsystem
│   ├── ingest.py                      # Contextual Chunking & SHA-256 Deduplication
│   ├── retriever.py                   # Dense + BM25 Sparse Search + RRF (k=60) + ACL Gate
│   ├── reranker.py                    # Cross-Encoder Top-5 Re-Ranking
│   └── semantic_cache.py              # Redis Cosine Semantic Cache with Citation Verification
├── gateway/                           # Resilient LLM Gateway Layer
│   ├── router.py                      # Primary/Fallback Routing & Circuit Breakers
│   ├── structured.py                  # Pydantic v2 Constrained Structured Outputs
│   ├── parallel.py                    # Safe Parallel Tool Execution with Timeouts
│   ├── stream_accumulator.py          # Atomic Stream Delta Accumulation
│   ├── consensus.py                   # High-Stakes Confidence-Weighted Majority Voting
│   └── jev.py                         # Jev System-One Decision Engine (Choice, Score, Noul)
├── mcp/                               # Stateless MCP Server (2026-07-28 Spec)
│   ├── protocol.py                    # JSON-RPC 2.0 Types, _meta, and MRTR Schemas
│   ├── server.py                      # POST /mcp, server/discover, Sampling Rejection
│   ├── client.py                      # Stateless MCP Client with Dual-Era Fallback
│   ├── tools.py                       # Model-controlled tools with SHA-256 hash pinning
│   ├── resources.py                   # App-controlled read-only URIs with TTL
│   └── prompts.py                     # User-controlled prompt templates
├── hooks/                             # Deterministic Lifecycle Hooks
│   ├── pre_tool.py                    # JIT Auth & Meta's Rule of Two
│   ├── post_tool.py                   # PII Scrubbing & Exfiltration Defense
│   ├── observation_masker.py          # >3,000 Char Masking & Redis Reference Store
│   ├── hitl.py                        # Propose-Then-Commit HITL with Auto-Rollback
│   └── lifecycle.py                   # PreToolUse -> Tool -> PostToolUse Pipeline
├── security/                          # Security & Ingress Guardrails
│   └── quarantined_reader.py          # Dual-LLM Quarantined Reader & XML Spotlighting
├── agents/                            # Multi-Agent Execution Engine
│   ├── blackboard.py                  # Typed Blackboard State (Scoped Domain Keys)
│   ├── rewoo_planner.py               # ReWOO Dependency Planner (#E1) & Critic Gate
│   ├── orchestrator.py                # Bounded Multi-Agent Control Loop
│   └── langgraph_orchestrator.py      # LangGraph Cyclic StateGraph Engine with Checkpointing
├── registry/                          # Central Agent & Tool Registry
│   ├── registry.yaml                  # Pinned Tool Schemas & MCP Server Records
│   └── registry_service.py            # Rug-Pull Defense & Top-K Semantic Discovery
├── core/                              # Persistence & Telemetry
│   ├── checkpointer.py                # PostgreSQL & Redis Durable Checkpointing
│   └── telemetry.py                   # OTel GenAI Tracing & FinOps Cost Calculation
├── evals/                             # Golden Evaluation Benchmark Harness
│   ├── golden_dataset.json            # Curated golden benchmark test cases
│   └── eval_runner.py                 # CI/CD Gating Runner (Recall, Accuracy, Injection)
├── infra/                             # Infrastructure Configurations
│   ├── litellm_config.yaml            # LiteLLM Model Routing & Budgets
│   ├── otel-collector-config.yaml     # OpenTelemetry Collector Pipelines
│   └── sandbox-compose.yml            # Hardened Sandbox Container Profile
├── public/
│   └── .well-known/agent-card.json    # A2A v1.0 Agent Discovery Card
├── src/                               # Existing Core Platform Runtime & Routers
│   ├── main.py                        # FastAPI Lifespan & Route Mounting
│   ├── config.py                      # Application Settings
│   ├── api/                           # SSE Streaming, Billing, and Eval Routers
│   ├── core/                          # DB Manager, Redis Client, Qdrant Store
│   └── retrieval/                     # Hybrid Search, Knowledge Graph, Rerankers
├── tests/
│   ├── test_2026_enterprise_suite.py  # 11 Unit/Integration Tests covering All 8 Layers
│   └── test_suite.py                  # Regression Test Suite
├── Dockerfile                         # Multi-Stage Non-Root Production Image
├── docker-compose.yml                 # Turnkey Local/Staging Infrastructure Stack
└── .env.example                       # Documented Environment Variables Template
```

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

### 3. Spin Up the Turnkey Infrastructure Stack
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
