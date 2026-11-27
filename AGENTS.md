# AGENTS.md — Repository Contract & Architectural Invariants

> **Audience:** Autonomous AI coding agents, maintainers, and system engineers working on `prod-ready-ai`.  
> **Effective Specification:** 2026 Production Multi-Agent & Stateless MCP Standard.

---

## 🏛️ 1. Core Architectural Invariants

Every agent modifying or adding code in this codebase MUST uphold the following architectural rules:

1. **Stateless MCP Protocol (2026-07-28 Spec):**
   * All tool invocations MUST enter through the `POST /mcp` JSON-RPC 2.0 gateway.
   * `params._meta` is mandatory and MUST contain: `protocol_version: "2026-07-28"`, `trace_id`, `tenant_id`, and `context_tainted`.
   * **Zero In-Memory Session State:** Servers must never store session buffers in local process RAM. Horizontal autoscaling relies on pure stateless execution.
   * Mutating tools MUST require client-generated `idempotency_key` backed by Redis `SETNX`.
   * Pinned SHA-256 tool schema hashes in `registry/registry.yaml` MUST match live tool signatures to block metadata rug-pulls.

2. **Zero Server-to-Client `sampling` Calls:**
   * Server-to-client `sampling/createMessage` calls are **strictly forbidden**.
   * All requests for clarification or missing arguments MUST return a stateless Multi Round-Trip Request (MRTR):
     ```json
     {"resultType": "input_required", "inputRequests": [{"field_name": "...", "field_type": "...", "description": "..."}]}
     ```

3. **Meta's Rule of Two:**
   * Deterministic code in `hooks/pre_tool.py` MUST strictly block any consequential tool (write/delete/network egress) whenever `context_tainted == True`.
   * Never rely on prompt instructions alone to uphold safety invariants.

4. **Dual-LLM Quarantined Ingestion:**
   * External untrusted text (web scraping, emails, third-party attachments) MUST pass through `security/quarantined_reader.py`.
   * Hidden HTML/CSS tags (`display:none`, `<script>`, `aria-hidden`) MUST be stripped, wrapped in randomized XML spotlighting delimiters, and parsed by a zero-tool model with `context_tainted: True`.

5. **Typed Blackboard State:**
   * Specialist agents read and write strictly scoped domain keys (`sql`, `rag`, `remediation`, `scratchpad`) in `agents/blackboard.py`.
   * Do NOT pass raw, uncompressed chat histories across sub-agent boundaries.

6. **Propose-Then-Commit HITL with Auto-Rollback:**
   * High-risk mutating tools MUST produce a `ComprehensiveHITLProposal` specifying `permissions_touched`, `blast_radius`, `idempotency_key`, and `rollback_handler`.
   * On operator approval, live JIT authorization (`operator` or `admin`) MUST be re-verified before committing.
   * If post-commit verification fails, the registered `rollback_handler` MUST fire automatically.

7. **Production Hybrid RAG Subsystem (`rag/`):**
   * Chunking MUST attach contextual document headers: `[Document: {title} | Section: {header} | Tenant: {tenant_id}]`.
   * Search MUST execute dense embeddings + sparse BM25 merged via Reciprocal Rank Fusion ($k=60$) with pre-filtered tenant isolation and RBAC ACLs.
   * Cross-encoder reranking MUST prune top-20 candidates down to top-3/5 high-precision passages.
   * Semantic caching (`similarity >= 0.95`) MUST enforce verifiable source-chunk citations (`[chunk_id]`).

---

## 🚫 2. Forbidden Patterns

* ❌ **NO In-Memory Session Affinity:** Never use in-memory dictionaries or globals to track active conversational sessions in MCP handlers.
* ❌ **NO Raw Vendor SDK Calls:** Never invoke OpenAI, Anthropic, or external providers directly in business logic. Always route through `gateway/router.py` (`LLMGateway`) to inherit circuit breakers, retry jitter, and model failover.
* ❌ **NO Unchecked Mutating Actions:** Never allow a tool with `is_mutating: True` to execute without an `idempotency_key` and JIT auth check.
* ❌ **NO Direct Untrusted Ingestion:** Never inject raw external web page contents or emails directly into the main reasoning LLM context without passing through `quarantined_reader.extract_safe_content()`.
* ❌ **NO Placeholder TODOs:** All production paths must be fully implemented, typed with Pydantic v2, and covered by automated test suites.

---

## 🧪 3. Verification & Test Commands

Before committing any changes, agents must run the following test commands and verify that all test suites pass with zero errors:

```bash
# 1. Run the 2026 Enterprise Architectural Test Suite
python -m pytest tests/test_2026_enterprise_suite.py -v

# 2. Run the CI/CD Golden Dataset Evaluation Runner
python evals/eval_runner.py

# 3. Run the Regression Test Suite
python -m pytest tests/test_suite.py -k "test_step2_security_sanitization_and_rbac" -v
```

---

## 📂 4. Module Map & Invocation Sequence Reference

The calling and invocation sequence across modules proceeds deterministically in the order below (see [README.md](file:///D:/Projects/prod-ready-ai/README.md#end-to-end-directory-invocation-sequence-diagram) for the full Mermaid sequence diagram and reference matrix):

| Invocation Step | Module Directory | Architectural Responsibility |
| :---: | :--- | :--- |
| **Step 1** | `src/api/` | Ingress FastAPI SSE streaming and REST endpoints with W3C `traceparent` propagation. |
| **Step 2** | `security/` | Dual-LLM Quarantined Reader with XML spotlighting, hidden HTML/CSS sanitization, and context tainting. |
| **Step 3** | `control_plane/` | Policy engine, Redis kill switches (`kill_switch:{agent_id}`), session token/cost caps, GitOps agent manifests (`control_plane/agents/*.yaml`). |
| **Step 4** | `skills.d/` & `skills/` | Drop-in domain SOPs (`SKILL.md`) with 3-level progressive disclosure loader (Catalog $\to$ Instructions $\to$ Sandboxed Execution). |
| **Step 5** | `agents/` | Typed Blackboard state (`agents/blackboard.py`), ReWOO DAG planner (`#E1`, `#E2`), deterministic CRITIC gate, supervisor orchestrator. |
| **Step 6** | `hooks/` | PreTool (JIT Auth, Meta's Rule of Two), PostTool (PII redaction, image stripping), Observation Masking, HITL Auto-Rollback. |
| **Step 7** | `mcp/` | Stateless MCP server (`POST /mcp`), `server/discover`, MRTR handling, Redis `SETNX` idempotency, dual-era client. |
| **Step 8** | `registry/` | Unified Agent & MCP Tool registry with pinned SHA-256 schema hashes for rug-pull defense. |
| **Step 9** | `rag/` | Contextual chunking, Hybrid RRF retrieval ($k=60$), cross-encoder reranking, semantic cache with citation enforcement. |
| **Step 10** | `hooks/` | PostTool PII redaction and Observation Masking (>3,000 characters $\to$ Redis `ref:obs:{uuid}`). |
| **Step 11** | `gateway/` | Primary/fallback model routing, circuit breakers, Pydantic v2 structured outputs, parallel executor, consensus engine. |
| **Step 12** | `core/` | Durable checkpointer (PostgreSQL + Redis), OpenTelemetry distributed tracing, and FinOps cost tracking. |
