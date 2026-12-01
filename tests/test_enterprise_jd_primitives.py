"""
Unit and Integration Tests for Newly Implemented Enterprise JD Primitives:
1. Native Claude Agent SDK Runner
2. Agent-to-Agent (A2A) Interoperability Protocol
3. Enterprise Neo4j GraphRAG with Cypher AST Guardrails
4. Browser & Web Extraction Tool with SSRF Protection
5. 21 CFR Part 11 GxP Immutable Audit Trail
6. HIPAA 18-Element Safe Harbor PHI Sanitizer
"""

import pytest
import pytest_asyncio

# 1. Native Claude Agent SDK Runner Tests
@pytest.mark.asyncio
async def test_native_claude_agent_runner():
    from agents.claude_agent_runner import NativeClaudeAgentRunner

    runner = NativeClaudeAgentRunner(model="claude-3-7-sonnet-20250219")

    # Verify tool formatting with Anthropic prompt caching
    sample_tools = [
        {"function": {"name": "tool_a", "description": "desc_a", "parameters": {}}},
        {"function": {"name": "tool_b", "description": "desc_b", "parameters": {}}}
    ]
    formatted = runner.format_anthropic_tools(sample_tools, enable_caching=True)
    assert len(formatted) == 2
    assert "cache_control" not in formatted[0]
    assert formatted[1]["cache_control"] == {"type": "ephemeral"}

    # Run agent loop in simulated mode
    state = {
        "user_role": "admin",
        "tenant_id": "tenant_claude",
        "user_id": "user_c",
        "loaded_tool_names": []
    }
    result = await runner.run("search for python tools", state=state)
    assert result.turns >= 1
    assert result.stop_reason in ["end_turn", "tool_use"]
    assert result.prompt_tokens_cached > 0
    assert "loaded_tool_names" in result.state_delta


# 2. Agent-to-Agent (A2A) Protocol Tests
@pytest.mark.asyncio
async def test_a2a_protocol_tenant_isolation_and_peer_auth():
    from agents.a2a_protocol import A2AMessageRouter, A2AMessageEnvelope, A2AIntent

    router = A2AMessageRouter()

    # Agent A in Tenant 1
    async def handler_a(env: A2AMessageEnvelope) -> A2AMessageEnvelope:
        return A2AMessageEnvelope(
            tenant_id=env.tenant_id,
            sender_agent_id="agent_a",
            recipient_agent_id=env.sender_agent_id,
            intent=A2AIntent.TASK_RESULT,
            payload={"status": "completed_by_a"}
        )

    # Agent B in Tenant 1
    async def handler_b(env: A2AMessageEnvelope) -> A2AMessageEnvelope:
        return A2AMessageEnvelope(
            tenant_id=env.tenant_id,
            sender_agent_id="agent_b",
            recipient_agent_id=env.sender_agent_id,
            intent=A2AIntent.TASK_RESULT,
            payload={"status": "completed_by_b"}
        )

    # Agent C in Tenant 2 (Different tenant)
    async def handler_c(env: A2AMessageEnvelope) -> A2AMessageEnvelope:
        return A2AMessageEnvelope(
            tenant_id=env.tenant_id,
            sender_agent_id="agent_c",
            recipient_agent_id=env.sender_agent_id,
            intent=A2AIntent.TASK_RESULT,
            payload={"status": "completed_by_c"}
        )

    router.register_agent("agent_a", "tenant_1", "sql_specialist", ["sql_query"], ["agent_b"], handler_a)
    router.register_agent("agent_b", "tenant_1", "rag_specialist", ["rag_search"], ["agent_a"], handler_b)
    router.register_agent("agent_c", "tenant_2", "remediation", ["restart"], ["*"], handler_c)

    # Legitimate A2A communication within Tenant 1
    msg1 = A2AMessageEnvelope(
        tenant_id="tenant_1",
        sender_agent_id="agent_a",
        recipient_agent_id="agent_b",
        intent=A2AIntent.DELEGATE_TASK,
        payload={"query": "find customer policy"}
    )
    res1 = await router.send_message(msg1)
    assert res1.intent == A2AIntent.TASK_RESULT
    assert res1.payload.get("status") == "completed_by_b"

    # Cross-tenant attack blocked: agent_a (tenant_1) -> agent_c (tenant_2)
    cross_tenant_msg = A2AMessageEnvelope(
        tenant_id="tenant_1",
        sender_agent_id="agent_a",
        recipient_agent_id="agent_c",
        intent=A2AIntent.DELEGATE_TASK,
        payload={"attack": "cross-tenant-leak"}
    )
    res2 = await router.send_message(cross_tenant_msg)
    assert res2.intent == A2AIntent.TASK_FAILURE
    assert "Cross-tenant" in res2.payload.get("error", "")

    # Taint propagation check
    tainted_msg = A2AMessageEnvelope(
        tenant_id="tenant_1",
        sender_agent_id="agent_a",
        recipient_agent_id="agent_b",
        intent=A2AIntent.DELEGATE_TASK,
        context_tainted=True,
        payload={"data": "untrusted_web_input"}
    )
    res3 = await router.send_message(tainted_msg)
    assert res3.context_tainted is True


# 3. Neo4j GraphRAG with Cypher Guardrails
@pytest.mark.asyncio
async def test_neo4j_graphrag_cypher_guardrails():
    from src.retrieval.neo4j_graphrag import neo4j_graphrag, CypherValidationError

    # 1. Read-only Cypher should succeed
    res = await neo4j_graphrag.execute_cypher("MATCH (n:Microservice) RETURN n.id, n.properties")
    assert res["status"] == "success"
    assert res["record_count"] >= 1

    # 2. Mutating Cypher should be strictly blocked
    mutating_queries = [
        "CREATE (n:BadNode {name: 'hacked'})",
        "MATCH (n) DELETE n",
        "MERGE (n:User {id: 1})",
        "MATCH (n) SET n.compromised = true",
        "MATCH (n) DETACH DELETE n",
        "CALL apoc.load.csv('file:///etc/passwd') YIELD map RETURN map"
    ]
    for q in mutating_queries:
        with pytest.raises(CypherValidationError):
            await neo4j_graphrag.execute_cypher(q)

    # 3. Graph Schema introspection
    schema = await neo4j_graphrag.get_graph_schema()
    assert "Microservice" in schema["node_labels"]
    assert "PERSISTS_TO" in schema["relationship_types"]

    # 4. Multi-hop traversal
    traversal = await neo4j_graphrag.traverse_subgraph("Service:PaymentGateway", max_depth=2)
    assert len(traversal["connected_nodes"]) >= 2


# 4. Browser & Web Extraction with SSRF Protection
@pytest.mark.asyncio
async def test_browser_tool_ssrf_and_distillation():
    from src.browser.browser_tool import browser_agent_tool, SSRFViolationError

    # 1. SSRF Attacks must raise SSRFViolationError
    ssrf_targets = [
        "http://localhost:8080/admin",
        "http://127.0.0.1:5000/secret",
        "http://169.254.169.254/latest/meta-data/",  # AWS metadata endpoint
        "http://10.0.0.1/internal",
        "http://192.168.1.1/router"
    ]
    for target in ssrf_targets:
        with pytest.raises(SSRFViolationError):
            await browser_agent_tool.fetch_and_distill(target)

    # 2. Valid external URL extraction
    result = await browser_agent_tool.fetch_and_distill("https://docs.enterprise.org/spec")
    assert result.status_code == 200
    assert result.tainted is True  # External content is tainted
    assert "Welcome to Cloud Systems Documentation" in result.content
    assert len(result.links) >= 1


# 5. 21 CFR Part 11 GxP Immutable Audit Trail
def test_gxp_audit_trail_cryptographic_integrity():
    from src.compliance.gxp_audit_trail import GxPAuditTrail

    audit = GxPAuditTrail(secret_signing_key="unit_test_signing_key_42")

    # Log 3 sequential events
    e1 = audit.log_event("operator_john", "agent_sql", "tenant_pharma", "tool_execution", {"query": "SELECT * FROM clinical_trials"})
    e2 = audit.log_event("operator_john", "agent_rag", "tenant_pharma", "model_inference", {"tokens": 450}, model_lineage={"model": "claude-3-7-sonnet", "seed": 42})
    e3 = audit.log_event("operator_mary", "supervisor", "tenant_pharma", "hitl_approval", {"decision": "APPROVED", "blast_radius": "low"})

    assert audit.chain_length == 3
    assert e2.previous_hash == e1.current_hash
    assert e3.previous_hash == e2.current_hash

    # Validate chain passes integrity
    valid, err = audit.verify_chain_integrity()
    assert valid is True
    assert err is None

    # Tampering test: Modify event data in e2
    e2.event_data["tokens"] = 999999  # Malicious alteration
    valid_tampered, err_tampered = audit.verify_chain_integrity()
    assert valid_tampered is False
    assert "Data tampering detected at sequence #2" in err_tampered


# 6. HIPAA 18-Element PHI Sanitizer
def test_hipaa_safe_harbor_sanitization():
    from src.compliance.hipaa_sanitizer import hipaa_sanitizer

    raw_medical_text = (
        "Patient Alice Smith, SSN: 123-45-6789, was admitted on 03/15/2026 at General Hospital, "
        "ZIP: 90210. Assigned MRN: MRN-9876543, Health Insurance Member ID: POLICY-99887766. "
        "Contact: 555-123-4567, email: alice.smith@example.com. "
        "Implant device: PACEMAKER-ID: SN883344. IP address logged: 192.168.1.50."
    )

    result = hipaa_sanitizer.sanitize(raw_medical_text)
    assert result.phi_detected is True
    assert result.redactions_count >= 8

    # Ensure sensitive PHI tokens are sanitized
    assert "123-45-6789" not in result.sanitized_text
    assert "[REDACTED_SSN]" in result.sanitized_text

    assert "MRN-9876543" not in result.sanitized_text
    assert "[REDACTED_MRN]" in result.sanitized_text

    assert "POLICY-99887766" not in result.sanitized_text
    assert "[REDACTED_HEALTH_PLAN_ID]" in result.sanitized_text

    assert "alice.smith@example.com" not in result.sanitized_text
    assert "[REDACTED_EMAIL]" in result.sanitized_text

    assert "555-123-4567" not in result.sanitized_text
    assert "[REDACTED_PHONE]" in result.sanitized_text

    assert "03/15/2026" not in result.sanitized_text
    assert "[REDACTED_DATE]" in result.sanitized_text
