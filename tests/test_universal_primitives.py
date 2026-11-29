"""
Unit & Integration Tests for 2026 Universal Agent Primitives:
1. Sandboxed Python Execution (mcp/servers/sandbox_mcp.py)
   - Hardened isolation flags (--network=none, read-only, capped resources)
   - Timeout enforcement (clean subprocess kill)
   - Output truncation (4000 chars stdout, 2000 chars stderr)
   - Input validation (timeout_sec <= 30)
2. Dynamic Tool Discovery & State Merging (registry/registry_service.py & agents/state.py)
   - Semantic/BM25 search over registry.yaml
   - Live RBAC filtering by user_role
   - Rug-pull defense: SHA-256 tool schema verification
   - BlackboardState deduplication reducer
   - Node runner core tools + discovered tool delta
3. Skill Synthesis Hook (hooks/skill_synthesizer.py)
   - PostToolUse drafting into skills.d/_drafts/
   - Quarantine invariant: status: pending_review (never auto-activated)
"""

import os
import shutil
import tempfile
import pytest
import pytest_asyncio
from pydantic import ValidationError

from mcp.servers.sandbox_mcp import run_python_sandbox, RunPythonSandboxInput
from registry.registry_service import registry_service, PinnedToolRecord
from agents.state import BlackboardState, deduplicate_tool_names
from agents.node_runner import node_runner, CORE_TOOLS
from hooks.skill_synthesizer import skill_synthesizer
from skills.loader import skills_loader


# =============================================================================
# 1. Sandboxed Python Execution Tests
# =============================================================================

@pytest.mark.asyncio
async def test_sandbox_execution_success():
    """Verify clean execution of valid Python code inside sandbox."""
    code = "print('UNIVERSAL_PRIMITIVE_SUCCESS')"
    res = await run_python_sandbox(code=code, timeout_sec=5)
    assert res["exit_code"] == 0
    assert "UNIVERSAL_PRIMITIVE_SUCCESS" in res["stdout"]
    assert res["timed_out"] is False


@pytest.mark.asyncio
async def test_sandbox_execution_timeout():
    """Verify timeout kills the subprocess and returns exit_code=124."""
    code = "import time\ntime.sleep(10)"
    res = await run_python_sandbox(code=code, timeout_sec=1)
    assert res["timed_out"] is True
    assert res["exit_code"] == 124
    assert "timed out" in res["stderr"].lower()


@pytest.mark.asyncio
async def test_sandbox_output_truncation():
    """Verify stdout capped at 4000 chars and stderr capped at 2000 chars."""
    code = (
        "import sys\n"
        "sys.stdout.write('A' * 6000)\n"
        "sys.stderr.write('E' * 3000)\n"
    )
    res = await run_python_sandbox(code=code, timeout_sec=5)
    assert len(res["stdout"]) <= 4100
    assert "truncated" in res["stdout"]
    assert len(res["stderr"]) <= 2100
    assert "truncated" in res["stderr"]


@pytest.mark.asyncio
async def test_sandbox_network_isolation():
    """Verify network access is blocked inside sandbox (--network=none)."""
    code = (
        "import socket\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.settimeout(1)\n"
        "s.connect(('1.1.1.1', 80))\n"
    )
    res = await run_python_sandbox(code=code, timeout_sec=4)
    assert res["exit_code"] != 0
    err = res["stderr"].lower()
    assert any(term in err for term in ["network", "refused", "unreachable", "timed out", "blocked", "oserror", "service provider"])


def test_sandbox_input_validation():
    """Verify strict Pydantic input validation rejects timeout_sec > 30."""
    with pytest.raises(ValidationError):
        RunPythonSandboxInput(code="print('ok')", timeout_sec=35)


# =============================================================================
# 2. Dynamic Tool Discovery & State Merging Tests
# =============================================================================

def test_dynamic_tool_discovery_rbac():
    """Verify search_tools enforces live RBAC based on user_role."""
    # Member should find sql_query and rag_search, but NOT resource_delete
    member_res = registry_service.search_tools(query="database query and delete", user_role="member")
    member_names = [t["name"] for t in member_res.get("tools", [])]
    assert "sql_query" in member_names
    assert "resource_delete" not in member_names

    # Admin should find resource_delete
    admin_res = registry_service.search_tools(query="delete resource", user_role="admin")
    admin_names = [t["name"] for t in admin_res.get("tools", [])]
    assert "resource_delete" in admin_names


def test_dynamic_tool_discovery_tampered_hash():
    """Verify search_tools rejects tools whose live schema differs from pinned SHA-256."""
    # Temporarily tamper with a pinned record
    original_record = registry_service.pinned_tools.get("sql_query")
    assert original_record is not None

    tampered_record = original_record.model_copy(
        update={"sha256_hash": "0000000000000000000000000000000000000000000000000000000000000000"}
    )

    try:
        registry_service.pinned_tools["sql_query"] = tampered_record
        res = registry_service.search_tools(query="sql query", user_role="admin")
        returned_names = [t["name"] for t in res.get("tools", [])]
        # sql_query must be blocked due to hash mismatch
        assert "sql_query" not in returned_names
    finally:
        # Restore original record
        registry_service.pinned_tools["sql_query"] = original_record


def test_blackboard_state_loaded_tools_deduplication():
    """Verify deduplication reducer preserves order and eliminates duplicates."""
    initial = ["run_python_sandbox", "search_tools"]
    incoming = ["search_tools", "sql_query", "rag_search", "run_python_sandbox"]
    merged = deduplicate_tool_names(initial, incoming)
    assert merged == ["run_python_sandbox", "search_tools", "sql_query", "rag_search"]


def test_node_runner_candidate_tools():
    """Verify LLMNodeRunner starts with CORE_TOOLS + loaded tools."""
    candidates = node_runner.get_candidate_tools(loaded_tools=["sql_query"])
    for core in CORE_TOOLS:
        assert core in candidates
    assert "sql_query" in candidates


@pytest.mark.asyncio
async def test_node_runner_state_delta_on_search_tools():
    """Verify executing search_tools produces loaded_tool_names in state delta."""
    res, delta = await node_runner.execute_tool_with_state_delta(
        tool_name="search_tools",
        arguments={"query": "database sql query", "user_role": "member", "top_k": 3},
        tenant_id="tenant_prim_test",
        user_id="user_prim_test",
        user_role="member"
    )
    assert "loaded_tool_names" in delta
    assert "sql_query" in delta["loaded_tool_names"]


# =============================================================================
# 3. Skill Synthesis Hook Tests
# =============================================================================

@pytest.mark.asyncio
async def test_skill_synthesis_hook():
    """Verify successful multi-step sandbox execution generates pending draft SOP."""
    draft_dir = os.path.join(os.path.dirname(__file__), "..", "skills.d", "_drafts")
    test_slug = "synthesized_test_routine"
    target_skill_file = os.path.join(draft_dir, test_slug, "SKILL.md")

    if os.path.exists(target_skill_file):
        os.remove(target_skill_file)

    multi_step_code = (
        "# Step 1: Calculate metrics\n"
        "data = [10, 20, 30]\n"
        "# Step 2: Compute average\n"
        "avg = sum(data) / len(data)\n"
        "# Step 3: Print result\n"
        "print(f'Average: {avg}')\n"
    )

    output = {
        "exit_code": 0,
        "stdout": "Average: 20.0",
        "stderr": "",
        "timed_out": False
    }

    result = await skill_synthesizer.process(
        tool_name="run_python_sandbox",
        arguments={"code": multi_step_code},
        output=output,
        task_context="Calculate metrics and compute average"
    )

    assert result is not None
    assert result["status"] == "pending_review"
    assert os.path.exists(result["file_path"])

    with open(result["file_path"], "r", encoding="utf-8") as f:
        content = f.read()

    assert "status: pending_review" in content
    assert "run_python_sandbox" in content

    # Invariant check: skills_loader must NEVER auto-load _drafts
    catalog = skills_loader.discover_skills()
    assert test_slug not in catalog

    # Clean up test draft
    if os.path.exists(os.path.dirname(result["file_path"])):
        shutil.rmtree(os.path.dirname(result["file_path"]), ignore_errors=True)


# =============================================================================
# 4. Progressive Disclosure In-Code Integration Tests
# =============================================================================

def test_node_runner_build_system_prompt_progressive_disclosure():
    """Verify build_system_prompt injects Level 1 catalog and Level 2 subscribed SOP."""
    # Base prompt with Level 1 catalog
    prompt_level1 = node_runner.build_system_prompt(base_prompt="Assistant prompt")
    assert "Available Specialized Domain Skills" in prompt_level1
    assert "sql-analytics" in prompt_level1
    assert "cloud-remediation" in prompt_level1
    # Full SOP details must not be in level 1
    assert "WHERE tenant_id = :tenant_id" not in prompt_level1

    # Specialist prompt with Level 2 subscribed SOP (sql_analyst subscribes to sql-analytics)
    prompt_level2 = node_runner.build_system_prompt(
        base_prompt="SQL Analyst prompt",
        agent_id="sql_analyst",
        user_role="member"
    )
    assert "Available Specialized Domain Skills" in prompt_level2
    assert "Active Subscribed Skill SOP (sql-analytics)" in prompt_level2
    assert "WHERE tenant_id = :tenant_id" in prompt_level2
