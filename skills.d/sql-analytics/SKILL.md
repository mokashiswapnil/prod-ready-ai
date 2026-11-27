---
name: sql-analytics
description: Standard operating procedure for tenant-scoped SQL optimization, query plan auditing, and index diagnosis.
version: 1.2.0
required_scopes:
  - analytics:read
allowed_roles:
  - member
  - operator
  - admin
scripts:
  - explain_query.py
---

# SQL Analytics & Optimization SOP

This SOP governs how specialized SQL agents perform relational query diagnostics against PostgreSQL without risking full table locks or cross-tenant data leakage.

## Step-by-Step Procedure

1. **Verify Tenant Scoping Invariant:**
   - Every SQL statement MUST include an explicit `WHERE tenant_id = :tenant_id` predicate.
   - Cross-tenant queries are blocked unconditionally by the database and JIT gate.

2. **Generate Query Plan:**
   - Prepend `EXPLAIN (ANALYZE, BUFFERS)` to the targeted read query.
   - If cost estimate > 10,000 units or sequential scans exceed 1,000 rows, recommend a partial B-Tree or BRIN index.

3. **Propose-Then-Commit for DDL Mutations:**
   - Any `CREATE INDEX` or schema mutation MUST transition into a `Propose-Then-Commit` HITL checkpoint.
   - Never run DDL concurrently without explicit human administrator approval.

4. **Observation Masking:**
   - Large result sets exceeding 10 rows must be aggregated into percentile metrics (p50, p95, p99) or masked via reference ID.
