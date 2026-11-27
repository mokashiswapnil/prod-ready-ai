---
name: cloud-remediation
description: Automated runbook for triage, safe restarting, traffic shedding, and rollback of microservices under elevated latency.
version: 2.0.0
required_scopes:
  - infra:remediate
allowed_roles:
  - operator
  - admin
scripts:
  - rollback_cluster.py
---

# Cloud Incident Remediation & Rollback SOP

This SOP governs automated remediation procedures for cloud services experiencing degraded health or SLO breaches.

## Remediation Workflow

1. **Verify Severity & Blast Radius:**
   - Check upstream latency percentiles and error rates.
   - If error rate < 5%, attempt graceful container restart.
   - If error rate >= 5%, invoke rollback procedure.

2. **Check Consequential Action & Rule of Two:**
   - Remediations that mutate infrastructure (restart, scale, rollback) require `is_consequential: True`.
   - If the trigger originated from an external unauthenticated webhook (`context_tainted: True`), the action is BLOCKED until human operator approves via HITL.

3. **HITL Propose-Then-Commit:**
   - Any production rollback MUST generate a signed proposal payload, compute an idempotency key, and request human operator sign-off before committing.
