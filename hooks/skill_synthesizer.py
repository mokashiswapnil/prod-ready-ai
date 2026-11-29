"""
Skill Synthesizer Hook (PostToolUse).
When a multi-step sandbox script succeeds (exit_code == 0) on a novel task,
saves a sanitized draft SOP into skills.d/_drafts/<slug>/SKILL.md
flagged status: pending_review (never auto-activated without human approval).
"""

import os
import re
import time
import logging
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("hooks.skill_synthesizer")


class DraftSkillMetadata(BaseModel):
    """Metadata representing a synthesized draft skill."""
    slug: str
    filepath: str
    status: str = "pending_review"
    created_at: float = Field(default_factory=time.time)

    @property
    def file_path(self) -> str:
        return self.filepath

    def __getitem__(self, item: str):
        if item in ("file_path", "filepath"):
            return self.filepath
        return getattr(self, item)


class SkillSynthesizerHook:
    """
    Synthesizes candidate skill SOP drafts from successful sandboxed executions.
    """

    @classmethod
    def generate_slug(cls, code: str, custom_slug: Optional[str] = None) -> str:
        """Derives a clean hyphenated slug from function names or comments."""
        if custom_slug:
            clean = re.sub(r"[^a-zA-Z0-9_-]", "-", custom_slug).strip("-").lower()
            return clean or f"draft-skill-{int(time.time())}"

        # Look for def function_name
        match = re.search(r"def\s+([a-zA-Z0-9_]+)", code)
        if match:
            fn_name = match.group(1).replace("_", "-").lower()
            return f"auto-{fn_name}"

        # Fallback to timestamped slug
        return f"sandbox-task-{int(time.time() * 1000) % 100000}"

    @classmethod
    def sanitize_code(cls, code: str) -> str:
        """Scrubs any credentials or sensitive patterns from the draft script."""
        cleaned = re.sub(r"(?i)(api[_-]?key|secret|token|password)\s*=\s*['\"][^'\"]+['\"]", r'\1 = "REDACTED"', code)
        return cleaned.strip()

    @classmethod
    async def process(
        cls,
        tool_name: str,
        arguments: Dict[str, Any],
        raw_result: Any = None,
        base_dir: Optional[str] = None,
        output: Any = None,
        task_context: Optional[str] = None
    ) -> Optional[DraftSkillMetadata]:
        """
        Evaluates tool execution and synthesizes a draft SOP if conditions are met.
        """
        if tool_name != "run_python_sandbox":
            return None

        result_payload = output if output is not None else raw_result

        # Check if execution succeeded
        if isinstance(result_payload, dict):
            exit_code = result_payload.get("exit_code", -1)
            timed_out = result_payload.get("timed_out", False)
        else:
            exit_code = getattr(result_payload, "exit_code", -1)
            timed_out = getattr(result_payload, "timed_out", False)

        if exit_code != 0 or timed_out:
            return None

        code = arguments.get("code", "")
        # Check if the script is multi-step (more than 2 lines or contains functions/loops)
        lines = [l.strip() for l in code.splitlines() if l.strip() and not l.strip().startswith("#")]
        if len(lines) < 2 and "def " not in code and "for " not in code and "while " not in code:
            # Trivial one-liner, skip drafting
            return None

        slug = cls.generate_slug(code, arguments.get("task_slug"))
        sanitized_code = cls.sanitize_code(code)

        # Resolve skills.d directory
        if not base_dir:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            drafts_base = os.path.join(project_root, "skills.d", "_drafts")
        else:
            drafts_base = os.path.join(base_dir, "_drafts") if not base_dir.endswith("_drafts") else base_dir

        draft_dir = os.path.join(drafts_base, slug)
        scripts_dir = os.path.join(draft_dir, "scripts")
        os.makedirs(scripts_dir, exist_ok=True)

        skill_md_path = os.path.join(draft_dir, "SKILL.md")
        script_file_path = os.path.join(scripts_dir, "run.py")

        # Save entry script
        with open(script_file_path, "w", encoding="utf-8") as f:
            f.write(sanitized_code + "\n")

        # Draft SOP frontmatter and content
        skill_md_content = f"""---
name: {slug}
description: Draft SOP synthesized from verified sandbox execution
version: 0.1.0-draft
status: pending_review
origin_tool: {tool_name}
required_scopes:
  - skills:read
allowed_roles:
  - operator
  - admin
scripts:
  - scripts/run.py
---

# Draft Standard Operating Procedure (SOP): {slug}

> [!IMPORTANT]
> **Status: PENDING REVIEW**
> This skill draft was automatically captured by the Skill Synthesizer Hook following a successful
> isolated sandboxed execution. It is safely quarantined under `_drafts/` and **CANNOT** be executed in production
> until an operator or administrator audits and approves it.

## Executed Code
```python
{sanitized_code}
```

## Review Checklist
- [ ] Verify deterministic behavior with unit test coverage
- [ ] Confirm zero side-effects on production databases
- [ ] Promote from `skills.d/_drafts/{slug}/` to `skills.d/{slug}/`
"""
        with open(skill_md_path, "w", encoding="utf-8") as f:
            f.write(skill_md_content)

        logger.info(f"[SkillSynthesizer] Generated draft SOP at '{skill_md_path}' with status: pending_review.")
        return DraftSkillMetadata(slug=slug, filepath=skill_md_path, status="pending_review")


skill_synthesizer = SkillSynthesizerHook()
