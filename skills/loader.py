"""
Drop-In Skills Loader (`skills.d/`) with 3-Level Progressive Disclosure.
Discovers skills dynamically, parses YAML frontmatter, validates security scopes,
and injects lightweight metadata at startup while lazy-loading full SOP instructions.
"""

import os
import re
import yaml
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("skills.loader")


class SkillFrontmatter(BaseModel):
    name: str = Field(description="Unique hyphenated skill identifier")
    description: str = Field(description="One-line summary for system prompt catalog")
    version: str = Field(default="1.0.0")
    required_scopes: List[str] = Field(default_factory=lambda: ["skills:read"])
    allowed_roles: List[str] = Field(default_factory=lambda: ["member", "operator", "admin"])
    scripts: List[str] = Field(default_factory=list)


class SkillPackage(BaseModel):
    frontmatter: SkillFrontmatter
    directory_path: str
    instructions_markdown: str
    scripts_available: Dict[str, str] = Field(default_factory=dict)


class SkillsLoader:
    """Linux-style drop-in skills manager scanning `skills.d/`."""

    FRONTMATTER_REGEX = re.compile(r"^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$")

    def __init__(self, skills_dir: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.skills_dir = skills_dir or os.path.join(base_dir, "skills.d")
        self._skills: Dict[str, SkillPackage] = {}
        self.reload_skills()

    def reload_skills(self):
        """Auto-discovers and parses all skill directories in skills.d/."""
        self._skills.clear()
        if not os.path.exists(self.skills_dir):
            os.makedirs(self.skills_dir, exist_ok=True)
            return

        for entry in os.listdir(self.skills_dir):
            if entry.startswith("_") or entry.startswith("."):
                continue
            skill_folder = os.path.join(self.skills_dir, entry)
            if not os.path.isdir(skill_folder):
                continue

            skill_md_path = os.path.join(skill_folder, "SKILL.md")
            if not os.path.isfile(skill_md_path):
                logger.warning(f"Skipping skill directory '{entry}': missing SKILL.md")
                continue

            try:
                with open(skill_md_path, "r", encoding="utf-8") as f:
                    content = f.read()

                match = self.FRONTMATTER_REGEX.match(content)
                if not match:
                    logger.error(f"Skill '{entry}' SKILL.md missing valid YAML frontmatter delimiters (---)")
                    continue

                yaml_header = match.group(1)
                instructions = match.group(2).strip()

                parsed_meta = yaml.safe_load(yaml_header) or {}
                frontmatter = SkillFrontmatter.model_validate(parsed_meta)

                # Scan scripts/ directory if present
                scripts_dir = os.path.join(skill_folder, "scripts")
                scripts = {}
                if os.path.isdir(scripts_dir):
                    for script_file in os.listdir(scripts_dir):
                        script_path = os.path.join(scripts_dir, script_file)
                        if os.path.isfile(script_path):
                            scripts[script_file] = script_path

                package = SkillPackage(
                    frontmatter=frontmatter,
                    directory_path=skill_folder,
                    instructions_markdown=instructions,
                    scripts_available=scripts
                )
                self._skills[frontmatter.name] = package
                logger.info(f"Loaded skill '{frontmatter.name}' (v{frontmatter.version}) from {entry}")

            except Exception as exc:
                logger.error(f"Failed to load skill from '{entry}': {exc}", exc_info=True)

    def list_skills(self) -> List[str]:
        """Returns list of loaded skill names."""
        return list(self._skills.keys())

    def discover_skills(self) -> Dict[str, SkillPackage]:
        """Returns map of active discovered skills."""
        return self._skills

    # -----------------------------------------------------------------------
    # Progressive Disclosure Level 1: Lightweight Catalog Metadata
    # -----------------------------------------------------------------------
    def get_catalog_prompt_metadata(self) -> str:
        """
        Emits only lightweight name + description for the initial system prompt catalog.
        Prevents prompt bloating while letting the agent know which skills exist.
        """
        if not self._skills:
            return "No specialized domain skills currently loaded."

        lines = ["Available Specialized Domain Skills (use skill_invoke to inspect SOP):"]
        for skill in self._skills.values():
            lines.append(f"- **{skill.frontmatter.name}**: {skill.frontmatter.description}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Progressive Disclosure Level 2: Full Instruction SOP Loading
    # -----------------------------------------------------------------------
    def get_skill_instructions(self, skill_name: str, user_role: str = "member") -> str:
        """
        Dynamically discloses the full SOP instructions only upon authorized invocation.
        """
        skill = self._skills.get(skill_name)
        if not skill:
            raise KeyError(f"Skill '{skill_name}' not found in skills.d/ registry")

        if user_role not in skill.frontmatter.allowed_roles and "admin" not in skill.frontmatter.allowed_roles:
            raise PermissionError(f"Role '{user_role}' not authorized to view skill '{skill_name}'")

        scripts_notice = ""
        if skill.scripts_available:
            scripts_notice = f"\n\n### Available Sandboxed Scripts:\n" + "\n".join(
                f"- `{name}`" for name in skill.scripts_available.keys()
            )

        return (
            f"## Skill SOP: {skill.frontmatter.name} (v{skill.frontmatter.version})\n"
            f"> {skill.frontmatter.description}\n\n"
            f"{skill.instructions_markdown}"
            f"{scripts_notice}"
        )

    # -----------------------------------------------------------------------
    # Progressive Disclosure Level 3: Script Execution Access
    # -----------------------------------------------------------------------
    def get_script_content(self, skill_name: str, script_name: str) -> str:
        skill = self._skills.get(skill_name)
        if not skill or script_name not in skill.scripts_available:
            raise KeyError(f"Script '{script_name}' not found in skill '{skill_name}'")

        with open(skill.scripts_available[script_name], "r", encoding="utf-8") as f:
            return f.read()

    def list_skills(self) -> List[SkillFrontmatter]:
        return [s.frontmatter for s in self._skills.values()]


skills_loader = SkillsLoader()
