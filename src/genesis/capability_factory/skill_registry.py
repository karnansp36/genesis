"""Dynamic Skill Registry for Genesis / Ziya.

Manages persistent storage, lookup, indexing, and validation status of dynamically
synthesized skills located in `dynamic_skills/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from genesis.capability_factory.models import SkillManifest, SkillStatus

logger = logging.getLogger("genesis.capability_factory.skill_registry")


class SkillRegistry:
    """Persistent catalog and index for all dynamically generated capabilities."""

    def __init__(self, base_skills_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_skills_dir) if base_skills_dir else Path("/home/kalki/aura/dynamic_skills")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, SkillManifest] = {}
        self.reload_from_disk()

    def reload_from_disk(self) -> None:
        """Scan `dynamic_skills/` directory and index all manifest.json files."""
        self._skills.clear()
        if not self.base_dir.exists():
            return

        for manifest_file in self.base_dir.glob("*/manifest.json"):
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                manifest = SkillManifest.from_dict(data)
                self._skills[manifest.name] = manifest
            except Exception as e:
                logger.warning("Failed to load skill manifest from %s: %s", manifest_file, e)

        logger.info("Indexed %d dynamic skills from %s", len(self._skills), self.base_dir)

    def register_skill(
        self,
        manifest: SkillManifest,
        tool_files: dict[str, str] | None = None,
        test_files: dict[str, str] | None = None,
        skill_markdown: str | None = None,
    ) -> Path:
        """Persist a complete new skill bundle to disk and register in memory."""
        skill_dir = self.base_dir / manifest.name
        skill_dir.mkdir(parents=True, exist_ok=True)

        tools_dir = skill_dir / "tools"
        tools_dir.mkdir(parents=True, exist_ok=True)

        tests_dir = skill_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)

        # 1. Write manifest.json
        manifest_path = skill_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest.to_dict(), f, indent=2)

        # 2. Write SKILL.md
        md_content = skill_markdown or f"""# {manifest.name.replace('_', ' ').title()}
## Specification & Interface

**Description:** {manifest.description}  
**Status:** {manifest.status.value}  
**Safety Tier:** {manifest.safety_tier.value}

### Capabilities
{chr(10).join(f"- `{cap}`" for cap in manifest.capabilities)}

### Required Permissions
{chr(10).join(f"- `{perm}`" for perm in manifest.permissions)}
"""
        with open(skill_dir / "SKILL.md", "w", encoding="utf-8") as f:
            f.write(md_content)

        # 3. Write tool files
        if tool_files:
            for fname, code in tool_files.items():
                target_file = tools_dir / fname
                with open(target_file, "w", encoding="utf-8") as f:
                    f.write(code)

        # 4. Write test files
        if test_files:
            for fname, code in test_files.items():
                target_file = tests_dir / fname
                with open(target_file, "w", encoding="utf-8") as f:
                    f.write(code)

        # Index in memory
        self._skills[manifest.name] = manifest
        logger.info("Registered dynamic skill '%s' with capabilities %s", manifest.name, manifest.capabilities)
        return skill_dir

    def get_skill(self, name: str) -> SkillManifest | None:
        """Retrieve a skill manifest by exact name."""
        return self._skills.get(name)

    def find_skills_for_capability(self, capability: str) -> list[SkillManifest]:
        """Find all skills that implement or advertise the given capability."""
        matches: list[SkillManifest] = []
        for manifest in self._skills.values():
            if capability in manifest.capabilities or manifest.name == capability:
                matches.append(manifest)
        return matches

    def list_available_capabilities(self) -> list[str]:
        """List all unique capabilities provided by registered, validated skills."""
        caps: set[str] = set()
        for manifest in self._skills.values():
            if manifest.status == SkillStatus.VALIDATED_REUSABLE:
                caps.update(manifest.capabilities)
        return sorted(list(caps))

    def promote_skill(self, name: str) -> bool:
        """Promote a skill from sandbox testing to validated reusable."""
        manifest = self._skills.get(name)
        if not manifest:
            return False
        manifest.status = SkillStatus.VALIDATED_REUSABLE
        # Sync to disk
        manifest_path = self.base_dir / name / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2)
        return True
