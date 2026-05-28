"""
Bootstrap: seed the SkillBank with built-in skills on first launch.

Built-in skills live under builtin_skills/ in the project root and are
copied into SKILL_BANK_DIR with is_builtin=True so they are never pruned.
"""

from __future__ import annotations

import logging
from pathlib import Path

from skills.skill_bank import SkillBank

logger = logging.getLogger(__name__)

# Built-in skills directory relative to this file's package root
_BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent.parent / "builtin_skills"


def bootstrap_builtin_skills(bank: SkillBank) -> None:
    """
    Register all built-in skills into *bank* if they are not already present.

    Safe to call on every startup — already-registered built-ins are skipped.
    """
    if not _BUILTIN_SKILLS_DIR.is_dir():
        logger.warning(
            "builtin_skills/ directory not found at %s — skipping bootstrap",
            _BUILTIN_SKILLS_DIR,
        )
        return

    for skill_dir in sorted(_BUILTIN_SKILLS_DIR.iterdir()):
        if not skill_dir.is_dir():
            continue
        if skill_dir.name.startswith("."):
            continue

        name = skill_dir.name
        if name in bank:
            logger.debug("Built-in skill '%s' already registered — skipping", name)
            continue

        try:
            pkg = bank.register_from_dir(skill_dir, is_builtin=True)
            logger.info("Bootstrapped built-in skill '%s'", pkg.name)
        except Exception as exc:
            logger.error(
                "Failed to bootstrap built-in skill '%s': %s", name, exc
            )
