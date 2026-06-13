"""
SkillBank: persistent registry of all available skill packages.

Responsibilities
----------------
* Load skills from the skill bank directory on disk (SKILL_BANK_DIR).
* Register new skills after they pass evaluation.
* Serve a catalog (name + description) for injection into the agent's
  system prompt.
* Load a specific skill's full body on demand (read_skill).
* Maintain skill metadata: usage count, failure count.
* Support management operations: remove, merge (stubs for Phase 7),
  and prune.

The in-memory registry is a dict keyed by the kebab-case skill name.
All writes are immediately flushed to disk so that a crash never leaves
the bank in an inconsistent state.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from config import SKILL_BANK_DIR, PRUNE_FAILURE_THRESHOLD
from skills.skill_schema import (
    SkillFrontmatter,
    SkillPackage,
    load_skill_package,
    render_skill_md,
    scaffold_skill_package,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Skill metadata (persisted alongside each skill as .meta.json)
# ---------------------------------------------------------------------------

class SkillMeta:
    """Runtime metadata persisted as <skill_dir>/.meta.json."""

    FILE_NAME = ".meta.json"

    def __init__(
        self,
        name: str,
        *,
        usage_count: int = 0,
        failure_count: int = 0,
        last_used: Optional[str] = None,
        registered_at: Optional[str] = None,
        is_builtin: bool = False,
        embedding: Optional[list[float]] = None,
    ):
        self.name = name
        self.usage_count = usage_count
        self.failure_count = failure_count
        self.last_used = last_used
        self.registered_at = registered_at or _now_iso()
        self.is_builtin = is_builtin
        # Cached OpenAI text-embedding-3-small vector (1536 dims).
        # None means not yet computed; populated lazily by MUSEAgent.
        self.embedding: Optional[list[float]] = embedding

    # ------------------------------------------------------------------
    def record_use(self) -> None:
        self.usage_count += 1
        self.last_used = _now_iso()

    def record_failure(self) -> None:
        self.failure_count += 1

    def reset_failure(self) -> None:
        self.failure_count = 0

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d: dict = {
            "name": self.name,
            "usage_count": self.usage_count,
            "failure_count": self.failure_count,
            "last_used": self.last_used,
            "registered_at": self.registered_at,
            "is_builtin": self.is_builtin,
        }
        if self.embedding is not None:
            d["embedding"] = self.embedding
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SkillMeta":
        return cls(
            name=d["name"],
            usage_count=d.get("usage_count", 0),
            failure_count=d.get("failure_count", 0),
            last_used=d.get("last_used"),
            registered_at=d.get("registered_at"),
            is_builtin=d.get("is_builtin", False),
            embedding=d.get("embedding"),
        )

    # ------------------------------------------------------------------
    def save(self, skill_dir: Path) -> None:
        (skill_dir / self.FILE_NAME).write_text(
            json.dumps(self.to_dict(), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, skill_dir: Path) -> "SkillMeta":
        meta_file = skill_dir / cls.FILE_NAME
        if meta_file.exists():
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            return cls.from_dict(data)
        # No meta file yet — create a default one
        name = skill_dir.name
        meta = cls(name=name)
        meta.save(skill_dir)
        return meta


# ---------------------------------------------------------------------------
# SkillBank
# ---------------------------------------------------------------------------

class SkillBank:
    """
    Central registry of skill packages.

    Usage
    -----
    bank = SkillBank()          # loads from SKILL_BANK_DIR
    bank.register(pkg)          # add a validated SkillPackage
    catalog = bank.catalog()    # list[dict] for system-prompt injection
    pkg = bank.get("my-skill")  # retrieve by name
    """

    def __init__(self, bank_dir: Optional[Path] = None):
        self._bank_dir = Path(bank_dir or SKILL_BANK_DIR)
        self._bank_dir.mkdir(parents=True, exist_ok=True)

        # name -> (SkillPackage, SkillMeta)
        self._skills: dict[str, tuple[SkillPackage, SkillMeta]] = {}

        self._load_from_disk()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> None:
        """Scan SKILL_BANK_DIR and load all valid skill packages."""
        loaded = 0
        errors = 0
        for skill_dir in sorted(self._bank_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            if skill_dir.name.startswith("."):
                continue
            try:
                pkg = load_skill_package(skill_dir)
                meta = SkillMeta.load(skill_dir)
                self._skills[pkg.name] = (pkg, meta)
                loaded += 1
            except Exception as exc:
                logger.warning("Skipping malformed skill at %s: %s", skill_dir, exc)
                errors += 1

        logger.info(
            "SkillBank loaded: %d skills from %s (%d errors)",
            loaded,
            self._bank_dir,
            errors,
        )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        pkg: SkillPackage,
        *,
        is_builtin: bool = False,
        overwrite: bool = False,
    ) -> None:
        """
        Register a SkillPackage into the bank.

        The package's root directory must already exist on disk (it was
        written by SkillCreator or loaded from builtin_skills/).  This
        method links it into the registry and writes metadata.

        Registration is atomic: files are first written to a temporary
        directory named ``.{name}.tmp`` inside the bank, then renamed into
        place with ``os.rename()``.  If the process is interrupted during
        the copy, the temporary directory is skipped by ``_load_from_disk()``
        (which ignores dotfile entries) so the bank never loads partial state.

        Raises
        ------
        ValueError
            If the skill already exists and overwrite=False.
        """
        name = pkg.name

        if name in self._skills and not overwrite:
            raise ValueError(
                f"Skill '{name}' is already registered. "
                "Use overwrite=True to replace it."
            )

        target_dir = self._bank_dir / name

        if pkg.path.resolve() != target_dir.resolve():
            # Write to a staging temp dir, then atomically rename.
            # The temp dir lives in the same directory as the target so that
            # os.rename() is guaranteed to be an atomic same-filesystem operation.
            tmp_dir = self._bank_dir / f".{name}.tmp"
            try:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)  # clean up any previous failed attempt
                shutil.copytree(pkg.path, tmp_dir)

                if target_dir.exists():
                    shutil.rmtree(target_dir)

                os.rename(tmp_dir, target_dir)
            except Exception:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

            pkg = load_skill_package(target_dir)

        meta = SkillMeta(name=name, is_builtin=is_builtin)
        meta.save(target_dir)

        self._skills[name] = (pkg, meta)
        logger.info("Registered skill '%s' (builtin=%s)", name, is_builtin)

    def register_from_dir(
        self,
        skill_dir: Path,
        *,
        is_builtin: bool = False,
        overwrite: bool = False,
    ) -> SkillPackage:
        """Convenience: load a SkillPackage from a directory and register it."""
        pkg = load_skill_package(skill_dir)
        self.register(pkg, is_builtin=is_builtin, overwrite=overwrite)
        return pkg

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, name: str) -> Optional[SkillPackage]:
        """Return the SkillPackage for *name*, or None if not found."""
        entry = self._skills.get(name)
        return entry[0] if entry else None

    def get_meta(self, name: str) -> Optional[SkillMeta]:
        """Return SkillMeta for *name*, or None if not found."""
        entry = self._skills.get(name)
        return entry[1] if entry else None

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def __len__(self) -> int:
        return len(self._skills)

    def __iter__(self) -> Iterator[SkillPackage]:
        for pkg, _ in self._skills.values():
            yield pkg

    # ------------------------------------------------------------------
    # Catalog (system-prompt injection)
    # ------------------------------------------------------------------

    def catalog(self) -> list[dict]:
        """
        Return the full catalog as a list of {name, description} dicts.

        This is what the agent sees eagerly at the start of every task.
        Only name + description are included — the full skill body is
        loaded on demand via read_skill_body().
        """
        return [pkg.catalog_entry() for pkg, _ in self._skills.values()]

    def catalog_yaml(self) -> str:
        """Return the catalog serialised as a YAML string."""
        import yaml
        return yaml.dump(self.catalog(), default_flow_style=False, sort_keys=False)

    def catalog_markdown(self) -> str:
        """Return the catalog as a Markdown table for prompt injection.

        Pipe characters in skill names or descriptions are escaped as ``\\|``
        so they do not break the Markdown table structure and corrupt the
        system prompt injected into the agent.
        """
        lines = ["| Skill | Description |", "| --- | --- |"]
        for pkg, _ in self._skills.values():
            name = pkg.name.replace("|", r"\|")
            desc = pkg.description.replace("\n", " ").replace("|", r"\|")
            lines.append(f"| `{name}` | {desc} |")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Full body / memory (on-demand)
    # ------------------------------------------------------------------

    def read_skill_body(self, name: str) -> str:
        """
        Return the full SKILL.md content for *name*.

        Raises
        ------
        KeyError  If the skill is not in the bank.
        """
        pkg = self._require(name)
        return pkg.full_body()

    def read_skill_memory(self, name: str) -> str:
        """Return accumulated per-skill memory (empty string if none)."""
        pkg = self._require(name)
        return pkg.read_memory()

    def append_skill_memory(self, name: str, note: str) -> None:
        """Append a note to the per-skill .memory.md file."""
        pkg = self._require(name)
        pkg.append_memory(note)

    # ------------------------------------------------------------------
    # Usage / failure tracking
    # ------------------------------------------------------------------

    def record_use(self, name: str) -> None:
        """Increment usage count and update last_used timestamp."""
        _, meta = self._require_entry(name)
        meta.record_use()
        meta.save(self._bank_dir / name)

    def record_failure(self, name: str) -> None:
        """Increment failure count (used by evaluator and executor)."""
        _, meta = self._require_entry(name)
        meta.record_failure()
        meta.save(self._bank_dir / name)

    def reset_failure(self, name: str) -> None:
        """Reset failure count after a successful refinement."""
        _, meta = self._require_entry(name)
        meta.reset_failure()
        meta.save(self._bank_dir / name)

    def update_meta_embedding(self, name: str, embedding: list[float]) -> None:
        """Store a pre-computed embedding vector in the skill's .meta.json."""
        _, meta = self._require_entry(name)
        meta.embedding = embedding
        meta.save(self._bank_dir / name)

    # ------------------------------------------------------------------
    # Management: remove / prune
    # ------------------------------------------------------------------

    def remove(self, name: str, *, allow_builtin: bool = False) -> None:
        """
        Remove a skill from the bank (in-memory and on-disk).

        Raises
        ------
        KeyError   If skill not found.
        ValueError If skill is a built-in and allow_builtin=False.
        """
        pkg, meta = self._require_entry(name)
        if meta.is_builtin and not allow_builtin:
            raise ValueError(
                f"Cannot remove built-in skill '{name}'. "
                "Use allow_builtin=True to force."
            )
        skill_dir = self._bank_dir / name
        if skill_dir.exists():
            shutil.rmtree(skill_dir)
        del self._skills[name]
        logger.info("Removed skill '%s'", name)

    def prune_stale(self) -> list[str]:
        """
        Remove skills whose failure count exceeds PRUNE_FAILURE_THRESHOLD
        and have never been successfully used.

        Returns the list of pruned skill names.
        """
        pruned: list[str] = []
        for name, (pkg, meta) in list(self._skills.items()):
            if meta.is_builtin:
                continue
            if (
                meta.failure_count >= PRUNE_FAILURE_THRESHOLD
                and meta.usage_count == 0
            ):
                logger.info(
                    "Pruning skill '%s' (failures=%d, uses=%d)",
                    name,
                    meta.failure_count,
                    meta.usage_count,
                )
                self.remove(name)
                pruned.append(name)
        return pruned

    # ------------------------------------------------------------------
    # Update (overwrite SKILL.md body / frontmatter after refinement)
    # ------------------------------------------------------------------

    def update_skill_md(
        self,
        name: str,
        *,
        frontmatter: Optional[SkillFrontmatter] = None,
        body: Optional[str] = None,
    ) -> None:
        """
        Overwrite the SKILL.md of an existing skill.

        Only the fields provided are changed; omitted kwargs keep their
        current values.
        """
        pkg = self._require(name)
        current_fm = pkg.frontmatter
        new_fm = frontmatter or current_fm
        new_body = body if body is not None else pkg.body
        new_body_text = render_skill_md(new_fm, new_body)
        pkg.skill_md_path.write_text(new_body_text, encoding="utf-8")

        # Reload the package from disk to keep in-memory state consistent
        refreshed = load_skill_package(self._bank_dir / name)
        meta = self._skills[name][1]
        self._skills[name] = (refreshed, meta)
        logger.info("Updated SKILL.md for skill '%s'", name)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def names(self) -> list[str]:
        return sorted(self._skills)

    def builtin_names(self) -> list[str]:
        return [n for n, (_, m) in self._skills.items() if m.is_builtin]

    def summary(self) -> str:
        lines = [f"SkillBank @ {self._bank_dir} ({len(self)} skills)"]
        for name, (pkg, meta) in sorted(self._skills.items()):
            marker = "[builtin]" if meta.is_builtin else ""
            lines.append(
                f"  {name} {marker} "
                f"uses={meta.usage_count} failures={meta.failure_count}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require(self, name: str) -> SkillPackage:
        entry = self._skills.get(name)
        if entry is None:
            raise KeyError(f"Skill '{name}' not found in bank")
        return entry[0]

    def _require_entry(self, name: str) -> tuple[SkillPackage, SkillMeta]:
        entry = self._skills.get(name)
        if entry is None:
            raise KeyError(f"Skill '{name}' not found in bank")
        return entry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
