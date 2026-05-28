"""
Skill schema: parsing, validation, and serialisation of SKILL.md files.

A skill is a self-contained directory whose name is the skill's kebab-case
identifier.  The directory always contains a top-level SKILL.md with a YAML
frontmatter block followed by a Markdown body.

Minimum SKILL.md structure (paper Appendix B):

    ---
    name: <kebab-case-identifier>
    description: <one-paragraph description>
    ---
    # Skill Title

    ## When to use
    - ...

    ## Core principles
    1. ...

    ## Recommended tools and libraries
    - ...

    ## Workflow
    Step-by-step procedure ...
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SkillFrontmatter:
    """Parsed YAML frontmatter from a SKILL.md file."""

    name: str
    description: str
    version: str = "1.0.0"
    tags: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "tags": self.tags,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class SkillPackage:
    """
    In-memory representation of a skill package on disk.

    path        : root directory of the skill
    frontmatter : parsed SKILL.md frontmatter
    body        : the Markdown body of SKILL.md (after frontmatter)
    has_scripts : whether scripts/ subdirectory exists and is non-empty
    has_tests   : whether tests/ subdirectory exists and is non-empty
    has_resources: whether resources/ subdirectory exists and is non-empty
    """

    path: Path
    frontmatter: SkillFrontmatter
    body: str
    has_scripts: bool = False
    has_tests: bool = False
    has_resources: bool = False

    # ---------------------------------------------------------------------------
    # Derived properties
    # ---------------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self.frontmatter.name

    @property
    def description(self) -> str:
        return self.frontmatter.description

    @property
    def skill_md_path(self) -> Path:
        return self.path / "SKILL.md"

    @property
    def memory_md_path(self) -> Path:
        return self.path / ".memory.md"

    @property
    def scripts_dir(self) -> Path:
        return self.path / "scripts"

    @property
    def tests_dir(self) -> Path:
        return self.path / "tests"

    @property
    def resources_dir(self) -> Path:
        return self.path / "resources"

    # ---------------------------------------------------------------------------
    # Catalog entry (what the agent sees in the system prompt)
    # ---------------------------------------------------------------------------

    def catalog_entry(self) -> dict:
        """
        Minimal representation injected into the agent's system prompt.
        Only name and description are surfaced eagerly (paper §3.2, Appendix B).
        """
        return {"name": self.name, "description": self.description}

    # ---------------------------------------------------------------------------
    # Full body (loaded on demand after agent selects the skill)
    # ---------------------------------------------------------------------------

    def full_body(self) -> str:
        """Return the complete SKILL.md content including frontmatter."""
        return self.skill_md_path.read_text(encoding="utf-8")

    # ---------------------------------------------------------------------------
    # Skill-level memory helpers
    # ---------------------------------------------------------------------------

    def read_memory(self) -> str:
        """Return accumulated per-skill memory, or empty string if none."""
        if self.memory_md_path.exists():
            return self.memory_md_path.read_text(encoding="utf-8")
        return ""

    def append_memory(self, note: str) -> None:
        """Append a timestamped note to the per-skill .memory.md file."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        block = f"\n## {timestamp}\n{note.strip()}\n"
        with self.memory_md_path.open("a", encoding="utf-8") as f:
            f.write(block)

    def __repr__(self) -> str:
        return f"SkillPackage(name={self.name!r}, path={self.path})"


# ---------------------------------------------------------------------------
# SKILL.md parser
# ---------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(
    r"^\s*---\s*\n(.*?)\n---\s*\n(.*)", re.DOTALL
)


def parse_skill_md(content: str) -> tuple[SkillFrontmatter, str]:
    """
    Parse the raw text of a SKILL.md file.

    Returns
    -------
    (frontmatter, body)
        frontmatter : SkillFrontmatter populated from the YAML block
        body        : the Markdown body after the closing ---
    """
    match = _FRONTMATTER_RE.match(content)
    if not match:
        raise ValueError(
            "SKILL.md must start with a YAML frontmatter block delimited by ---"
        )

    yaml_block, body = match.group(1), match.group(2)
    raw: dict = yaml.safe_load(yaml_block) or {}

    if "name" not in raw:
        raise ValueError("SKILL.md frontmatter must contain a 'name' field")
    if "description" not in raw:
        raise ValueError("SKILL.md frontmatter must contain a 'description' field")

    fm = SkillFrontmatter(
        name=raw["name"],
        description=raw["description"],
        version=str(raw.get("version", "1.0.0")),
        tags=list(raw.get("tags", [])),
        inputs=list(raw.get("inputs", [])),
        outputs=list(raw.get("outputs", [])),
        created_at=raw.get("created_at"),
        updated_at=raw.get("updated_at"),
    )
    return fm, body.strip()


def render_skill_md(frontmatter: SkillFrontmatter, body: str) -> str:
    """
    Render a complete SKILL.md string from a SkillFrontmatter and body.
    """
    fm_dict = {k: v for k, v in frontmatter.to_dict().items() if v}
    yaml_block = yaml.dump(fm_dict, default_flow_style=False, sort_keys=False).strip()
    return f"---\n{yaml_block}\n---\n\n{body.strip()}\n"


# ---------------------------------------------------------------------------
# Skill package loader
# ---------------------------------------------------------------------------

def load_skill_package(skill_dir: Path) -> SkillPackage:
    """
    Load a SkillPackage from a directory on disk.

    Raises
    ------
    FileNotFoundError
        If the directory or SKILL.md does not exist.
    ValueError
        If SKILL.md is malformed.
    """
    skill_dir = Path(skill_dir)
    if not skill_dir.is_dir():
        raise FileNotFoundError(f"Skill directory not found: {skill_dir}")

    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        raise FileNotFoundError(f"SKILL.md not found in: {skill_dir}")

    content = skill_md.read_text(encoding="utf-8")
    frontmatter, body = parse_skill_md(content)

    # Validate: directory name must match frontmatter name (paper Appendix B)
    if skill_dir.name != frontmatter.name:
        raise ValueError(
            f"Directory name '{skill_dir.name}' does not match SKILL.md "
            f"name field '{frontmatter.name}'"
        )

    pkg = SkillPackage(
        path=skill_dir,
        frontmatter=frontmatter,
        body=body,
        has_scripts=_dir_nonempty(skill_dir / "scripts"),
        has_tests=_dir_nonempty(skill_dir / "tests"),
        has_resources=_dir_nonempty(skill_dir / "resources"),
    )
    return pkg


def _dir_nonempty(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


# ---------------------------------------------------------------------------
# Skill package scaffolding (used by skill_creator)
# ---------------------------------------------------------------------------

def scaffold_skill_package(
    skill_dir: Path,
    frontmatter: SkillFrontmatter,
    body: str,
    *,
    create_scripts: bool = False,
    create_tests: bool = False,
    create_resources: bool = False,
) -> Path:
    """
    Write a new skill package directory to disk.

    Returns the path to the created directory.
    """
    skill_dir.mkdir(parents=True, exist_ok=True)

    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(render_skill_md(frontmatter, body), encoding="utf-8")

    if create_scripts:
        (skill_dir / "scripts").mkdir(exist_ok=True)
    if create_tests:
        (skill_dir / "tests").mkdir(exist_ok=True)
    if create_resources:
        (skill_dir / "resources").mkdir(exist_ok=True)

    return skill_dir


# ---------------------------------------------------------------------------
# Default body template
# ---------------------------------------------------------------------------

DEFAULT_SKILL_BODY_TEMPLATE = textwrap.dedent(
    """\
    # {title}

    ## When to use
    - {when_to_use}

    ## Core principles
    1. {core_principle}

    ## Recommended tools and libraries
    - {tools}

    ## Workflow
    {workflow}
    """
)
