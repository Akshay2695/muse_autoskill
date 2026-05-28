"""Tests for skill_schema: parsing, rendering, scaffold, load."""

from __future__ import annotations

import pytest
from pathlib import Path

from skills.skill_schema import (
    SkillFrontmatter,
    parse_skill_md,
    render_skill_md,
    load_skill_package,
    scaffold_skill_package,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_SKILL_MD = """\
---
name: csv-summarize
description: Summarise a CSV file and return per-column statistics.
version: "1.0.0"
inputs:
  - file_path
outputs:
  - summary_dict
---
# CSV Summarize

## When to use
- When you have a CSV and need quick descriptive statistics.

## Core principles
1. Never modify the input file.

## Recommended tools and libraries
- pandas

## Workflow
1. Load the CSV with pandas.
2. Return df.describe().to_dict().
"""


# ---------------------------------------------------------------------------
# parse_skill_md
# ---------------------------------------------------------------------------

def test_parse_valid_skill_md():
    fm, body = parse_skill_md(VALID_SKILL_MD)
    assert fm.name == "csv-summarize"
    assert "Summarise" in fm.description
    assert fm.version == "1.0.0"
    assert fm.inputs == ["file_path"]
    assert fm.outputs == ["summary_dict"]
    assert "# CSV Summarize" in body


def test_parse_missing_name_raises():
    bad = "---\ndescription: no name here\n---\n# body\n"
    with pytest.raises(ValueError, match="name"):
        parse_skill_md(bad)


def test_parse_missing_description_raises():
    bad = "---\nname: my-skill\n---\n# body\n"
    with pytest.raises(ValueError, match="description"):
        parse_skill_md(bad)


def test_parse_no_frontmatter_raises():
    with pytest.raises(ValueError, match="frontmatter"):
        parse_skill_md("# Just a Markdown file\nNo YAML here.\n")


# ---------------------------------------------------------------------------
# render_skill_md
# ---------------------------------------------------------------------------

def test_render_roundtrip():
    fm, body = parse_skill_md(VALID_SKILL_MD)
    rendered = render_skill_md(fm, body)
    fm2, body2 = parse_skill_md(rendered)
    assert fm2.name == fm.name
    assert fm2.description == fm.description
    assert body2 == body


# ---------------------------------------------------------------------------
# scaffold_skill_package + load_skill_package
# ---------------------------------------------------------------------------

def test_scaffold_and_load(tmp_path: Path):
    fm = SkillFrontmatter(
        name="test-skill",
        description="A test skill.",
    )
    body = "# Test Skill\n\n## Workflow\n1. Do the thing.\n"
    skill_dir = tmp_path / "test-skill"
    scaffold_skill_package(skill_dir, fm, body)

    pkg = load_skill_package(skill_dir)
    assert pkg.name == "test-skill"
    assert pkg.description == "A test skill."
    assert not pkg.has_scripts
    assert not pkg.has_tests


def test_scaffold_with_subdirs(tmp_path: Path):
    fm = SkillFrontmatter(name="scripted-skill", description="Has scripts.")
    skill_dir = tmp_path / "scripted-skill"
    scaffold_skill_package(
        skill_dir, fm, "# body",
        create_scripts=True,
        create_tests=True,
        create_resources=True,
    )
    # Directories exist but are empty → has_* should be False
    pkg = load_skill_package(skill_dir)
    assert not pkg.has_scripts
    assert not pkg.has_tests
    assert not pkg.has_resources

    # Add a file to scripts/ → has_scripts should flip
    (skill_dir / "scripts" / "main.py").write_text("print('hi')")
    pkg2 = load_skill_package(skill_dir)
    assert pkg2.has_scripts


def test_load_nonexistent_dir_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_skill_package(tmp_path / "ghost-skill")


def test_load_missing_skill_md_raises(tmp_path: Path):
    (tmp_path / "no-skill-md").mkdir()
    with pytest.raises(FileNotFoundError, match="SKILL.md"):
        load_skill_package(tmp_path / "no-skill-md")


def test_load_dir_name_mismatch_raises(tmp_path: Path):
    fm = SkillFrontmatter(name="correct-name", description="x")
    wrong_dir = tmp_path / "wrong-name"
    scaffold_skill_package(wrong_dir, fm, "# body")
    with pytest.raises(ValueError, match="Directory name"):
        load_skill_package(wrong_dir)


# ---------------------------------------------------------------------------
# SkillPackage helpers
# ---------------------------------------------------------------------------

def test_catalog_entry(tmp_path: Path):
    fm = SkillFrontmatter(name="my-skill", description="Does something useful.")
    skill_dir = tmp_path / "my-skill"
    scaffold_skill_package(skill_dir, fm, "# body")
    pkg = load_skill_package(skill_dir)
    entry = pkg.catalog_entry()
    assert entry == {"name": "my-skill", "description": "Does something useful."}


def test_skill_memory_append_and_read(tmp_path: Path):
    fm = SkillFrontmatter(name="memory-skill", description="Tests memory.")
    skill_dir = tmp_path / "memory-skill"
    scaffold_skill_package(skill_dir, fm, "# body")
    pkg = load_skill_package(skill_dir)

    assert pkg.read_memory() == ""

    pkg.append_memory("First note about this skill.")
    pkg.append_memory("Second note.")

    mem = pkg.read_memory()
    assert "First note" in mem
    assert "Second note" in mem
    # Memory is append-only — first entry should appear before second
    assert mem.index("First note") < mem.index("Second note")
