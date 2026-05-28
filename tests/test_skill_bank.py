"""Tests for SkillBank: registration, catalog, retrieval, prune, update."""

from __future__ import annotations

import pytest
from pathlib import Path

from skills.skill_schema import SkillFrontmatter, scaffold_skill_package
from skills.skill_bank import SkillBank


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_skill(root: Path, name: str, description: str = "A test skill.") -> Path:
    """Create a minimal valid skill directory under root/name."""
    fm = SkillFrontmatter(name=name, description=description)
    skill_dir = root / name
    scaffold_skill_package(skill_dir, fm, f"# {name}\n\n## Workflow\n1. Do it.\n")
    return skill_dir


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------

def test_register_and_get(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    skill_dir = make_skill(tmp_path / "staging", "alpha-skill")
    from skills.skill_schema import load_skill_package
    pkg = load_skill_package(skill_dir)
    bank.register(pkg)

    result = bank.get("alpha-skill")
    assert result is not None
    assert result.name == "alpha-skill"
    assert "alpha-skill" in bank


def test_register_duplicate_raises(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    skill_dir = make_skill(tmp_path / "staging", "dup-skill")
    from skills.skill_schema import load_skill_package
    pkg = load_skill_package(skill_dir)
    bank.register(pkg)
    with pytest.raises(ValueError, match="already registered"):
        bank.register(pkg)


def test_register_overwrite(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    skill_dir = make_skill(tmp_path / "staging", "over-skill", "Original desc.")
    from skills.skill_schema import load_skill_package
    pkg = load_skill_package(skill_dir)
    bank.register(pkg)

    skill_dir2 = make_skill(tmp_path / "staging2", "over-skill", "New desc.")
    pkg2 = load_skill_package(skill_dir2)
    bank.register(pkg2, overwrite=True)

    result = bank.get("over-skill")
    assert result.description == "New desc."


def test_get_nonexistent_returns_none(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    assert bank.get("ghost") is None


def test_len_and_iter(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    for name in ["skill-a", "skill-b", "skill-c"]:
        skill_dir = make_skill(tmp_path / "staging", name)
        bank.register_from_dir(skill_dir)

    assert len(bank) == 3
    names_iter = {pkg.name for pkg in bank}
    assert names_iter == {"skill-a", "skill-b", "skill-c"}


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def test_catalog_returns_name_and_description(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "cat-skill", "Does catalog things.")
    bank.register_from_dir(tmp_path / "s" / "cat-skill")

    cat = bank.catalog()
    assert len(cat) == 1
    assert cat[0]["name"] == "cat-skill"
    assert cat[0]["description"] == "Does catalog things."


def test_catalog_yaml_is_valid(tmp_path: Path):
    import yaml
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "yaml-skill", "For YAML test.")
    bank.register_from_dir(tmp_path / "s" / "yaml-skill")

    parsed = yaml.safe_load(bank.catalog_yaml())
    assert isinstance(parsed, list)
    assert parsed[0]["name"] == "yaml-skill"


def test_catalog_markdown_contains_skill_name(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "md-skill", "For markdown test.")
    bank.register_from_dir(tmp_path / "s" / "md-skill")

    md = bank.catalog_markdown()
    assert "`md-skill`" in md


# ---------------------------------------------------------------------------
# Read skill body / memory
# ---------------------------------------------------------------------------

def test_read_skill_body(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "body-skill")
    bank.register_from_dir(tmp_path / "s" / "body-skill")

    body = bank.read_skill_body("body-skill")
    assert "body-skill" in body


def test_read_skill_body_unknown_raises(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    with pytest.raises(KeyError):
        bank.read_skill_body("nonexistent")


def test_append_and_read_skill_memory(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "mem-skill")
    bank.register_from_dir(tmp_path / "s" / "mem-skill")

    assert bank.read_skill_memory("mem-skill") == ""
    bank.append_skill_memory("mem-skill", "Useful note.")
    assert "Useful note." in bank.read_skill_memory("mem-skill")


# ---------------------------------------------------------------------------
# Usage / failure tracking
# ---------------------------------------------------------------------------

def test_record_use_increments_count(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "use-skill")
    bank.register_from_dir(tmp_path / "s" / "use-skill")

    bank.record_use("use-skill")
    bank.record_use("use-skill")
    meta = bank.get_meta("use-skill")
    assert meta.usage_count == 2


def test_record_failure_and_reset(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "fail-skill")
    bank.register_from_dir(tmp_path / "s" / "fail-skill")

    bank.record_failure("fail-skill")
    bank.record_failure("fail-skill")
    assert bank.get_meta("fail-skill").failure_count == 2

    bank.reset_failure("fail-skill")
    assert bank.get_meta("fail-skill").failure_count == 0


# ---------------------------------------------------------------------------
# Prune
# ---------------------------------------------------------------------------

def test_prune_removes_high_failure_unused_skills(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "bad-skill")
    bank.register_from_dir(tmp_path / "s" / "bad-skill")

    for _ in range(3):  # PRUNE_FAILURE_THRESHOLD = 3
        bank.record_failure("bad-skill")

    pruned = bank.prune_stale()
    assert "bad-skill" in pruned
    assert bank.get("bad-skill") is None


def test_prune_keeps_used_skills_despite_failures(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "used-skill")
    bank.register_from_dir(tmp_path / "s" / "used-skill")

    bank.record_use("used-skill")
    for _ in range(5):
        bank.record_failure("used-skill")

    pruned = bank.prune_stale()
    assert "used-skill" not in pruned


def test_prune_never_removes_builtins(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "builtin-skill")
    bank.register_from_dir(tmp_path / "s" / "builtin-skill", is_builtin=True)

    for _ in range(10):
        bank.record_failure("builtin-skill")

    pruned = bank.prune_stale()
    assert "builtin-skill" not in pruned
    assert bank.get("builtin-skill") is not None


# ---------------------------------------------------------------------------
# Remove
# ---------------------------------------------------------------------------

def test_remove_skill(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "rm-skill")
    bank.register_from_dir(tmp_path / "s" / "rm-skill")
    bank.remove("rm-skill")
    assert bank.get("rm-skill") is None
    assert not (tmp_path / "bank" / "rm-skill").exists()


def test_remove_builtin_raises_without_flag(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "safe-builtin")
    bank.register_from_dir(tmp_path / "s" / "safe-builtin", is_builtin=True)
    with pytest.raises(ValueError, match="built-in"):
        bank.remove("safe-builtin")


# ---------------------------------------------------------------------------
# Update SKILL.md
# ---------------------------------------------------------------------------

def test_update_skill_md_body(tmp_path: Path):
    bank = SkillBank(bank_dir=tmp_path / "bank")
    make_skill(tmp_path / "s", "update-skill")
    bank.register_from_dir(tmp_path / "s" / "update-skill")

    new_body = "# update-skill\n\n## Workflow\n1. Updated step.\n"
    bank.update_skill_md("update-skill", body=new_body)

    body = bank.read_skill_body("update-skill")
    assert "Updated step." in body


# ---------------------------------------------------------------------------
# Persistence: reload from disk
# ---------------------------------------------------------------------------

def test_bank_persists_across_reload(tmp_path: Path):
    bank_dir = tmp_path / "bank"
    bank = SkillBank(bank_dir=bank_dir)
    make_skill(tmp_path / "s", "persist-skill", "Persisted.")
    bank.register_from_dir(tmp_path / "s" / "persist-skill")
    bank.record_use("persist-skill")

    # Re-instantiate — should load from disk
    bank2 = SkillBank(bank_dir=bank_dir)
    pkg = bank2.get("persist-skill")
    assert pkg is not None
    assert pkg.description == "Persisted."
    meta = bank2.get_meta("persist-skill")
    assert meta.usage_count == 1


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_registers_builtin_skills(tmp_path: Path):
    from skills.bootstrap import bootstrap_builtin_skills

    bank = SkillBank(bank_dir=tmp_path / "bank")
    bootstrap_builtin_skills(bank)

    # Both built-in skills should now be present
    assert "skill-create" in bank
    assert "web-search" in bank

    # They should be marked as built-in
    assert bank.get_meta("skill-create").is_builtin
    assert bank.get_meta("web-search").is_builtin


def test_bootstrap_is_idempotent(tmp_path: Path):
    from skills.bootstrap import bootstrap_builtin_skills

    bank = SkillBank(bank_dir=tmp_path / "bank")
    bootstrap_builtin_skills(bank)
    bootstrap_builtin_skills(bank)  # second call should be a no-op

    assert len([n for n in bank.names() if "skill-create" == n]) == 1
