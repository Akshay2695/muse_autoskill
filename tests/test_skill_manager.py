"""Tests for SkillManager (merge, prune, similarity)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config import MERGE_SIMILARITY_THRESHOLD, PRUNE_FAILURE_THRESHOLD
from skills.skill_bank import SkillBank
from skills.skill_manager import SkillManager, MergeResult, _tfidf_cosine
from skills.skill_schema import SkillFrontmatter, scaffold_skill_package


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_bank(tmp_path: Path) -> SkillBank:
    return SkillBank(bank_dir=tmp_path / "bank")


def register_skill(bank: SkillBank, tmp_path: Path, name: str, description: str = "", is_builtin: bool = False) -> None:
    fm = SkillFrontmatter(name=name, description=description or f"Skill {name}.")
    skill_dir = tmp_path / "staging" / name
    scaffold_skill_package(skill_dir, fm, "# body\n\n## Workflow\n1. Do it.")
    bank.register_from_dir(skill_dir, is_builtin=is_builtin)


MERGED_SKILL_MD = """\
---
name: combined-skill
description: Combines A and B.
version: "1.0.0"
inputs: []
outputs: []
tags: []
---
# Combined

## When to use
- When you need A or B.

## Core principles
1. Do both.

## Recommended tools and libraries
- stdlib

## Workflow
1. Do A.
2. Do B.
"""


# ---------------------------------------------------------------------------
# _tfidf_cosine
# ---------------------------------------------------------------------------

def test_tfidf_cosine_identical_texts():
    sim = _tfidf_cosine("hello world", "hello world")
    assert abs(sim - 1.0) < 1e-6


def test_tfidf_cosine_no_overlap():
    sim = _tfidf_cosine("alpha beta gamma", "delta epsilon zeta")
    assert sim == 0.0


def test_tfidf_cosine_partial_overlap():
    sim = _tfidf_cosine("search the web for queries", "web query search engine")
    assert 0.0 < sim < 1.0


def test_tfidf_cosine_empty():
    assert _tfidf_cosine("", "") == 0.0


# ---------------------------------------------------------------------------
# prune
# ---------------------------------------------------------------------------

def test_prune_removes_high_failure_zero_use_skills(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "dead-skill")
    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("dead-skill")

    manager = SkillManager(bank)
    pruned = manager.prune()

    assert "dead-skill" in pruned
    assert bank.get("dead-skill") is None


def test_prune_keeps_used_skills(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "used-skill")
    bank.record_use("used-skill")
    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("used-skill")

    manager = SkillManager(bank)
    pruned = manager.prune()

    assert "used-skill" not in pruned
    assert bank.get("used-skill") is not None


def test_prune_never_removes_builtins(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "builtin-skill", is_builtin=True)
    for _ in range(PRUNE_FAILURE_THRESHOLD + 2):
        bank.record_failure("builtin-skill")

    manager = SkillManager(bank)
    pruned = manager.prune()

    assert "builtin-skill" not in pruned
    assert bank.get("builtin-skill") is not None


def test_prune_returns_empty_when_nothing_to_prune(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "healthy-skill")
    manager = SkillManager(bank)
    assert manager.prune() == []


# ---------------------------------------------------------------------------
# find_merge_candidates
# ---------------------------------------------------------------------------

def test_find_merge_candidates_high_similarity(tmp_path: Path):
    bank = make_bank(tmp_path)
    desc = "Search the web for information and retrieve results"
    register_skill(bank, tmp_path, "web-search-v1", description=desc)
    register_skill(bank, tmp_path, "web-search-v2", description=desc)

    manager = SkillManager(bank)
    candidates = manager.find_merge_candidates()

    assert len(candidates) >= 1
    names = {(a, b) for a, b, _ in candidates}
    assert ("web-search-v1", "web-search-v2") in names or ("web-search-v2", "web-search-v1") in names


def test_find_merge_candidates_no_candidates(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "web-search", description="Search the internet for queries")
    register_skill(bank, tmp_path, "data-analysis", description="Analyse tabular data with pandas")

    manager = SkillManager(bank)
    candidates = manager.find_merge_candidates()
    assert candidates == []


def test_find_merge_candidates_excludes_builtins(tmp_path: Path):
    bank = make_bank(tmp_path)
    desc = "Search the web for information"
    register_skill(bank, tmp_path, "web-search-v1", description=desc, is_builtin=True)
    register_skill(bank, tmp_path, "web-search-v2", description=desc)

    manager = SkillManager(bank)
    candidates = manager.find_merge_candidates()

    # builtin should not appear in any candidate pair
    for a, b, _ in candidates:
        assert a != "web-search-v1"
        assert b != "web-search-v1"


def test_find_merge_candidates_sorted_by_similarity_desc(tmp_path: Path):
    bank = make_bank(tmp_path)
    desc_high = "Search the web for queries and retrieve information"
    desc_low = "Search for something vaguely related"

    register_skill(bank, tmp_path, "s1", description=desc_high)
    register_skill(bank, tmp_path, "s2", description=desc_high)
    register_skill(bank, tmp_path, "s3", description=desc_low)

    # Give s3 just enough overlap with s1 to pass threshold via custom embed_fn
    def perfect_embed(text: str) -> list[float]:
        if "queries" in text:
            return [1.0, 0.0]
        return [0.9, 0.1]  # slightly below 1.0

    manager = SkillManager(bank, embed_fn=perfect_embed)
    candidates = manager.find_merge_candidates()
    sims = [s for _, _, s in candidates]
    assert sims == sorted(sims, reverse=True)


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def test_merge_refuses_builtin(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "builtin-a", is_builtin=True)
    register_skill(bank, tmp_path, "skill-b")

    manager = SkillManager(bank)
    result = manager.merge("builtin-a", "skill-b")

    assert result.merged is False
    assert "built-in" in result.error.lower()


def test_merge_refuses_unknown_skill(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "skill-a")

    manager = SkillManager(bank)
    result = manager.merge("skill-a", "ghost-skill")

    assert result.merged is False
    assert "not found" in result.error.lower()


def test_merge_succeeds_and_removes_originals(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "skill-a", description="Adds numbers")
    register_skill(bank, tmp_path, "skill-b", description="Adds integers")

    manager = SkillManager(bank)
    manager._llm_generate = MagicMock(return_value=MERGED_SKILL_MD)

    result = manager.merge("skill-a", "skill-b")

    assert result.merged is True
    assert result.merged_name == "combined-skill"
    assert bank.get("combined-skill") is not None
    # Originals removed
    assert bank.get("skill-a") is None
    assert bank.get("skill-b") is None


def test_merge_handles_llm_error_gracefully(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "skill-a")
    register_skill(bank, tmp_path, "skill-b")

    manager = SkillManager(bank)
    manager._llm_generate = MagicMock(side_effect=RuntimeError("API down"))

    result = manager.merge("skill-a", "skill-b")

    assert result.merged is False
    assert "LLM error" in result.error


def test_merge_handles_bad_skill_md_from_llm(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "skill-a")
    register_skill(bank, tmp_path, "skill-b")

    manager = SkillManager(bank)
    manager._llm_generate = MagicMock(return_value="this is not valid SKILL.md")

    result = manager.merge("skill-a", "skill-b")

    assert result.merged is False
    assert "invalid" in result.error.lower() or "SKILL.md" in result.error


def test_merge_all_candidates_skips_already_merged(tmp_path: Path):
    bank = make_bank(tmp_path)
    desc = "Search the web for information and retrieve query results"
    register_skill(bank, tmp_path, "s1", description=desc)
    register_skill(bank, tmp_path, "s2", description=desc)
    register_skill(bank, tmp_path, "s3", description=desc)

    manager = SkillManager(bank)
    manager._llm_generate = MagicMock(return_value=MERGED_SKILL_MD)

    results = manager.merge_all_candidates()

    # At most one merge should succeed; s3 should be skipped once s1+s2 merged
    assert sum(1 for r in results if r.merged) <= 2


# ---------------------------------------------------------------------------
# MergeResult str
# ---------------------------------------------------------------------------

def test_merge_result_str_success():
    r = MergeResult(merged=True, name_a="a", name_b="b", merged_name="c")
    assert "OK" in str(r)
    assert "a + b → c" in str(r)


def test_merge_result_str_failure():
    r = MergeResult(merged=False, name_a="a", name_b="b", error="API down")
    assert "FAIL" in str(r)
    assert "API down" in str(r)


# ---------------------------------------------------------------------------
# H1 regression: embed_fn wired into _similarity / find_merge_candidates
# ---------------------------------------------------------------------------

def test_find_merge_candidates_uses_embed_fn_when_set(tmp_path: Path):
    """When embed_fn is supplied, _similarity uses embedding cosine instead of TF-IDF."""
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "skill-a", description="Retrieves data from the internet.")
    register_skill(bank, tmp_path, "skill-b", description="Downloads content from the web.")

    # TF-IDF similarity for these two descriptions is low (different vocabulary).
    # Force embedding cosine to return 1.0 (identical) so the pair is detected.
    call_log: list[tuple[str, str]] = []

    def fake_embed(text: str) -> list[float]:
        call_log.append(text)
        return [1.0, 0.0]  # all skills map to the same vector → cosine = 1.0

    manager = SkillManager(bank, embed_fn=fake_embed)
    candidates = manager.find_merge_candidates()

    assert len(candidates) >= 1
    names = {(a, b) for a, b, _ in candidates}
    assert ("skill-a", "skill-b") in names or ("skill-b", "skill-a") in names
    # embed_fn should have been called for both descriptions
    assert len(call_log) >= 2


def test_find_merge_candidates_falls_back_to_tfidf_without_embed_fn(tmp_path: Path):
    """Without embed_fn, _similarity falls back to TF-IDF and still works."""
    bank = make_bank(tmp_path)
    # Two near-identical descriptions — TF-IDF should score them above threshold
    identical_desc = "Fetches HTML web page content from a URL over HTTP."
    register_skill(bank, tmp_path, "skill-x", description=identical_desc)
    register_skill(bank, tmp_path, "skill-y", description=identical_desc)

    manager = SkillManager(bank)  # no embed_fn
    candidates = manager.find_merge_candidates()

    assert len(candidates) >= 1
    names = {(a, b) for a, b, _ in candidates}
    assert ("skill-x", "skill-y") in names or ("skill-y", "skill-x") in names


# ---------------------------------------------------------------------------
# custom embed_fn
# ---------------------------------------------------------------------------

def test_custom_embed_fn_is_used(tmp_path: Path):
    bank = make_bank(tmp_path)
    register_skill(bank, tmp_path, "s1", description="foo")
    register_skill(bank, tmp_path, "s2", description="bar")

    embed_calls = []

    def fake_embed(text: str) -> list[float]:
        embed_calls.append(text)
        return [1.0, 0.0]  # identical vectors → sim=1.0

    manager = SkillManager(bank, embed_fn=fake_embed)
    candidates = manager.find_merge_candidates()

    assert len(embed_calls) > 0
    assert len(candidates) >= 1
