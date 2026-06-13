"""Tests for SkillRefiner."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config import PRUNE_FAILURE_THRESHOLD
from skills.skill_bank import SkillBank
from skills.skill_evaluator import EvaluationResult, SkillEvaluator
from skills.skill_refiner import SkillRefiner, RefinementResult
from skills.skill_schema import SkillFrontmatter, scaffold_skill_package


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VALID_SCRIPT = """\
def add(a: int, b: int) -> int:
    return a + b
"""

VALID_TEST = """\
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from main import add

def test_add():
    assert add(1, 2) == 3
"""

PATCH_JSON = json.dumps({
    "skill_md": None,
    "script": VALID_SCRIPT,
    "tests": VALID_TEST,
})


def make_bank(tmp_path: Path) -> SkillBank:
    return SkillBank(bank_dir=tmp_path / "bank")


def make_skill(bank: SkillBank, tmp_path: Path, name: str, with_tests: bool = True) -> Path:
    fm = SkillFrontmatter(name=name, description="A skill.")
    skill_dir = tmp_path / "staging" / name
    scaffold_skill_package(
        skill_dir, fm, "# body\n\n## Workflow\n1. Do it.",
        create_scripts=with_tests,
        create_tests=with_tests,
    )
    if with_tests:
        (skill_dir / "scripts" / "main.py").write_text(VALID_SCRIPT)
        (skill_dir / "tests" / "test_skill.py").write_text(VALID_TEST)
    bank.register_from_dir(skill_dir)
    return bank.get(name).path


def make_sandbox(exit_code: int = 0, stdout: str = "1 passed") -> MagicMock:
    from sandbox.sandbox import SandboxRunResult
    sb = MagicMock()
    sb.__enter__ = MagicMock(return_value=sb)
    sb.__exit__ = MagicMock(return_value=False)
    sb.run.return_value = SandboxRunResult(0, "", "")
    sb.pip_install.return_value = SandboxRunResult(0, "", "")
    sb.upload.return_value = "/sandbox/inputs/req.txt"
    sb.run_with_timeout.return_value = SandboxRunResult(exit_code, stdout, "")
    return sb


# ---------------------------------------------------------------------------
# degraded_skills
# ---------------------------------------------------------------------------

def test_degraded_skills_empty_when_no_failures(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "my-skill")
    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    assert refiner.degraded_skills() == []


def test_degraded_skills_returns_names_at_threshold(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "bad-skill")
    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("bad-skill")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    assert "bad-skill" in refiner.degraded_skills()


def test_degraded_skills_excludes_below_threshold(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "ok-skill")
    for _ in range(PRUNE_FAILURE_THRESHOLD - 1):
        bank.record_failure("ok-skill")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    assert "ok-skill" not in refiner.degraded_skills()


# ---------------------------------------------------------------------------
# refine: unknown skill
# ---------------------------------------------------------------------------

def test_refine_unknown_skill_returns_failure(tmp_path: Path):
    bank = make_bank(tmp_path)
    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    result = refiner.refine("ghost-skill")
    assert result.refined is False
    assert "not found" in result.error.lower()


# ---------------------------------------------------------------------------
# refine: doc-only skill (no tests)
# ---------------------------------------------------------------------------

def test_refine_doc_only_skill_resets_failure_counter(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "doc-skill", with_tests=False)
    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("doc-skill")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    result = refiner.refine("doc-skill")

    assert result.refined is True
    assert bank.get_meta("doc-skill").failure_count == 0


# ---------------------------------------------------------------------------
# refine: passing on first evaluation (no patch needed)
# ---------------------------------------------------------------------------

def test_refine_passes_on_first_eval(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "good-skill")
    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("good-skill")

    sb = make_sandbox(exit_code=0, stdout="1 passed")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)

    with patch("skills.skill_evaluator.create_sandbox", return_value=sb):
        result = refiner.refine("good-skill")

    assert result.refined is True
    assert result.attempts == 1
    assert bank.get_meta("good-skill").failure_count == 0


# ---------------------------------------------------------------------------
# refine: fails first, patch succeeds, passes on second eval
# ---------------------------------------------------------------------------

def test_refine_retries_with_patch_and_succeeds(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "fixable-skill")

    call_count = {"n": 0}

    def sb_factory(**kwargs):
        call_count["n"] += 1
        exit_code = 1 if call_count["n"] == 1 else 0
        stdout = "1 failed" if exit_code == 1 else "1 passed"
        return make_sandbox(exit_code=exit_code, stdout=stdout)

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    refiner._llm_generate = MagicMock(return_value=PATCH_JSON)

    with patch("skills.skill_evaluator.create_sandbox", side_effect=sb_factory):
        result = refiner.refine("fixable-skill")

    assert result.refined is True
    assert result.attempts == 2


# ---------------------------------------------------------------------------
# refine: all retries exhausted
# ---------------------------------------------------------------------------

def test_refine_exhausts_all_retries(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "unfixable-skill")

    sb = make_sandbox(exit_code=1, stdout="1 failed")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    refiner._llm_generate = MagicMock(return_value=PATCH_JSON)

    with patch("skills.skill_evaluator.create_sandbox", return_value=sb):
        result = refiner.refine("unfixable-skill")

    assert result.refined is False
    assert result.attempts == 3  # MAX_REFINE_RETRIES


def test_refine_does_not_reset_failure_counter_on_failure(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "stuck-skill")
    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("stuck-skill")

    sb = make_sandbox(exit_code=1, stdout="1 failed")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)
    refiner._llm_generate = MagicMock(return_value=PATCH_JSON)

    with patch("skills.skill_evaluator.create_sandbox", return_value=sb):
        refiner.refine("stuck-skill")

    # failure_count should not be reset
    assert bank.get_meta("stuck-skill").failure_count >= PRUNE_FAILURE_THRESHOLD


# ---------------------------------------------------------------------------
# refine_all_degraded
# ---------------------------------------------------------------------------

def test_refine_all_degraded_runs_on_each_degraded_skill(tmp_path: Path):
    bank = make_bank(tmp_path)
    make_skill(bank, tmp_path, "skill-a")
    make_skill(bank, tmp_path, "skill-b")
    make_skill(bank, tmp_path, "skill-c")

    for _ in range(PRUNE_FAILURE_THRESHOLD):
        bank.record_failure("skill-a")
        bank.record_failure("skill-b")
    # skill-c is healthy

    sb_pass = make_sandbox(exit_code=0, stdout="1 passed")

    evaluator = SkillEvaluator(bank)
    refiner = SkillRefiner(bank, evaluator)

    with patch("skills.skill_evaluator.create_sandbox", return_value=sb_pass):
        results = refiner.refine_all_degraded()

    names = {r.skill_name for r in results}
    assert "skill-a" in names
    assert "skill-b" in names
    assert "skill-c" not in names
    assert all(r.refined for r in results)


# ---------------------------------------------------------------------------
# RefinementResult str
# ---------------------------------------------------------------------------

def test_refinement_result_str_success():
    r = RefinementResult(skill_name="x", refined=True, attempts=2)
    assert "REFINED" in str(r)
    assert "x" in str(r)


def test_refinement_result_str_failure():
    r = RefinementResult(skill_name="y", refined=False, attempts=3, error="timeout")
    assert "FAILED" in str(r)


# ---------------------------------------------------------------------------
# C5 regression: _sync_back must not overwrite dotfiles managed by SkillBank
# ---------------------------------------------------------------------------

def test_sync_back_preserves_memory_md(tmp_path: Path):
    """_sync_back must not overwrite .memory.md with the work-copy snapshot."""
    from skills.skill_refiner import SkillRefiner

    src = tmp_path / "work"
    dst = tmp_path / "live"
    src.mkdir()
    dst.mkdir()

    # Seed both directories with a main.py and a .memory.md snapshot in src
    (src / "SKILL.md").write_text("---\nname: x\ndescription: x.\n---\n# x")
    (src / ".memory.md").write_text("- old note from snapshot")

    # The live directory has a newer memory note added AFTER the refinement started
    (dst / "SKILL.md").write_text("---\nname: x\ndescription: x.\n---\n# x original")
    (dst / ".memory.md").write_text("- new note added during refinement")

    SkillRefiner._sync_back(src, dst)

    # The live .memory.md must NOT have been replaced by the snapshot
    live_memory = (dst / ".memory.md").read_text()
    assert "new note added during refinement" in live_memory, (
        "_sync_back overwrote .memory.md with the work-copy snapshot."
    )
    assert "old note from snapshot" not in live_memory

    # The non-dot file (SKILL.md) must have been updated
    assert "x original" not in (dst / "SKILL.md").read_text()


def test_sync_back_preserves_meta_json(tmp_path: Path):
    """_sync_back must not overwrite .meta.json with the work-copy snapshot."""
    from skills.skill_refiner import SkillRefiner
    import json

    src = tmp_path / "work"
    dst = tmp_path / "live"
    src.mkdir()
    dst.mkdir()

    (src / "SKILL.md").write_text("---\nname: x\ndescription: x.\n---\n# x")
    (src / ".meta.json").write_text(json.dumps({"usage_count": 0, "failure_count": 3}))

    # Live meta has higher usage count (updated since refinement started)
    (dst / "SKILL.md").write_text("---\nname: x\ndescription: x.\n---\n# x old")
    (dst / ".meta.json").write_text(json.dumps({"usage_count": 5, "failure_count": 3}))

    SkillRefiner._sync_back(src, dst)

    live_meta = json.loads((dst / ".meta.json").read_text())
    assert live_meta["usage_count"] == 5, (
        "_sync_back overwrote .meta.json with the work-copy snapshot."
    )
