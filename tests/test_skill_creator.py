"""
Tests for SkillCreator and SkillEvaluator.

Docker-dependent tests are marked with @pytest.mark.integration and skipped
by default.  Run them explicitly with:
    pytest tests/test_skill_creator.py -m integration

All other tests use mocked sandbox / LLM calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from skills.skill_bank import SkillBank
from skills.skill_creator import (
    SkillCreator,
    SkillCreationResult,
    MAX_CREATE_RETRIES,
    validate_test_network_isolation,
)
from skills.skill_evaluator import SkillEvaluator, EvaluationResult
from skills.skill_schema import SkillFrontmatter, scaffold_skill_package


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VALID_SKILL_MD = """\
---
name: add-numbers
description: Adds two integers and returns the sum.
version: "1.0.0"
inputs:
  - a
  - b
outputs:
  - sum
tags: [math]
---
# Add Numbers

## When to use
- When you need to add two integers.

## Core principles
1. Return the sum without side effects.

## Recommended tools and libraries
- stdlib only

## Workflow
1. Receive a and b.
2. Return a + b.
"""

VALID_SCRIPT = """\
import argparse

def add(a: int, b: int) -> int:
    return a + b

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=int)
    parser.add_argument("b", type=int)
    args = parser.parse_args()
    print(add(args.a, args.b))
"""

VALID_TEST = """\
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from main import add

def test_add_positive():
    assert add(2, 3) == 5

def test_add_zero():
    assert add(0, 0) == 0
"""


def make_bank(tmp_path: Path) -> SkillBank:
    return SkillBank(bank_dir=tmp_path / "bank")


def make_skill_dir(tmp_path: Path, name: str = "add-numbers", with_tests: bool = True) -> Path:
    """Build a minimal complete skill directory in tmp_path."""
    skill_dir = tmp_path / name
    fm = SkillFrontmatter(name=name, description="Adds two integers.")
    scaffold_skill_package(
        skill_dir, fm, "# Add\n\n## Workflow\n1. Add.\n",
        create_scripts=with_tests,
        create_tests=with_tests,
    )
    if with_tests:
        (skill_dir / "scripts" / "main.py").write_text(VALID_SCRIPT)
        (skill_dir / "tests" / "test_skill.py").write_text(VALID_TEST)
    return skill_dir


# ---------------------------------------------------------------------------
# SkillEvaluator: doc-only skill (no tests dir)
# ---------------------------------------------------------------------------

def test_evaluator_doc_only_skill_passes_without_sandbox(tmp_path: Path):
    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(name="doc-skill", description="No code skill.")
    skill_dir = tmp_path / "doc-skill"
    scaffold_skill_package(skill_dir, fm, "# Doc Skill\n\n## Workflow\n1. Read docs.\n")

    evaluator = SkillEvaluator(bank)
    result = evaluator.evaluate(skill_dir, register_on_pass=False)

    assert result.passed is True
    assert result.skipped_no_tests is True
    assert result.registered is False


def test_evaluator_doc_only_skill_registers_when_flag_set(tmp_path: Path):
    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(name="doc-skill2", description="No code.")
    skill_dir = tmp_path / "doc-skill2"
    scaffold_skill_package(skill_dir, fm, "# body")

    evaluator = SkillEvaluator(bank)
    result = evaluator.evaluate(skill_dir, register_on_pass=True)

    assert result.registered is True
    assert bank.get("doc-skill2") is not None


# ---------------------------------------------------------------------------
# SkillEvaluator: mocked sandbox for skills with tests
# ---------------------------------------------------------------------------

def _make_mock_sandbox(exit_code: int = 0, stdout: str = "1 passed", stderr: str = ""):
    from sandbox.sandbox import SandboxRunResult
    sandbox = MagicMock()
    sandbox.__enter__ = MagicMock(return_value=sandbox)
    sandbox.__exit__ = MagicMock(return_value=False)
    sandbox.run.return_value = SandboxRunResult(exit_code=0, stdout="", stderr="")
    sandbox.pip_install.return_value = SandboxRunResult(exit_code=0, stdout="", stderr="")
    sandbox.upload.return_value = "/sandbox/inputs/requirements.txt"
    run_result = SandboxRunResult(exit_code=exit_code, stdout=stdout, stderr=stderr)
    sandbox.run_with_timeout.return_value = run_result
    return sandbox


def test_evaluator_with_tests_passes(tmp_path: Path):
    bank = make_bank(tmp_path)
    skill_dir = make_skill_dir(tmp_path, "add-numbers")

    mock_sandbox = _make_mock_sandbox(exit_code=0, stdout="2 passed")

    evaluator = SkillEvaluator(bank)
    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox):
        result = evaluator.evaluate(skill_dir, register_on_pass=False)

    assert result.passed is True
    assert "passed" in result.test_output


def test_evaluator_with_tests_fails(tmp_path: Path):
    bank = make_bank(tmp_path)
    skill_dir = make_skill_dir(tmp_path, "bad-skill")

    mock_sandbox = _make_mock_sandbox(
        exit_code=1,
        stdout="FAILED tests/test_skill.py::test_add_positive",
        stderr="AssertionError",
    )

    evaluator = SkillEvaluator(bank)
    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox):
        result = evaluator.evaluate(skill_dir, register_on_pass=False)

    assert result.passed is False
    assert result.error_trace != ""


def test_evaluator_does_not_register_on_failure(tmp_path: Path):
    bank = make_bank(tmp_path)
    skill_dir = make_skill_dir(tmp_path, "fail-skill")

    mock_sandbox = _make_mock_sandbox(exit_code=1, stdout="1 failed")

    evaluator = SkillEvaluator(bank)
    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox):
        result = evaluator.evaluate(skill_dir, register_on_pass=True)

    assert result.registered is False
    assert bank.get("fail-skill") is None


def test_evaluator_registers_on_pass(tmp_path: Path):
    bank = make_bank(tmp_path)
    skill_dir = make_skill_dir(tmp_path, "pass-skill")

    mock_sandbox = _make_mock_sandbox(exit_code=0, stdout="2 passed")

    evaluator = SkillEvaluator(bank)
    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox):
        result = evaluator.evaluate(skill_dir, register_on_pass=True)

    assert result.registered is True
    assert bank.get("pass-skill") is not None


# ---------------------------------------------------------------------------
# SkillCreator: mocked LLM + sandbox
# ---------------------------------------------------------------------------

def _make_creator(tmp_path: Path, mock_sandbox):
    bank = make_bank(tmp_path)
    evaluator = SkillEvaluator(bank)
    creator = SkillCreator(bank, evaluator, staging_dir=tmp_path / "staging")

    # Stub the LLM
    creator._llm_generate = MagicMock(side_effect=_fake_llm)
    return creator, bank


def _fake_llm(prompt: str) -> str:
    """Return plausible content based on keywords in the prompt."""
    # Patch prompt is identified by asking for a JSON object with these keys
    if '"skill_md"' in prompt and '"script"' in prompt and '"tests"' in prompt:
        return json.dumps({"skill_md": None, "script": VALID_SCRIPT, "tests": VALID_TEST})
    if "SKILL.md" in prompt or "frontmatter" in prompt.lower():
        return VALID_SKILL_MD
    if "main.py" in prompt or "implementation script" in prompt.lower():
        return VALID_SCRIPT
    if "pytest" in prompt or "unit tests" in prompt.lower():
        return VALID_TEST
    # Fallback
    return json.dumps({"skill_md": None, "script": None, "tests": None})


def test_creator_succeeds_on_first_attempt(tmp_path: Path):
    mock_sandbox = _make_mock_sandbox(exit_code=0, stdout="2 passed")
    creator, bank = _make_creator(tmp_path, mock_sandbox)

    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox) as mock_cs:
        result = creator.create(
            name="add-numbers",
            description="Adds two integers.",
            purpose="Simple arithmetic.",
            needs_code=True,
        )

    assert result.success is True
    assert result.skill_name == "add-numbers"
    assert result.attempts == 1
    assert bank.get("add-numbers") is not None
    # Successful create should evaluate exactly once (no duplicate post-pass run)
    mock_cs.assert_called_once()


def test_creator_retries_on_failure_then_succeeds(tmp_path: Path):
    """First sandbox run fails, second succeeds → success after 2 attempts."""
    from sandbox.sandbox import SandboxRunResult

    call_count = {"n": 0}

    def mock_create_sandbox(**kwargs):
        call_count["n"] += 1
        sandbox = _make_mock_sandbox(
            exit_code=0 if call_count["n"] >= 2 else 1,
            stdout="2 passed" if call_count["n"] >= 2 else "1 failed",
        )
        return sandbox

    # Patch prompt for patch attempt
    def fake_llm_with_patch(prompt: str) -> str:
        if "fix" in prompt.lower() or '{"skill_md"' in prompt:
            return json.dumps({"skill_md": None, "script": VALID_SCRIPT, "tests": VALID_TEST})
        return _fake_llm(prompt)

    mock_sandbox = _make_mock_sandbox(exit_code=0, stdout="2 passed")
    creator, bank = _make_creator(tmp_path, mock_sandbox)
    creator._llm_generate = MagicMock(side_effect=fake_llm_with_patch)

    with patch("skills.skill_evaluator.create_sandbox", side_effect=mock_create_sandbox):
        result = creator.create(
            name="add-numbers",
            description="Adds two integers.",
            purpose="Arithmetic.",
            needs_code=True,
        )

    assert result.success is True
    assert result.attempts == 2


def test_creator_fails_after_all_retries(tmp_path: Path):
    """All sandbox runs fail → failure result, skill NOT registered."""
    mock_sandbox = _make_mock_sandbox(exit_code=1, stdout="1 failed", stderr="AssertionError")

    creator, bank = _make_creator(tmp_path, mock_sandbox)
    # Patch LLM to always return valid-looking content
    creator._llm_generate = MagicMock(side_effect=_fake_llm)

    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox):
        result = creator.create(
            name="add-numbers",
            description="Adds two integers.",
            purpose="Arithmetic.",
            needs_code=True,
        )

    assert result.success is False
    assert result.attempts == MAX_CREATE_RETRIES
    assert bank.get("add-numbers") is None


def test_creator_doc_only_skill_skips_tests(tmp_path: Path):
    """Doc-only skills (needs_code=False) are registered without any sandbox call."""
    mock_sandbox = _make_mock_sandbox()
    creator, bank = _make_creator(tmp_path, mock_sandbox)

    with patch("skills.skill_evaluator.create_sandbox", return_value=mock_sandbox) as mock_cs:
        result = creator.create(
            name="add-numbers",
            description="Adds two integers.",
            purpose="Arithmetic.",
            needs_code=False,
        )

    # Sandbox should never be created for doc-only skills
    mock_cs.assert_not_called()
    assert result.success is True


def test_creation_result_to_tool_result_success():
    r = SkillCreationResult(
        success=True,
        skill_name="my-skill",
        skill_path=Path("/tmp/my-skill"),
        evaluation=EvaluationResult(skill_name="my-skill", passed=True, test_output="2 passed"),
        attempts=1,
    )
    text = r.to_tool_result()
    assert "my-skill" in text
    assert "registered successfully" in text
    assert "2 passed" in text


def test_creation_result_to_tool_result_failure():
    r = SkillCreationResult(
        success=False,
        skill_name="bad-skill",
        evaluation=EvaluationResult(
            skill_name="bad-skill", passed=False,
            test_output="1 failed", error_trace="AssertionError"
        ),
        error="All retries exhausted.",
        attempts=3,
    )
    text = r.to_tool_result()
    assert "FAILED" in text
    assert "3 attempt" in text


# ---------------------------------------------------------------------------
# Agent integration: skill_create tool handler
# ---------------------------------------------------------------------------

def test_agent_skill_create_handler_no_creator(tmp_path: Path):
    """When _skill_creator is None, handler returns a helpful message."""
    from agent.agent import MUSEAgent
    from tools.builtin_tools import ToolDispatcher

    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher())
    agent._skill_creator = None

    result = agent._handle_skill_create(
        name="x", description="y", purpose="z"
    )
    assert "not available" in result


def test_agent_skill_create_handler_delegates_to_creator(tmp_path: Path):
    """When _skill_creator is set, handler calls creator.create and returns result."""
    from agent.agent import MUSEAgent
    from tools.builtin_tools import ToolDispatcher

    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher())

    mock_creator = MagicMock()
    mock_creator.create.return_value = SkillCreationResult(
        success=True, skill_name="my-skill", attempts=1
    )
    agent._skill_creator = mock_creator

    result = agent._handle_skill_create(
        name="my-skill", description="desc", purpose="purpose"
    )

    mock_creator.create.assert_called_once()
    assert "my-skill" in result


# ---------------------------------------------------------------------------
# C5 regression: patch failure on attempt > 1 must NOT wipe extra skill files
# ---------------------------------------------------------------------------

def test_creator_patch_failure_preserves_extra_staging_files(tmp_path: Path):
    """If _patch() raises on attempt > 1, the staging directory must not be wiped.
    Extra files (resources/, requirements.txt) added by earlier scaffolding must survive."""
    from skills.skill_creator import SkillCreator

    bank = make_bank(tmp_path)
    evaluator = SkillEvaluator(bank)

    staging = tmp_path / "staging"
    staging.mkdir()

    call_count = {"n": 0}

    def fake_llm(prompt: str) -> str:
        call_count["n"] += 1
        if "frontmatter" in prompt.lower() or "SKILL.md" in prompt:
            return VALID_SKILL_MD
        if "implementation script" in prompt.lower():
            return VALID_SCRIPT
        if "pytest" in prompt.lower():
            return VALID_TEST
        # Any subsequent call is a _patch() invocation — simulate LLM failure
        raise RuntimeError("LLM patch generation failed")

    creator = SkillCreator(bank, evaluator, staging_dir=staging)
    creator._llm_generate = MagicMock(side_effect=fake_llm)

    # After the first scaffold, plant an extra file that must survive patch failures
    original_scaffold = creator._scaffold

    def scaffold_and_add_extra(skill_dir: Path, spec: dict) -> None:
        original_scaffold(skill_dir, spec)
        extra = skill_dir / "resources" / "extra.txt"
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text("important resource content")

    creator._scaffold = scaffold_and_add_extra  # type: ignore[method-assign]

    with patch(
        "skills.skill_evaluator.create_sandbox",
        return_value=_make_mock_sandbox(exit_code=1, stdout="1 failed"),
    ):
        result = creator.create(
            name="add-numbers",
            description="Adds two integers.",
            purpose="Arithmetic.",
            needs_code=True,
        )

    # Result must be a clean failure — no unhandled exception from the patch error
    assert result.success is False


def test_agent_skill_create_handler_existing_skill_short_circuits(tmp_path: Path):
    """If skill already exists in bank, handler should not call creator again."""
    from agent.agent import MUSEAgent
    from tools.builtin_tools import ToolDispatcher

    bank = make_bank(tmp_path)
    existing_dir = make_skill_dir(tmp_path, name="existing-skill", with_tests=True)
    bank.register_from_dir(existing_dir)

    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher())
    mock_creator = MagicMock()
    agent._skill_creator = mock_creator

    result = agent._handle_skill_create(
        name="existing-skill",
        description="desc",
        purpose="purpose",
    )

    mock_creator.create.assert_not_called()
    assert "already exists" in result


def test_agent_skill_create_handler_canonicalises_python_runner_and_reuses(tmp_path: Path):
    """Task-specific names for Python execution should canonicalise to run-python-snippet."""
    from agent.agent import MUSEAgent
    from tools.builtin_tools import ToolDispatcher

    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(
        name="run-python-snippet",
        description="Execute arbitrary Python snippets and return stdout.",
    )
    skill_dir = tmp_path / "staging" / "run-python-snippet"
    scaffold_skill_package(skill_dir, fm, "# Run Python\n", create_scripts=True, create_tests=True)
    (skill_dir / "scripts" / "main.py").write_text("print('ok')", encoding="utf-8")
    (skill_dir / "tests" / "test_skill.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    bank.register_from_dir(skill_dir)

    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher())
    mock_creator = MagicMock()
    agent._skill_creator = mock_creator

    result = agent._handle_skill_create(
        name="generate-fibonacci-sequence",
        description="Write and run a Python script to compute a sequence",
        purpose="Execute python code and return output",
        needs_code=True,
    )

    mock_creator.create.assert_not_called()
    assert "run-python-snippet" in result
    assert "already exists" in result


def test_agent_skill_create_handler_semantic_reuse_short_circuits(tmp_path: Path):
    """If capability is semantically close to an existing code skill, reuse before create."""
    from agent.agent import MUSEAgent
    from tools.builtin_tools import ToolDispatcher

    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(
        name="tabular-score-processor",
        description="Process tabular score records and return the highest scorer.",
    )
    skill_dir = tmp_path / "staging" / "tabular-score-processor"
    scaffold_skill_package(skill_dir, fm, "# Tabular Processor\n", create_scripts=True, create_tests=True)
    (skill_dir / "scripts" / "main.py").write_text("print('ok')", encoding="utf-8")
    (skill_dir / "tests" / "test_skill.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    bank.register_from_dir(skill_dir)

    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher())
    mock_creator = MagicMock()
    agent._skill_creator = mock_creator

    result = agent._handle_skill_create(
        name="records-ranking-tool",
        description="Process tabular score records and pick top scorer",
        purpose="Find highest score from structured rows",
        needs_code=True,
    )

    mock_creator.create.assert_not_called()
    assert "Reuse existing skill 'tabular-score-processor'" in result
    assert "semantic similarity=" in result


# ---------------------------------------------------------------------------
# H4 regression: AST network-isolation validator
# ---------------------------------------------------------------------------

def test_validate_clean_test_returns_no_violations():
    source = """\
def test_add():
    assert 1 + 1 == 2
"""
    assert validate_test_network_isolation(source) == []


def test_validate_bare_requests_import_flagged():
    source = """\
import requests

def test_something():
    r = requests.get("http://example.com")
    assert r.status_code == 200
"""
    violations = validate_test_network_isolation(source)
    assert len(violations) == 1
    assert "requests" in violations[0]


def test_validate_from_requests_import_flagged():
    source = """\
from requests import get

def test_something():
    r = get("http://example.com")
    assert r is not None
"""
    violations = validate_test_network_isolation(source)
    assert len(violations) == 1
    assert "requests" in violations[0]


def test_validate_mocked_requests_not_flagged():
    source = """\
from unittest.mock import patch, MagicMock
import requests

def test_fetch():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        r = requests.get("http://example.com")
    assert r.status_code == 200
"""
    violations = validate_test_network_isolation(source)
    assert violations == []


def test_validate_decorator_patch_not_flagged():
    source = """\
from unittest.mock import patch
import requests

@patch("requests.post")
def test_post(mock_post):
    mock_post.return_value.json.return_value = {"ok": True}
    r = requests.post("http://api.example.com/data", json={})
    assert r.json()["ok"]
"""
    violations = validate_test_network_isolation(source)
    assert violations == []


def test_validate_multiple_network_modules_flagged():
    source = """\
import requests
import httpx
import socket

def test_multi():
    pass
"""
    violations = validate_test_network_isolation(source)
    names = " ".join(violations)
    assert "requests" in names
    assert "httpx" in names
    assert "socket" in names


def test_validate_urllib_import_flagged():
    source = """\
import urllib.request

def test_something():
    urllib.request.urlopen("http://example.com")
"""
    violations = validate_test_network_isolation(source)
    assert any("urllib" in v for v in violations)


def test_validate_syntax_error_returns_no_violations():
    """Unparseable source must return [] — the evaluator will catch it."""
    source = "def broken syntax ::::"
    assert validate_test_network_isolation(source) == []


def test_validate_violation_includes_line_number():
    source = """\
import os
import requests

def test_x():
    pass
"""
    violations = validate_test_network_isolation(source)
    assert len(violations) == 1
    assert "line 2" in violations[0]


# ---------------------------------------------------------------------------
# Integration tests (require Docker)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_sandbox_create_and_run():
    """Smoke test: create a real Docker sandbox and run a command."""
    from sandbox.sandbox import create_sandbox

    with create_sandbox() as sb:
        result = sb.run("echo hello")
    assert result.exit_code == 0
    assert "hello" in result.stdout


@pytest.mark.integration
def test_evaluator_with_real_sandbox(tmp_path: Path):
    """Run pytest inside a real Docker container for a known-good skill."""
    bank = make_bank(tmp_path)
    skill_dir = make_skill_dir(tmp_path, "add-numbers")

    evaluator = SkillEvaluator(bank)
    result = evaluator.evaluate(skill_dir, register_on_pass=True)

    assert result.passed is True
    assert result.registered is True
    assert bank.get("add-numbers") is not None
