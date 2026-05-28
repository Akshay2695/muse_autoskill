"""
SkillCreator: LLM-driven skill generation pipeline.

The paper (§3.2) describes the create → evaluate → register loop:

  1. Agent calls skill_create with a high-level spec.
  2. The system generates SKILL.md (interface) + optional scripts/ + tests/.
  3. SkillEvaluator runs the tests in a sandbox.
  4. If tests pass  → register in SkillBank, return success.
  5. If tests fail  → inspect error trace, patch the skill, retry (max 3×).
  6. If all retries fail → do NOT register, return failure.

All LLM calls go through the same OpenAI client used by the agent, keeping
the implementation DRY.  Prompts are deliberately minimal so the model can
bring its full reasoning to bear.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import openai

from config import (
    MAX_TOKENS,
    MODEL_TIMEOUT_SECONDS,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    SKILL_BANK_DIR,
)
from skills.skill_bank import SkillBank
from skills.skill_evaluator import EvaluationResult, SkillEvaluator
from skills.skill_schema import (
    SkillFrontmatter,
    render_skill_md,
    scaffold_skill_package,
)

logger = logging.getLogger(__name__)

MAX_CREATE_RETRIES = 3


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class SkillCreationResult:
    """Outcome of a skill_create call."""
    success: bool
    skill_name: str
    skill_path: Optional[Path] = None
    evaluation: Optional[EvaluationResult] = None
    error: Optional[str] = None
    attempts: int = 0

    def to_tool_result(self) -> str:
        """Format as a string returned to the agent via the tool dispatcher."""
        if self.success:
            return (
                f"Skill '{self.skill_name}' created and registered successfully.\n"
                f"Path: {self.skill_path}\n"
                f"Test output:\n{self.evaluation.test_output if self.evaluation else '(doc-only)'}"
            )
        return (
            f"Skill '{self.skill_name}' creation FAILED after {self.attempts} attempt(s).\n"
            f"Error: {self.error}\n"
            f"Last test output:\n{self.evaluation.test_output if self.evaluation else ''}"
        )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SKILL_MD_PROMPT = """\
You are an expert software engineer writing a reusable skill package for an AI agent.

Generate a complete SKILL.md file for the following specification.
The SKILL.md must begin with a YAML frontmatter block (delimited by ---) followed by a Markdown body.

Required frontmatter fields:
  name: {name}          # MUST match exactly
  description: <one-paragraph description>
  version: "1.0.0"
  inputs: <list of input parameter names>
  outputs: <list of output value names>
  tags: <relevant tags>

Required Markdown sections after the frontmatter:
  # <Skill Title>
  ## When to use
  ## Core principles
  ## Recommended tools and libraries
  ## Workflow

Specification:
  Name        : {name}
  Description : {description}
  Purpose     : {purpose}
  Inputs      : {inputs}
  Outputs     : {outputs}
  Needs code  : {needs_code}
  Workflow    : {workflow}

Output ONLY the raw SKILL.md content. No commentary, no markdown fences.
"""

_SCRIPT_PROMPT = """\
You are writing the main implementation script for a reusable AI agent skill.

Skill name        : {name}
Skill description : {description}
Purpose           : {purpose}
Inputs            : {inputs}
Outputs           : {outputs}
Workflow          : {workflow}

Write a Python script `main.py` that implements this skill.
The script must:
1. Accept inputs via command-line arguments (use argparse) OR by being imported as a module.
2. Print or return the outputs in a clear, parseable format.
3. Handle errors gracefully with informative messages.
4. Be self-contained (import only stdlib or common packages).

Output ONLY the raw Python source code. No commentary, no markdown fences.
"""

_TESTS_PROMPT = """\
You are writing pytest unit tests for an AI agent skill.

Skill name        : {name}
Skill description : {description}
Inputs            : {inputs}
Outputs           : {outputs}
Script path       : scripts/main.py (relative to skill root)

Write a pytest test file `tests/test_skill.py` that:
1. Imports or invokes `scripts/main.py` to exercise the skill.
2. Contains at least 2 test functions (test_ prefix).
3. Uses only pytest and stdlib — no external dependencies unless they are
   standard for this type of skill (e.g. pandas for data tasks).
4. Each test must include at least one `assert` statement.
5. Tests must be runnable with `python -m pytest tests/ -v` from the skill root.

Output ONLY the raw Python source code. No commentary, no markdown fences.
"""

_PATCH_PROMPT = """\
A skill's tests failed. Your job is to fix the skill.

Skill name      : {name}
Test failure    : 
{error_trace}

Current SKILL.md:
{skill_md}

Current scripts/main.py:
{script_content}

Current tests/test_skill.py:
{test_content}

Return a JSON object with exactly these keys (include only the files that need changes):
{{
  "skill_md": "<new SKILL.md content or null>",
  "script": "<new scripts/main.py content or null>",
  "tests": "<new tests/test_skill.py content or null>"
}}

Output ONLY the JSON. No commentary.
"""


# ---------------------------------------------------------------------------
# SkillCreator
# ---------------------------------------------------------------------------

class SkillCreator:
    """
    Generates and registers new skills using the LLM.

    Parameters
    ----------
    skill_bank  : SkillBank to register skills into
    evaluator   : SkillEvaluator that runs tests in the sandbox
    model       : OpenAI model name (defaults to config)
    staging_dir : temp directory for assembling skills before evaluation;
                  if None, a system tempdir is used per creation call
    """

    def __init__(
        self,
        skill_bank: SkillBank,
        evaluator: SkillEvaluator,
        *,
        model: Optional[str] = None,
        staging_dir: Optional[Path] = None,
    ):
        self.skill_bank = skill_bank
        self.evaluator = evaluator
        self.model = model or OPENAI_MODEL
        self.staging_dir = staging_dir
        self._client: Optional[openai.OpenAI] = None

    # ------------------------------------------------------------------
    # Public API (called by the agent's skill_create tool handler)
    # ------------------------------------------------------------------

    def create(
        self,
        name: str,
        description: str,
        purpose: str,
        *,
        inputs: Optional[list[str]] = None,
        outputs: Optional[list[str]] = None,
        needs_code: bool = False,
        workflow: str = "",
    ) -> SkillCreationResult:
        """
        Run the full create → evaluate → register loop.

        Returns a SkillCreationResult regardless of success/failure.
        """
        inputs = inputs or []
        outputs = outputs or []

        logger.info("Creating skill '%s' (needs_code=%s)", name, needs_code)

        # Use a temporary staging directory for this skill
        tmp_root = self.staging_dir or Path(tempfile.mkdtemp(prefix="autoskill_"))
        skill_dir = tmp_root / name

        try:
            return self._create_with_retries(
                name=name,
                description=description,
                purpose=purpose,
                inputs=inputs,
                outputs=outputs,
                needs_code=needs_code,
                workflow=workflow,
                skill_dir=skill_dir,
            )
        finally:
            # Clean up staging dir if we created it
            if self.staging_dir is None and tmp_root.exists():
                shutil.rmtree(tmp_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def _create_with_retries(
        self,
        name: str,
        description: str,
        purpose: str,
        inputs: list[str],
        outputs: list[str],
        needs_code: bool,
        workflow: str,
        skill_dir: Path,
    ) -> SkillCreationResult:
        spec = dict(
            name=name,
            description=description,
            purpose=purpose,
            inputs=inputs,
            outputs=outputs,
            needs_code=needs_code,
            workflow=workflow,
        )
        last_eval: Optional[EvaluationResult] = None

        for attempt in range(1, MAX_CREATE_RETRIES + 1):
            logger.info("Skill creation attempt %d/%d for '%s'", attempt, MAX_CREATE_RETRIES, name)

            try:
                if attempt == 1:
                    # Fresh scaffold — wipe any stale directory first
                    if skill_dir.exists():
                        shutil.rmtree(skill_dir)
                    self._scaffold(skill_dir, spec)
                else:
                    # Patch modifies the existing directory in-place;
                    # do NOT delete it before patching.
                    self._patch(skill_dir, spec, last_eval.error_trace)
            except Exception as exc:
                logger.error("Generation failed on attempt %d: %s", attempt, exc)
                # Soft failure — log and continue to next attempt with a
                # fresh scaffold rather than aborting the whole loop.
                if skill_dir.exists():
                    shutil.rmtree(skill_dir)
                try:
                    self._scaffold(skill_dir, spec)
                except Exception as inner_exc:
                    logger.error("Re-scaffold also failed: %s", inner_exc)
                    return SkillCreationResult(
                        success=False,
                        skill_name=name,
                        error=f"Scaffolding error: {inner_exc}",
                        attempts=attempt,
                    )

            # Evaluate (skip registration here; we register only after loop)
            last_eval = self.evaluator.evaluate(
                skill_dir,
                register_on_pass=False,
            )

            if last_eval.passed:
                # Register now
                final_eval = self.evaluator.evaluate(
                    skill_dir,
                    register_on_pass=True,
                    overwrite=True,
                )
                registered_pkg = self.skill_bank.get(name)
                return SkillCreationResult(
                    success=True,
                    skill_name=name,
                    skill_path=registered_pkg.path if registered_pkg else skill_dir,
                    evaluation=final_eval,
                    attempts=attempt,
                )

            logger.warning(
                "Attempt %d failed for '%s':\n%s",
                attempt,
                name,
                last_eval.error_trace[:500],
            )

        # All retries exhausted
        return SkillCreationResult(
            success=False,
            skill_name=name,
            evaluation=last_eval,
            error="All retries exhausted. Tests still failing.",
            attempts=MAX_CREATE_RETRIES,
        )

    # ------------------------------------------------------------------
    # Scaffolding (first attempt)
    # ------------------------------------------------------------------

    def _scaffold(self, skill_dir: Path, spec: dict) -> None:
        """Generate and write all skill files from scratch."""
        name = spec["name"]

        # 1. Generate SKILL.md
        skill_md_content = self._llm_generate(
            _SKILL_MD_PROMPT.format(
                name=name,
                description=spec["description"],
                purpose=spec["purpose"],
                inputs=", ".join(spec["inputs"]) or "none",
                outputs=", ".join(spec["outputs"]) or "none",
                needs_code=spec["needs_code"],
                workflow=spec["workflow"] or "Not specified.",
            )
        )

        # Parse and validate frontmatter before writing
        from skills.skill_schema import parse_skill_md
        fm, body = parse_skill_md(skill_md_content)

        # Scaffold the directory
        scaffold_skill_package(
            skill_dir,
            fm,
            body,
            create_scripts=spec["needs_code"],
            create_tests=spec["needs_code"],
        )

        if spec["needs_code"]:
            # 2. Generate scripts/main.py
            script_content = self._llm_generate(
                _SCRIPT_PROMPT.format(
                    name=name,
                    description=spec["description"],
                    purpose=spec["purpose"],
                    inputs=", ".join(spec["inputs"]) or "none",
                    outputs=", ".join(spec["outputs"]) or "none",
                    workflow=spec["workflow"] or "Not specified.",
                )
            )
            (skill_dir / "scripts" / "main.py").write_text(
                script_content, encoding="utf-8"
            )

            # 3. Generate tests/test_skill.py
            test_content = self._llm_generate(
                _TESTS_PROMPT.format(
                    name=name,
                    description=spec["description"],
                    inputs=", ".join(spec["inputs"]) or "none",
                    outputs=", ".join(spec["outputs"]) or "none",
                )
            )
            (skill_dir / "tests" / "test_skill.py").write_text(
                test_content, encoding="utf-8"
            )

    # ------------------------------------------------------------------
    # Patching (retry attempts)
    # ------------------------------------------------------------------

    def _patch(self, skill_dir: Path, spec: dict, error_trace: str) -> None:
        """Patch an existing skill directory based on the test failure trace."""
        name = spec["name"]
        skill_md_path = skill_dir / "SKILL.md"
        script_path = skill_dir / "scripts" / "main.py"
        test_path = skill_dir / "tests" / "test_skill.py"

        skill_md = skill_md_path.read_text(encoding="utf-8") if skill_md_path.exists() else ""
        script_content = script_path.read_text(encoding="utf-8") if script_path.exists() else ""
        test_content = test_path.read_text(encoding="utf-8") if test_path.exists() else ""

        patch_json = self._llm_generate(
            _PATCH_PROMPT.format(
                name=name,
                error_trace=error_trace[:2000],
                skill_md=skill_md[:1000],
                script_content=script_content[:2000],
                test_content=test_content[:2000],
            )
        )

        try:
            patch = json.loads(patch_json)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            import re
            m = re.search(r"\{.*\}", patch_json, re.DOTALL)
            if m:
                patch = json.loads(m.group())
            else:
                raise ValueError(f"LLM returned non-JSON patch: {patch_json[:200]}")

        if patch.get("skill_md"):
            skill_md_path.write_text(patch["skill_md"], encoding="utf-8")
        if patch.get("script") and script_path.parent.exists():
            script_path.write_text(patch["script"], encoding="utf-8")
        if patch.get("tests") and test_path.parent.exists():
            test_path.write_text(patch["tests"], encoding="utf-8")

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    def _llm_generate(self, prompt: str) -> str:
        """Call the LLM with a single user message and return the raw text."""
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()

    def _get_client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = openai.OpenAI(
                api_key=OPENAI_API_KEY or None,
                timeout=MODEL_TIMEOUT_SECONDS,
            )
        return self._client
