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

import ast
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
    OPENAI_MODEL,
    SKILL_BANK_DIR,
    build_openai_client,
    resolve_model,
)
from skills.skill_bank import SkillBank
from skills.skill_evaluator import EvaluationResult, SkillEvaluator
from skills.skill_schema import (
    SkillFrontmatter,
    render_skill_md,
    scaffold_skill_package,
)

logger = logging.getLogger(__name__)

MAX_CREATE_RETRIES = 5

# Network-touching modules that must be mocked in skill tests.
_NETWORK_MODULES = frozenset({"requests", "httpx", "urllib", "socket", "aiohttp", "urllib3"})


def validate_test_network_isolation(source: str) -> list[str]:
    """AST-parse *source* and return a list of violation descriptions.

    A violation is any import of a known network module (``requests``,
    ``httpx``, ``urllib``, ``socket``, ``aiohttp``, ``urllib3``) that does
    **not** appear exclusively inside a ``unittest.mock.patch`` decorator or
    a ``with patch(...)`` context manager.

    The check is intentionally conservative: it only flags top-level and
    function-body imports that are not guarded by any ``patch`` usage in the
    same scope.  False negatives (missed violations) are acceptable; we never
    want to block a correctly-written test.

    Returns an empty list when the source cannot be parsed (syntax error) —
    the evaluator will surface the parse error through the normal pytest run.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    # Collect all names that appear as arguments to patch() calls anywhere in
    # the file — if a module name appears here we consider it "mocked".
    patched_targets: set[str] = set()
    for node in ast.walk(tree):
        # Match: patch("requests.get"), patch.object(requests, ...), @patch(...)
        if isinstance(node, ast.Call):
            func = node.func
            # Direct call: patch("some.module.attr") or patch.object(...)
            is_patch = (
                (isinstance(func, ast.Name) and func.id == "patch")
                or (isinstance(func, ast.Attribute) and func.attr in ("patch", "object"))
            )
            if is_patch and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                    patched_targets.add(first_arg.value.split(".")[0])

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _NETWORK_MODULES and top not in patched_targets:
                    violations.append(
                        f"line {node.lineno}: `import {alias.name}` — "
                        f"network module imported without a patch() guard"
                    )
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            if module in _NETWORK_MODULES and module not in patched_targets:
                violations.append(
                    f"line {node.lineno}: `from {node.module} import ...` — "
                    f"network module imported without a patch() guard"
                )

    return violations


def _warn_network_violations(source: str, path: Path, skill_name: str) -> None:
    """Log a warning for each network-isolation violation found in *source*."""
    violations = validate_test_network_isolation(source)
    if violations:
        logger.warning(
            "Skill '%s' test file %s has %d network-isolation violation(s) — "
            "these imports must be mocked or tests will fail in the sandbox:\n  %s",
            skill_name,
            path.name,
            len(violations),
            "\n  ".join(violations),
        )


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
Needs network     : {needs_network}

Write a pytest test file `tests/test_skill.py` that:
1. Imports or invokes `scripts/main.py` to exercise the skill.
2. Contains at least 2 test functions (test_ prefix).
3. Uses only pytest and stdlib — no external dependencies unless they are
   standard for this type of skill (e.g. pandas for data tasks).
4. Each test must include at least one `assert` statement.
5. Tests must be runnable with `python -m pytest tests/ -v` from the skill root.

CRITICAL — if needs_network is True OR the skill calls any external HTTP/API/service:
  - NEVER make real network calls in tests. The sandbox may have no internet.
  - Mock ALL external calls at the boundary using `unittest.mock.patch` or
    `unittest.mock.MagicMock`. For example:
      from unittest.mock import patch, MagicMock
      with patch('scripts.main.requests.get') as mock_get:
          mock_get.return_value.status_code = 200
          mock_get.return_value.text = 'fake response'
          result = main.run(...)
  - Test the LOGIC of the script (parsing, error handling, output format),
    not whether the external service is reachable.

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

Fix the SCRIPT to make the tests pass. Do NOT weaken or remove test assertions.
Only update the tests if they contain a genuine bug (e.g. wrong import path).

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
        client: Optional[openai.OpenAI] = None,
    ):
        self.skill_bank = skill_bank
        self.evaluator = evaluator
        self.model = resolve_model(model or OPENAI_MODEL)
        self.staging_dir = staging_dir
        self._client: Optional[openai.OpenAI] = client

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
        needs_network: bool = False,
        workflow: str = "",
    ) -> SkillCreationResult:
        """
        Run the full create → evaluate → register loop.

        Returns a SkillCreationResult regardless of success/failure.
        """
        inputs = inputs or []
        outputs = outputs or []

        logger.info("Creating skill '%s' (needs_code=%s, needs_network=%s)", name, needs_code, needs_network)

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
                needs_network=needs_network,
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
        needs_network: bool,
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
            needs_network=needs_network,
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
                if attempt == 1:
                    # Scaffold failure on the very first attempt — wipe and retry once.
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
                else:
                    # Patch generation failed — preserve the existing staging files
                    # (resources/, requirements.txt, etc.) rather than wiping.
                    # We fall through to evaluation so we can still try the current files.
                    logger.warning(
                        "Patch generation failed on attempt %d for '%s'; "
                        "evaluating existing files as-is.",
                        attempt,
                        name,
                    )

            # Evaluate (skip registration here; we register only after loop)
            last_eval = self.evaluator.evaluate(
                skill_dir,
                register_on_pass=False,
                allow_network=needs_network,
            )

            if last_eval.passed:
                # Register now without re-running tests (already passed above)
                self.skill_bank.register_from_dir(skill_dir, overwrite=True)
                registered_pkg = self.skill_bank.get(name)
                return SkillCreationResult(
                    success=True,
                    skill_name=name,
                    skill_path=registered_pkg.path if registered_pkg else skill_dir,
                    evaluation=last_eval,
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
                    needs_network=spec["needs_network"],
                )
            )
            (skill_dir / "tests" / "test_skill.py").write_text(
                test_content, encoding="utf-8"
            )
            _warn_network_violations(test_content, skill_dir / "tests" / "test_skill.py", name)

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
                error_trace=error_trace[:4000],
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
            _warn_network_violations(patch["tests"], test_path, spec["name"])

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
            self._client = build_openai_client(timeout=MODEL_TIMEOUT_SECONDS)
        return self._client

    def set_client(self, client: openai.OpenAI) -> None:
        """Replace the LLM client (e.g. to share the agent's client)."""
        self._client = client
