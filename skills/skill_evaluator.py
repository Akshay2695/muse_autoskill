"""
SkillEvaluator: the create → evaluate → register loop.

The paper (§3.2) mandates:
  1. After creation, run the skill's tests/ inside a sandbox.
  2. Only register the skill in the SkillBank if ALL tests pass.
  3. If tests fail, return the error trace so the caller (SkillCreator)
     can patch the skill and retry.

The evaluator is intentionally thin — it knows nothing about how the skill
was generated; it only needs the skill directory, a sandbox factory, and
a SkillBank to register into.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import EXEC_CODE_TIMEOUT_SECONDS, SANDBOX_IMAGE
from sandbox.sandbox import SandboxHandle, SandboxRunResult, create_sandbox
from skills.skill_bank import SkillBank
from skills.skill_schema import SkillPackage, load_skill_package

logger = logging.getLogger(__name__)

# Pytest exit codes
_PYTEST_EXIT_OK = 0
_PYTEST_EXIT_TESTSFAILED = 1
_PYTEST_EXIT_INTERRUPTED = 2
_PYTEST_EXIT_INTERNALERROR = 3
_PYTEST_EXIT_USAGEERROR = 4
_PYTEST_EXIT_NOTESTSCOLLECTED = 5


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """Outcome of evaluating a single skill package."""
    skill_name: str
    passed: bool
    test_output: str = ""
    error_trace: str = ""
    registered: bool = False
    skipped_no_tests: bool = False

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [f"EvaluationResult[{status}] skill={self.skill_name}"]
        if self.skipped_no_tests:
            lines.append("  (no tests directory — skipped evaluation)")
        if self.test_output:
            lines.append(self.test_output)
        if self.error_trace:
            lines.append(f"Error trace:\n{self.error_trace}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# SkillEvaluator
# ---------------------------------------------------------------------------

class SkillEvaluator:
    """
    Runs a skill's pytest suite inside an isolated Docker sandbox and
    decides whether to register it in the SkillBank.

    Parameters
    ----------
    skill_bank    : SkillBank to register passing skills into
    sandbox_image : Docker image used for test execution
    timeout       : per-test-suite timeout in seconds
    """

    def __init__(
        self,
        skill_bank: SkillBank,
        *,
        sandbox_image: str = SANDBOX_IMAGE,
        timeout: int = EXEC_CODE_TIMEOUT_SECONDS,
    ):
        self.skill_bank = skill_bank
        self.sandbox_image = sandbox_image
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        skill_dir: Path,
        *,
        register_on_pass: bool = True,
        overwrite: bool = False,
        allow_network: bool = False,
    ) -> EvaluationResult:
        """
        Evaluate a skill directory.

        Steps
        -----
        1. Load the SkillPackage from *skill_dir*.
        2. If no tests/ directory exists, mark as passed (doc-only skills
           are exempt from evaluation per the paper's dominant pattern).
        3. Otherwise, upload the skill to a fresh sandbox, install any
           requirements, and run pytest.
        4. If all tests pass and register_on_pass=True, register in bank.
        5. Return an EvaluationResult with full output for the caller.
        """
        skill_dir = Path(skill_dir)
        pkg = load_skill_package(skill_dir)

        if not pkg.has_tests:
            if pkg.has_scripts:
                # Code skill with no tests — refuse to auto-pass.
                # The skill creator must generate a tests/test_skill.py first.
                logger.warning(
                    "Skill '%s' has scripts but no tests — FAILING (tests required).",
                    pkg.name,
                )
                return EvaluationResult(
                    skill_name=pkg.name,
                    passed=False,
                    error_trace=(
                        f"Skill '{pkg.name}' has executable code in scripts/ but no "
                        "tests/ directory. Tests are required for all code skills. "
                        "Add a tests/test_skill.py that mocks external calls and "
                        "verifies the script logic, then re-evaluate."
                    ),
                )
            # Pure doc-only skill (no scripts, no tests) — safe to register
            # as a reference/documentation skill (e.g. builtin web-search).
            logger.info(
                "Skill '%s' has no scripts or tests — registering as doc-only.",
                pkg.name,
            )
            result = EvaluationResult(
                skill_name=pkg.name,
                passed=True,
                skipped_no_tests=True,
            )
            if register_on_pass:
                self._register(pkg, overwrite=overwrite)
                result.registered = True
            return result

        logger.info("Evaluating skill '%s' in sandbox...", pkg.name)
        with create_sandbox(image=self.sandbox_image, allow_network=allow_network) as sandbox:
            test_output, passed, error_trace = self._run_tests(sandbox, pkg)

        result = EvaluationResult(
            skill_name=pkg.name,
            passed=passed,
            test_output=test_output,
            error_trace=error_trace,
        )

        if passed:
            if register_on_pass:
                self._register(pkg, overwrite=overwrite)
                result.registered = True
            logger.info("Skill '%s' passed evaluation.", pkg.name)
        else:
            self.skill_bank.record_failure(pkg.name) if pkg.name in self.skill_bank else None
            logger.warning("Skill '%s' FAILED evaluation.", pkg.name)

        return result

    # ------------------------------------------------------------------
    # Internal: test execution
    # ------------------------------------------------------------------

    def _run_tests(
        self,
        sandbox: SandboxHandle,
        pkg: SkillPackage,
    ) -> tuple[str, bool, str]:
        """
        Upload the skill package to the sandbox and run pytest.

        Returns (test_output, passed, error_trace).
        """
        remote_skill_dir = f"/sandbox/inputs/{pkg.name}"

        # Upload entire skill directory as individual files
        self._upload_dir(sandbox, pkg.path, remote_skill_dir)

        # pytest and requests are pre-installed in the sandbox startup command.
        # Only install skill-specific requirements if present.
        req_file = pkg.path / "requirements.txt"
        if req_file.exists():
            remote_req = sandbox.upload(req_file, remote_name="requirements.txt")
            sandbox.run(f"pip install --quiet -r {remote_req}")

        # Run pytest with the skill directory on PYTHONPATH so test files can
        # import the skill's own modules (e.g. `from skill import ...`).
        run_result: SandboxRunResult = sandbox.run_with_timeout(
            f"PYTHONPATH={remote_skill_dir} python -m pytest {remote_skill_dir}/tests"
            f" -v --tb=short --rootdir={remote_skill_dir} 2>&1",
            timeout=self.timeout,
        )

        combined_output = run_result.stdout + run_result.stderr
        passed = run_result.success and run_result.exit_code in (
            _PYTEST_EXIT_OK,
        )
        error_trace = "" if passed else combined_output

        return combined_output, passed, error_trace

    # ------------------------------------------------------------------
    # Internal: upload directory tree
    # ------------------------------------------------------------------

    @staticmethod
    def _upload_dir(
        sandbox: SandboxHandle,
        local_dir: Path,
        remote_dir: str,
    ) -> None:
        """
        Recursively upload all files in *local_dir* to *remote_dir* in the
        sandbox, preserving relative structure.
        """
        sandbox.run(f"mkdir -p {remote_dir}")
        for fpath in sorted(local_dir.rglob("*")):
            if fpath.is_dir():
                rel = fpath.relative_to(local_dir)
                sandbox.run(f"mkdir -p {remote_dir}/{rel}")
                continue
            # Skip hidden files (e.g. .memory.md, .meta.json) — not needed for tests
            if fpath.name.startswith("."):
                continue
            rel = fpath.relative_to(local_dir)
            remote_name = str(rel)
            content = fpath.read_bytes()
            # Use upload_content for text files, raw bytes otherwise
            try:
                text = content.decode("utf-8")
                sandbox.upload_content(text, remote_name=f"{remote_dir}/{rel}")
            except UnicodeDecodeError:
                # Binary file — write via base64 round-trip
                import base64
                b64 = base64.b64encode(content).decode()
                sandbox.run(
                    f"echo '{b64}' | base64 -d > {remote_dir}/{rel}"
                )

    # ------------------------------------------------------------------
    # Internal: registration
    # ------------------------------------------------------------------

    def _register(self, pkg: SkillPackage, *, overwrite: bool) -> None:
        self.skill_bank.register(pkg, overwrite=overwrite)


def pkg_rel(remote_dir: str, rel: Path) -> str:
    """Build the flat remote_name key used by upload_content."""
    # We upload files with their relative path embedded in the name so that
    # put_archive can reconstruct the tree under remote_dir correctly.
    return str(rel)
