"""
SkillRefiner: detect degraded skills and patch them back to health.

The paper (§3.5) describes the refinement loop:
  1. A skill is considered *degraded* when its consecutive failure count
     reaches PRUNE_FAILURE_THRESHOLD.
  2. The refiner re-runs the skill's tests in a sandbox.
  3. If tests still fail, it calls the LLM with the failure trace to produce
     a patch (same JSON patch format as SkillCreator._patch).
  4. If the patched version passes, the bank entry is updated in place.
  5. If all retries fail, the skill is left unchanged (pruning is a separate
     decision handled by SkillManager in Phase 7).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import openai

from config import (
    MAX_TOKENS,
    MODEL_TIMEOUT_SECONDS,
    OPENAI_MODEL,
    PRUNE_FAILURE_THRESHOLD,
    build_openai_client,
    resolve_model,
)
from skills.skill_bank import SkillBank
from skills.skill_evaluator import EvaluationResult, SkillEvaluator

logger = logging.getLogger(__name__)

MAX_REFINE_RETRIES = 3

_REFINE_PATCH_PROMPT = """\
A registered skill is failing its tests. Patch it so the tests pass.

Skill name    : {name}
Test failure  :
{error_trace}

Current SKILL.md:
{skill_md}

Current scripts/main.py:
{script_content}

Current tests/test_skill.py:
{test_content}

Return a JSON object with exactly these keys (set to null if unchanged):
{{
  "skill_md": "<new SKILL.md content or null>",
  "script": "<new scripts/main.py content or null>",
  "tests": "<new tests/test_skill.py content or null>"
}}

Output ONLY the JSON. No commentary.
"""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class RefinementResult:
    """Outcome of a single skill refinement attempt."""
    skill_name: str
    refined: bool
    attempts: int = 0
    evaluation: Optional[EvaluationResult] = None
    error: Optional[str] = None

    def __str__(self) -> str:
        status = "REFINED" if self.refined else "FAILED"
        return (
            f"RefinementResult[{status}] skill={self.skill_name} "
            f"attempts={self.attempts}"
        )


# ---------------------------------------------------------------------------
# SkillRefiner
# ---------------------------------------------------------------------------

class SkillRefiner:
    """
    Patches degraded skills back to a passing state.

    Parameters
    ----------
    skill_bank : SkillBank holding the live skill registry
    evaluator  : SkillEvaluator for running tests in the sandbox
    model      : OpenAI model to use for patch generation
    """

    def __init__(
        self,
        skill_bank: SkillBank,
        evaluator: SkillEvaluator,
        *,
        model: Optional[str] = None,
        client: Optional[openai.OpenAI] = None,
    ):
        self.skill_bank = skill_bank
        self.evaluator = evaluator
        self.model = resolve_model(model or OPENAI_MODEL)
        self._client: Optional[openai.OpenAI] = client

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def degraded_skills(self) -> list[str]:
        """Return names of skills whose failure count ≥ PRUNE_FAILURE_THRESHOLD."""
        result = []
        for name in self.skill_bank.names():
            meta = self.skill_bank.get_meta(name)
            if meta and meta.failure_count >= PRUNE_FAILURE_THRESHOLD:
                result.append(name)
        return result

    def refine(self, skill_name: str) -> RefinementResult:
        """
        Attempt to patch *skill_name* until its tests pass.

        Returns a RefinementResult indicating success/failure.
        The skill bank is updated in place on success.
        """
        pkg = self.skill_bank.get(skill_name)
        if pkg is None:
            return RefinementResult(
                skill_name=skill_name,
                refined=False,
                error=f"Skill '{skill_name}' not found in bank.",
            )

        if not pkg.has_tests:
            # Doc-only skill: reset failure counter and mark as refined
            logger.info("Skill '%s' has no tests — resetting failure counter.", skill_name)
            self.skill_bank.reset_failure(skill_name)
            return RefinementResult(skill_name=skill_name, refined=True, attempts=0)

        # Work on a temporary copy so we never corrupt the live skill
        with tempfile.TemporaryDirectory(prefix="autoskill_refine_") as tmpdir:
            work_dir = Path(tmpdir) / skill_name
            shutil.copytree(str(pkg.path), str(work_dir))
            return self._refine_loop(skill_name, work_dir)

    def refine_all_degraded(self) -> list[RefinementResult]:
        """Refine every degraded skill. Returns a list of RefinementResults."""
        results = []
        for name in self.degraded_skills():
            logger.info("Refining degraded skill '%s'", name)
            results.append(self.refine(name))
        return results

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    def _refine_loop(self, skill_name: str, work_dir: Path) -> RefinementResult:
        last_eval: Optional[EvaluationResult] = None

        for attempt in range(1, MAX_REFINE_RETRIES + 1):
            logger.info("Refinement attempt %d/%d for '%s'", attempt, MAX_REFINE_RETRIES, skill_name)

            # Evaluate current state of work_dir
            last_eval = self.evaluator.evaluate(work_dir, register_on_pass=False)

            if last_eval.passed:
                # Copy the refined files back into the live skill directory
                pkg = self.skill_bank.get(skill_name)
                if pkg is not None:
                    self._sync_back(work_dir, pkg.path)
                    self.skill_bank.reset_failure(skill_name)
                logger.info("Skill '%s' refined successfully after %d attempt(s).", skill_name, attempt)
                return RefinementResult(
                    skill_name=skill_name,
                    refined=True,
                    attempts=attempt,
                    evaluation=last_eval,
                )

            logger.warning(
                "Refinement attempt %d failed for '%s': %s",
                attempt, skill_name, last_eval.error_trace[:300],
            )

            # Generate and apply patch
            try:
                self._apply_patch(work_dir, skill_name, last_eval.error_trace)
            except Exception as exc:
                logger.error("Patch generation failed on attempt %d: %s", attempt, exc)
                # Continue loop — next evaluation will see the unmodified files

        return RefinementResult(
            skill_name=skill_name,
            refined=False,
            attempts=MAX_REFINE_RETRIES,
            evaluation=last_eval,
            error="All refinement retries exhausted.",
        )

    # ------------------------------------------------------------------
    # Patch generation
    # ------------------------------------------------------------------

    def _apply_patch(self, work_dir: Path, skill_name: str, error_trace: str) -> None:
        """Call LLM to generate a patch and write it to work_dir."""
        skill_md = (work_dir / "SKILL.md").read_text(encoding="utf-8") if (work_dir / "SKILL.md").exists() else ""
        script = (work_dir / "scripts" / "main.py").read_text(encoding="utf-8") if (work_dir / "scripts" / "main.py").exists() else ""
        tests = (work_dir / "tests" / "test_skill.py").read_text(encoding="utf-8") if (work_dir / "tests" / "test_skill.py").exists() else ""

        raw = self._llm_generate(
            _REFINE_PATCH_PROMPT.format(
                name=skill_name,
                error_trace=error_trace[:2000],
                skill_md=skill_md[:1000],
                script_content=script[:2000],
                test_content=tests[:2000],
            )
        )

        try:
            patch = json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                patch = json.loads(m.group())
            else:
                raise ValueError(f"LLM returned non-JSON patch: {raw[:200]}")

        if patch.get("skill_md"):
            (work_dir / "SKILL.md").write_text(patch["skill_md"], encoding="utf-8")
        scripts_dir = work_dir / "scripts"
        if patch.get("script") and scripts_dir.exists():
            (scripts_dir / "main.py").write_text(patch["script"], encoding="utf-8")
        tests_dir = work_dir / "tests"
        if patch.get("tests") and tests_dir.exists():
            (tests_dir / "test_skill.py").write_text(patch["tests"], encoding="utf-8")

    # ------------------------------------------------------------------
    # Sync refined files back to the live skill directory
    # ------------------------------------------------------------------

    @staticmethod
    def _sync_back(src: Path, dst: Path) -> None:
        """Overwrite dst with the contents of src (same tree structure).

        Dotfiles (.memory.md, .meta.json) are explicitly skipped: they are
        owned by SkillBank and must not be replaced with stale snapshots from
        the refinement working copy — doing so would lose memory notes appended
        to the live skill during the refinement window.
        """
        for src_file in src.rglob("*"):
            if src_file.is_dir():
                continue
            if src_file.name.startswith("."):
                continue  # bank-managed: .memory.md, .meta.json
            rel = src_file.relative_to(src)
            dst_file = dst / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_file), str(dst_file))

    # ------------------------------------------------------------------
    # LLM
    # ------------------------------------------------------------------

    def _llm_generate(self, prompt: str) -> str:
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
