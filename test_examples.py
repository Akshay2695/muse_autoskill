"""
Smoke-test the MUSE-Autoskill agent against three tasks of increasing complexity.

Usage
-----
  # Azure OpenAI
  AZURE_OPENAI_ENDPOINT=https://MY.openai.azure.com/ \
  AZURE_OPENAI_API_KEY=sk-... \
  AZURE_OPENAI_DEPLOYMENT=gpt-4o \
  python test_examples.py

  # Standard OpenAI
  OPENAI_API_KEY=sk-... \
  python test_examples.py
"""

from __future__ import annotations

import logging
import sys
import textwrap
import time

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)

# ── one-time imports ──────────────────────────────────────────────────────────
from agent.agent import create_agent

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

TASKS = [
    {
        "id": "T1",
        "label": "Pure reasoning — no skill needed",
        "task": (
            "What is the sum of the first 10 prime numbers? "
            "Show each prime and the running total."
        ),
        "expect_skill_creation": False,
    },
    {
        "id": "T2",
        "label": "Generic code execution skill",
        "task": (
            "Run this Python snippet and return its output:\n"
            "  nums = []\n"
            "  a, b = 0, 1\n"
            "  while len(nums) < 15:\n"
            "      nums.append(a)\n"
            "      a, b = b, a + b\n"
            "  print(','.join(map(str, nums)))"
        ),
        "expect_skill_creation": True,
    },
    {
        "id": "T3",
        "label": "CSV data processing skill",
        "task": (
            "Parse this CSV and return the name with the highest score:\n"
            "name,score\nAlice,88\nBob,74\nCarla,95\nDave,91"
        ),
        "expect_skill_creation": True,
    },
    {
        "id": "T4",
        "label": "Skill reuse — second code execution task",
        "task": (
            "Run this Python snippet and return its output:\n"
            "  result = sum(i*i for i in range(1, 11))\n"
            "  print(result)"
        ),
        "expect_skill_creation": False,  # should reuse the skill created in T2
    },
    {
        "id": "T5",
        "label": "Multi-step reasoning with computation",
        "task": (
            "A rectangle has width 13 and height 7. "
            "Compute its perimeter, area, and diagonal (to 2 decimal places). "
            "Return all three values."
        ),
        "expect_skill_creation": False,
    },
    {
        "id": "T6",
        "label": "String transformation skill",
        "task": (
            "Run this Python snippet and return its output:\n"
            "  text = 'the quick brown fox jumps over the lazy dog'\n"
            "  words = text.split()\n"
            "  print(' '.join(w.capitalize() for w in words))"
        ),
        "expect_skill_creation": False,  # should reuse run-python-snippet skill
    },
]

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

PASS  = "\033[92m✓ PASS\033[0m"
FAIL  = "\033[91m✗ FAIL\033[0m"
WARN  = "\033[93m⚠ WARN\033[0m"


def run_task(task_def: dict) -> dict:
    tid   = task_def["id"]
    label = task_def["label"]
    task  = task_def["task"]

    print(f"\n{'─'*70}")
    print(f"  {tid}: {label}")
    print(f"{'─'*70}")
    print(f"  Task : {textwrap.shorten(task, 90)}")

    agent = create_agent()
    t0 = time.perf_counter()
    result = agent.run(task)
    elapsed = time.perf_counter() - t0

    status = PASS if result.success else FAIL
    print(f"  Status       : {status}")
    print(f"  Turns        : {result.turn_count}")
    print(f"  Tokens used  : {result.total_tokens_used}")
    print(f"  Elapsed      : {elapsed:.1f}s")
    print(f"  Termination  : {result.termination_reason}")

    if result.success:
        answer_preview = textwrap.shorten(result.final_answer or "", 200)
        print(f"  Answer       : {answer_preview}")
    else:
        print(f"  Error        : {result.error or '(none)'}")

    # Check skill-creation expectation
    failed_skills = getattr(agent, "_failed_skill_names", set())
    if failed_skills:
        print(f"  {WARN} Failed skills this session: {failed_skills}")

    return {
        "id"     : tid,
        "success": result.success,
        "turns"  : result.turn_count,
        "tokens" : result.total_tokens_used,
        "elapsed": elapsed,
        "error"  : result.error,
    }


def main() -> None:
    print("\n" + "═"*70)
    print("  MUSE-Autoskill — Agent Smoke Tests")
    print("═"*70)

    results = []
    for task_def in TASKS:
        try:
            r = run_task(task_def)
        except Exception as exc:
            logging.exception("Task %s crashed", task_def["id"])
            r = {"id": task_def["id"], "success": False, "error": str(exc),
                 "turns": 0, "tokens": 0, "elapsed": 0.0}
        results.append(r)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'═'*70}")
    print("  SUMMARY")
    print(f"{'─'*70}")
    passed = sum(1 for r in results if r["success"])
    print(f"  Passed : {passed}/{len(results)}")
    for r in results:
        icon = PASS if r["success"] else FAIL
        print(
            f"  {icon}  {r['id']}  turns={r['turns']}  "
            f"tokens={r['tokens']}  time={r['elapsed']:.1f}s"
        )
    print("═"*70 + "\n")

    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
