"""
MUSE-Autoskill configuration.

All runtime constants are defined here and sourced from environment variables
where override is appropriate. Values match the SkillsBench experiments in the
paper (Appendix D) unless otherwise noted.
"""

from __future__ import annotations

import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

AUTOSKILL_HOME: Path = Path(
    os.environ.get("AUTOSKILL_HOME", Path.home() / ".autoskill")
)

SKILL_BANK_DIR: Path = AUTOSKILL_HOME / "skills"
LONG_TERM_MEMORY_DIR: Path = AUTOSKILL_HOME / "memory" / "long_term_memory"
SESSIONS_DIR: Path = AUTOSKILL_HOME / "sessions"

LONG_TERM_MEMORY_FILE: Path = LONG_TERM_MEMORY_DIR / "memory.md"

# ---------------------------------------------------------------------------
# LLM / API
# ---------------------------------------------------------------------------

OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.environ.get("OPENAI_MODEL", "gpt-4o")

# Max tokens to generate in a single LLM response
MAX_TOKENS: int = 4096

# ---------------------------------------------------------------------------
# Context compression thresholds (token counts)
# ---------------------------------------------------------------------------

# Total active-chain token count that triggers compression
COMPRESS_TOKEN_THRESHOLD: int = int(
    os.environ.get("COMPRESS_TOKEN_THRESHOLD", 180_000)
)

# Single-node token count that triggers Level-1 (per-node) summarisation
NODE_COMPRESS_TOKEN_THRESHOLD: int = int(
    os.environ.get("NODE_COMPRESS_TOKEN_THRESHOLD", 15_000)
)

# Number of first/last turns always kept verbatim (never eligible for compression)
COMPRESS_KEEP_FIRST_TURNS: int = 5
COMPRESS_KEEP_LAST_TURNS: int = 5

# ---------------------------------------------------------------------------
# Timeouts (seconds)
# ---------------------------------------------------------------------------

MODEL_TIMEOUT_SECONDS: int = 300
TOOL_TIMEOUT_SECONDS: int = 300
VERIFY_COMPLETION_TIMEOUT_SECONDS: int = 120
TERMINAL_TIMEOUT_SECONDS: int = 60
EXEC_CODE_TIMEOUT_SECONDS: int = 60

# Hard cap on characters in a single tool output before truncation
TOOL_TEXT_LIMIT: int = 8_192

# ---------------------------------------------------------------------------
# Retry / verification
# ---------------------------------------------------------------------------

MAX_RETRY: int = 5

# Agent may not call final_answer before this many turns without a pre-check
VERIFY_COMPLETION_TURN_THRESHOLD: int = 4

# ---------------------------------------------------------------------------
# Skill bank
# ---------------------------------------------------------------------------

# Maximum number of skills whose full body is loaded into a single context.
# The catalog (name + description only) is always injected in full.
SKILL_BODY_LOAD_LIMIT: int = 10

# Minimum number of consecutive test failures before a skill is pruned
PRUNE_FAILURE_THRESHOLD: int = 3

# Minimum cosine similarity to consider two skills for merging (0–1)
MERGE_SIMILARITY_THRESHOLD: float = 0.85

# ---------------------------------------------------------------------------
# Sandbox (Docker)
# ---------------------------------------------------------------------------

SANDBOX_IMAGE: str = os.environ.get("SANDBOX_IMAGE", "python:3.11-slim")
SANDBOX_WORK_DIR: str = "/sandbox"
SANDBOX_INPUT_DIR: str = "/sandbox/inputs"
SANDBOX_OUTPUT_DIR: str = "/sandbox/outputs"

# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

MAX_AGENT_TURNS: int = int(os.environ.get("MAX_AGENT_TURNS", 100))
