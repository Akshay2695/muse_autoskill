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

TAVILY_API_KEY: str = os.environ.get("TAVILY_API_KEY", "")

# ---------------------------------------------------------------------------
# Azure OpenAI (optional — only used when AZURE_OPENAI_ENDPOINT is set)
#
# Required env vars for Azure mode:
#   AZURE_OPENAI_ENDPOINT    e.g. https://my-resource.openai.azure.com/
#   AZURE_OPENAI_API_KEY     your Azure OpenAI key
#   AZURE_OPENAI_DEPLOYMENT  your deployment name (e.g. gpt-4o)
#   AZURE_OPENAI_API_VERSION optional, defaults to 2024-08-01-preview
# ---------------------------------------------------------------------------

AZURE_OPENAI_ENDPOINT: str = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY: str = os.environ.get("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_DEPLOYMENT: str = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_OPENAI_API_VERSION: str = os.environ.get(
    "AZURE_OPENAI_API_VERSION", "2024-08-01-preview"
)
# Embedding deployment name (Azure only).  Must be set explicitly because
# Azure requires a deployment name, not the base model name.
# Example: if you deployed text-embedding-3-small as "my-embedding-deploy",
# set AZURE_OPENAI_EMBEDDING_DEPLOYMENT=my-embedding-deploy
AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = os.environ.get(
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""
)

# True when Azure OpenAI is configured
USE_AZURE: bool = bool(AZURE_OPENAI_ENDPOINT)


def build_openai_client(timeout: int = 300):
    """
    Return either an AzureOpenAI or standard OpenAI client depending on
    whether AZURE_OPENAI_ENDPOINT is set.

    Call this once per component (the result is cached by each caller's
    lazy _client pattern).
    """
    import openai as _openai

    if USE_AZURE:
        return _openai.AzureOpenAI(
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_API_KEY or None,
            api_version=AZURE_OPENAI_API_VERSION,
            timeout=timeout,
        )
    return _openai.OpenAI(
        api_key=OPENAI_API_KEY or None,
        timeout=timeout,
    )


def resolve_model(model: str) -> str:
    """
    Return the model/deployment name to pass to chat.completions.create().

    In Azure mode the model parameter must be the *deployment name*, not
    the base model name.  If AZURE_OPENAI_DEPLOYMENT is set it takes
    priority over whatever model string was configured elsewhere.
    """
    if USE_AZURE and AZURE_OPENAI_DEPLOYMENT:
        return AZURE_OPENAI_DEPLOYMENT
    return model


def resolve_embedding_model(base_model: str = "text-embedding-3-small") -> str:
    """Return the embedding model/deployment name.

    On Azure, ``AZURE_OPENAI_EMBEDDING_DEPLOYMENT`` must be set to the
    deployment name (e.g. ``my-embed-deploy``); the base model name alone
    will result in a 404.  Returns an empty string when Azure is in use but
    the variable is not set — callers should treat that as "embeddings
    unavailable" and fall back to bag-of-words similarity.
    """
    if USE_AZURE:
        return AZURE_OPENAI_EMBEDDING_DEPLOYMENT  # "" means not configured
    return base_model


# Max tokens to generate in a single LLM response
MAX_TOKENS: int = 4096

# ---------------------------------------------------------------------------
# Context compression thresholds (token counts)
# ---------------------------------------------------------------------------

# Total active-chain token count that triggers compression
COMPRESS_TOKEN_THRESHOLD: int = int(
    os.environ.get("COMPRESS_TOKEN_THRESHOLD", 30_000)
)

# Single-node token count that triggers Level-1 (per-node) summarisation
NODE_COMPRESS_TOKEN_THRESHOLD: int = int(
    os.environ.get("NODE_COMPRESS_TOKEN_THRESHOLD", 3_000)
)

# Number of first/last turns always kept verbatim (never eligible for compression)
COMPRESS_KEEP_FIRST_TURNS: int = 3
COMPRESS_KEEP_LAST_TURNS: int = 6

# ---------------------------------------------------------------------------
# Timeouts (seconds)
# ---------------------------------------------------------------------------

MODEL_TIMEOUT_SECONDS: int = 300
TOOL_TIMEOUT_SECONDS: int = 300
VERIFY_COMPLETION_TIMEOUT_SECONDS: int = 120
TERMINAL_TIMEOUT_SECONDS: int = 60
EXEC_CODE_TIMEOUT_SECONDS: int = 60

# Hard cap on characters in a single tool output before truncation
TOOL_TEXT_LIMIT: int = 2_000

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

# Maximum number of Docker sandbox containers that may run concurrently.
# Prevents runaway skill_create calls from exhausting Docker resources.
MAX_CONCURRENT_SANDBOXES: int = int(os.environ.get("MAX_CONCURRENT_SANDBOXES", 4))

# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

MAX_AGENT_TURNS: int = int(os.environ.get("MAX_AGENT_TURNS", 100))
