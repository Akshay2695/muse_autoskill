# Configuration Reference

All constants live in `config.py`. Every value that makes sense to override can be set via an environment variable. The table below shows the variable name, default, and what it controls.

---

## Paths

| Constant | Env var | Default | Description |
|---|---|---|---|
| `AUTOSKILL_HOME` | `AUTOSKILL_HOME` | `~/.autoskill` | Root directory for all persisted data |
| `SKILL_BANK_DIR` | — | `$AUTOSKILL_HOME/skills` | Skill package registry on disk |
| `LONG_TERM_MEMORY_FILE` | — | `$AUTOSKILL_HOME/memory/long_term_memory/memory.md` | Long-term memory Markdown file |
| `SESSIONS_DIR` | — | `$AUTOSKILL_HOME/sessions` | Saved `AgentContext` JSON files |

To change the root, set `AUTOSKILL_HOME`:

```bash
export AUTOSKILL_HOME=/var/myapp/autoskill
```

---

## LLM / API

| Constant | Env var | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | `OPENAI_API_KEY` | `""` | Required. OpenAI (or compatible) API key |
| `OPENAI_MODEL` | `OPENAI_MODEL` | `gpt-4o` | Model used for agent reasoning and summarisation |
| `MAX_TOKENS` | — | `4096` | Max tokens generated in a single LLM response |
| `MODEL_TIMEOUT_SECONDS` | — | `300` | HTTP timeout for OpenAI API calls |

To use a local model via LiteLLM or vLLM:

```bash
export OPENAI_BASE_URL="http://localhost:4000"
export OPENAI_MODEL="ollama/llama3.1"
export OPENAI_API_KEY="fake"   # required by SDK but ignored by local server
```

---

## Agent loop

| Constant | Env var | Default | Description |
|---|---|---|---|
| `MAX_AGENT_TURNS` | `MAX_AGENT_TURNS` | `100` | Maximum Plan→Action→Observe iterations per `run()` |
| `VERIFY_COMPLETION_TURN_THRESHOLD` | — | `4` | Turns before a plain-text response is accepted as an implicit `final_answer` |
| `TOOL_TEXT_LIMIT` | — | `8192` | Hard character cap on any single tool output |

Increase `MAX_AGENT_TURNS` for complex, multi-step tasks:

```bash
export MAX_AGENT_TURNS=200
```

---

## Context compression

| Constant | Env var | Default | Description |
|---|---|---|---|
| `COMPRESS_TOKEN_THRESHOLD` | `COMPRESS_TOKEN_THRESHOLD` | `180000` | Total active-chain tokens that trigger Level-2 compression |
| `NODE_COMPRESS_TOKEN_THRESHOLD` | `NODE_COMPRESS_TOKEN_THRESHOLD` | `15000` | Single-node tokens that trigger Level-1 (per-node) compression |
| `COMPRESS_KEEP_FIRST_TURNS` | — | `5` | Number of earliest turns always kept verbatim |
| `COMPRESS_KEEP_LAST_TURNS` | — | `5` | Number of most-recent turns always kept verbatim |

For smaller models with lower context windows, reduce both thresholds:

```bash
export COMPRESS_TOKEN_THRESHOLD=30000
export NODE_COMPRESS_TOKEN_THRESHOLD=5000
```

---

## Timeouts

| Constant | Default | Description |
|---|---|---|
| `MODEL_TIMEOUT_SECONDS` | `300` | OpenAI API call timeout |
| `TOOL_TIMEOUT_SECONDS` | `300` | Per-tool execution timeout |
| `VERIFY_COMPLETION_TIMEOUT_SECONDS` | `120` | Verification sub-call timeout |
| `TERMINAL_TIMEOUT_SECONDS` | `60` | Terminal / subprocess timeout |
| `EXEC_CODE_TIMEOUT_SECONDS` | `60` | Code execution timeout |

---

## Retry

| Constant | Default | Description |
|---|---|---|
| `MAX_RETRY` | `5` | Retries on transient errors (RateLimit, Timeout) in `_call_model` |

---

## Skill bank

| Constant | Default | Description |
|---|---|---|
| `SKILL_BODY_LOAD_LIMIT` | `10` | Max skills whose full body is loaded into a single context window |
| `PRUNE_FAILURE_THRESHOLD` | `3` | Consecutive test failures before a skill is considered degraded (and eligible for refinement/pruning) |
| `MERGE_SIMILARITY_THRESHOLD` | `0.85` | Minimum cosine similarity (0–1) to consider two skills as merge candidates |

Raise `MERGE_SIMILARITY_THRESHOLD` toward 1.0 to only merge near-identical skills; lower it to be more aggressive:

```python
# In config.py or via subclass
MERGE_SIMILARITY_THRESHOLD = 0.92
```

---

## Sandbox (Docker)

| Constant | Env var | Default | Description |
|---|---|---|---|
| `SANDBOX_IMAGE` | `SANDBOX_IMAGE` | `python:3.11-slim` | Docker image used for skill evaluation |
| `SANDBOX_WORK_DIR` | — | `/sandbox` | Working directory inside the container |
| `SANDBOX_INPUT_DIR` | — | `/sandbox/inputs` | Where uploaded skill files land |
| `SANDBOX_OUTPUT_DIR` | — | `/sandbox/outputs` | Where skill outputs are expected |

To use a custom image with pre-installed dependencies:

```bash
export SANDBOX_IMAGE="myregistry.io/myapp-sandbox:latest"
```

Your custom image should be based on a Python image and have any common packages your skills need pre-installed (e.g. `pandas`, `requests`) to avoid `pip install` time on every evaluation.

---

## Example: production `.env` file

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o
AUTOSKILL_HOME=/var/myapp/autoskill
MAX_AGENT_TURNS=150
COMPRESS_TOKEN_THRESHOLD=120000
NODE_COMPRESS_TOKEN_THRESHOLD=10000
SANDBOX_IMAGE=myregistry.io/myapp-sandbox:1.2
```

Load with `python-dotenv`:

```python
from dotenv import load_dotenv
load_dotenv()

from agent.agent import create_agent
agent = create_agent()
```
