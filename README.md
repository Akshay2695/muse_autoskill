

# MUSE-Autoskill

**MUSE-Autoskill** is a self-evolving LLM agent framework designed to solve complex tasks by dynamically creating, reusing, and refining modular skills. Built on a ReAct (Reasoning and Acting) loop, the agent maintains a persistent skill bank, multi-layer memory, and session state, allowing it to learn from past interactions and adapt to new challenges autonomously.

## ✨ Features
- 🧠 **Self-Evolving Skills**: Automatically generates, tests, and registers new skills via a secure Docker sandbox.
- 🔄 **ReAct Architecture**: Iterative `Plan → Action → Observe` cycle with native OpenAI function calling.
- 💾 **Multi-Layer Memory**: Short-term observation buffer, file-backed long-term memory, and per-skill memory notes.
- 📦 **Dynamic Skill Bank**: Centralized registry with usage tracking, automatic pruning of degraded skills, and semantic merging.
- ⏱️ **Session Persistence**: Save and resume agent sessions to continue long-running tasks across runs.
- 🐳 **Sandboxed Execution**: Skills are evaluated and refined in isolated Docker containers to ensure safety and reproducibility.

## 📦 Prerequisites
- **Python** 3.10+
- **Docker** (required for skill creation & evaluation)
- **OpenAI API Key** (or compatible endpoint)
- Dependencies: `openai`, `docker`, `pyyaml`, `duckduckgo-search`, `pytest`

## 🛠 Installation

```bash
# Clone the repository
git clone https://github.com/Akshay2695/muse_autoskill.git
cd muse_autoskill

# Install in editable mode (or use pip install .)
pip install -e .
```

## 🚀 Usage

### Command Line Interface
Run tasks directly from the terminal. The agent will plan, execute tools, and return a final answer.

```bash
# Basic task execution
python -m muse_autoskill "What is the capital of France?"

# Save the session to disk after completion
python -m muse_autoskill "Analyze market trends" --save

# Resume a previous session by ID
python -m muse_autoskill "Continue the analysis" --resume abc123

# Override default storage paths
python -m muse_autoskill "task" --bank-dir ./custom_skills --sessions-dir ./custom_sessions

# Enable debug logging
python -m muse_autoskill "task" -v
```

### Python API
Integrate the agent into your own scripts or applications.

```python
from agent.agent import create_agent, save_session, resume_agent

# 1. Create an agent and run a task
agent = create_agent()
result = agent.run("Write a Python script to scrape weather data.")
print(result.final_answer)

# 2. Persist the session
session_path = save_session(agent)
print(f"Session saved to: {session_path}")

# 3. Resume later and continue
agent = resume_agent(session_id="abc123")
result = agent.run("Now visualize the scraped data.")
```

## ⚙️ Configuration

The agent is configured via environment variables. All defaults match the experimental setup described in the associated research paper.

| Variable | Description | Default |
|---|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key | *(required)* |
| `OPENAI_MODEL` | Model name for reasoning & compression | `gpt-4o` |
| `AUTOSKILL_HOME` | Base directory for skills, memory, and sessions | `~/.autoskill` |
| `COMPRESS_TOKEN_THRESHOLD` | Active-chain tokens triggering L2 compression | `180000` |
| `NODE_COMPRESS_TOKEN_THRESHOLD` | Single-node tokens triggering L1 compression | `15000` |
| `MAX_AGENT_TURNS` | Hard cap on ReAct loop iterations | `100` |
| `SANDBOX_IMAGE` | Docker image used for skill evaluation | `python:3.11-slim` |

## 🏗 Architecture

MUSE-Autoskill is built on a modular, data-flow-driven architecture:

- **`MUSEAgent`**: The central orchestrator driving the ReAct loop. Manages context, memory, and tool dispatching.
- **`AgentContext`**: A DAG-based conversation history. Supports **L1** (per-node summarization) and **L2** (window collapse) compression to stay within model context limits.
- **`SkillBank`**: In-memory registry backed by `~/.autoskill/skills/`. Tracks usage/failure counts and auto-prunes stale skills.
- **`MemoryManager`**: Façade over three memory layers: short-term ring buffer, long-term file-backed notes, and skill-specific `.memory.md` files.
- **`ToolDispatcher`**: Routes model `tool_calls` to Python handlers (`read_skill`, `skill_create`, `web_search`, `append_memory`, `final_answer`).
- **`Sandbox`**: Thin Docker wrapper that securely executes `pytest` suites for newly created or patched skills.

## 🐳 Docker Deployment

A `docker-compose.yml` is provided for reproducible local development and integration testing.

```bash
# Build the agent and sandbox images
docker compose build

# Run a one-shot task
docker compose run --rm agent "Summarize the latest AI trends"

# Resume a session inside the container
docker compose run --rm agent "Continue analysis" --resume <SESSION_ID>
```

Volumes are mounted to persist `~/.autoskill` across container runs, and the Docker socket is exposed so the agent can spawn sandbox containers for skill evaluation.

## 📖 Documentation
- [API Reference](docs/api-reference.md)
- [System Architecture](docs/architecture.md)

## 📄 License
This project is provided as-is for research and educational purposes. Check the repository root for specific licensing terms.
