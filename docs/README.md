# MUSE-Autoskill

**A self-evolving LLM agent that builds, tests, and reuses reusable skills — getting smarter with every task.**

---

## What is MUSE-Autoskill?

MUSE-Autoskill is a Python framework that wraps a GPT-4o agent in a continuous learning loop. Instead of solving every task from scratch, the agent:

1. **Checks** its skill bank — a growing library of reusable, tested Python skill packages
2. **Executes** an existing skill when one matches the task
3. **Creates** a new skill via LLM-driven code generation when no match is found — then *tests it in an isolated Docker sandbox before registering it*
4. **Remembers** lessons learned across sessions via a persistent long-term memory file
5. **Improves** degraded skills automatically via the refinement loop
6. **Manages** the skill bank by merging near-duplicates and pruning dead skills

Over time the agent accumulates a library of battle-tested skills and persistent memories — it genuinely gets faster and more capable the more you use it.

---

## Why this matters

| Traditional agent | MUSE-Autoskill |
|---|---|
| Re-reasons from scratch every time | Reuses validated, tested skills |
| Forgets everything between sessions | Persistent long-term memory across runs |
| Context window fills up and degrades | Automatic context compression (two levels) |
| Skills never improve after creation | Automatic refinement loop for failing skills |
| No duplicate detection | Skill manager merges near-duplicates |

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# Docker must be running for skill creation/evaluation
```

### 2. Set your API key

```bash
export OPENAI_API_KEY="sk-..."
```

### 3. Run a task

```bash
python -m muse_autoskill "Parse the JSON file at /tmp/data.json and return the top 5 items by price"
```

### 4. Resume a saved session

```bash
python -m muse_autoskill "Continue the analysis" --resume <session-id> --save
```

---

## Python API

```python
from agent.agent import create_agent

agent = create_agent()
result = agent.run("What are the most common words in README.md?")

print(result.final_answer)     # the agent's answer
print(result.turn_count)       # how many ReAct turns it took
print(result.session_id)       # save this for --resume
```

---

## Docker quick start

```bash
# 1. Build both images (agent + sandbox evaluator)
docker compose build

# 2. Run a task
OPENAI_API_KEY=sk-... docker compose run --rm agent \
  "Parse /data/sales.csv and return the top 5 rows by Revenue"

# 3. Run with a saved session
OPENAI_API_KEY=sk-... docker compose run --rm agent \
  "Continue the analysis" --resume <session-id>
```

The skill bank, long-term memory, and sessions are persisted in a named Docker volume (`autoskill-data`) across runs.

### Docker images

| Image | Dockerfile | Purpose |
|---|---|---|
| `muse-autoskill:latest` | `Dockerfile` | Agent service — the full framework |
| `muse-autoskill-sandbox:latest` | `docker/sandbox.Dockerfile` | Isolated skill evaluation environment |

---

## Documentation

| Document | Description |
|---|---|
| [paper-summary.md](paper-summary.md) | Plain-English summary of the MUSE-Autoskill paper |
| [architecture.md](architecture.md) | System design, component map, data flow diagrams |
| [integration-guide.md](integration-guide.md) | Wiring MUSE-Autoskill into your own agentic app |
| [testing-guide.md](testing-guide.md) | Running tests, integration walkthroughs, real use cases |
| [configuration.md](configuration.md) | All environment variables and thresholds |
| [writing-skills.md](writing-skills.md) | How to write and publish custom skills |
| [api-reference.md](api-reference.md) | Public Python API reference |

---

## Project layout

```
muse_autoskill/
├── __main__.py              # CLI entry point
├── config.py                # All constants and env-var overrides
├── agent/
│   ├── agent.py             # MUSEAgent, ReAct loop, factory functions
│   ├── context.py           # ConversationNode DAG, AgentContext
│   └── compressor.py        # Level-1 and Level-2 context compression
├── memory/
│   └── memory_manager.py    # ShortTermMemory, LongTermMemory, MemoryManager
├── skills/
│   ├── skill_schema.py      # SkillFrontmatter, SkillPackage, SKILL.md parser
│   ├── skill_bank.py        # Skill registry, catalog, usage tracking
│   ├── skill_creator.py     # LLM-driven generation + patch retry loop
│   ├── skill_evaluator.py   # Docker sandbox test runner
│   ├── skill_refiner.py     # Detect and repair degraded skills
│   ├── skill_manager.py     # Merge near-duplicates, prune dead skills
│   └── bootstrap.py         # Register built-in skills on startup
├── sandbox/
│   └── sandbox.py           # Docker container lifecycle
├── tools/
│   └── builtin_tools.py     # OpenAI tool schemas + ToolDispatcher
├── builtin_skills/          # Skills shipped with the framework
└── tests/                   # 170 unit tests, 2 Docker integration tests
```

---

## Requirements

- Python 3.9+
- `openai >= 1.0`
- `pyyaml`
- `docker` (for skill creation and evaluation; not needed for pure inference)
- Docker daemon running locally
