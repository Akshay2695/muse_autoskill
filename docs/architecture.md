# Architecture

## System overview

```
┌──────────────────────────────────────────────────────────────────┐
│                        CLI / Your App                            │
│            python -m muse_autoskill  /  create_agent()           │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                         MUSEAgent                                │
│                                                                  │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │                   ReAct Loop                            │    │
│   │  ┌──────────┐   ┌──────────┐   ┌───────────────────┐   │    │
│   │  │  PLAN    │──▶│  ACTION  │──▶│    OBSERVE        │   │    │
│   │  │ (LLM)   │   │(tool_call)│   │ (append to ctx)   │   │    │
│   │  └──────────┘   └──────────┘   └───────────────────┘   │    │
│   │       ▲                │                │               │    │
│   │       └────────────────┴────────────────┘               │    │
│   └─────────────────────────────────────────────────────────┘    │
│         │              │               │                         │
│         ▼              ▼               ▼                         │
│   AgentContext    ToolDispatcher   ContextCompressor             │
│   (DAG of nodes)  (route calls)   (L1 node / L2 window)         │
└───────┬───────────────┬─────────────────────────────────────────┘
        │               │
        │    ┌──────────┴─────────────────────┐
        │    │         Tool Handlers           │
        │    │  read_skill   ──▶  SkillBank    │
        │    │  skill_create ──▶  SkillCreator │
        │    │  web_search   ──▶  DuckDuckGo   │
        │    │  append_memory──▶  MemoryManager│
        │    │  final_answer ──▶  (terminate)  │
        │    └─────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                    Persistence layer                       │
│                                                            │
│  ~/.autoskill/                                             │
│  ├── skills/          ← SkillBank (one dir per skill)      │
│  │   └── my-skill/                                        │
│  │       ├── SKILL.md                                     │
│  │       ├── scripts/main.py                              │
│  │       ├── tests/test_skill.py                          │
│  │       ├── .meta.json   (usage/failure counts)          │
│  │       └── .memory.md   (skill-level notes)             │
│  ├── memory/                                              │
│  │   └── long_term_memory/memory.md  ← LongTermMemory     │
│  └── sessions/                                            │
│      └── <session_id>.json  ← AgentContext serialised     │
└───────────────────────────────────────────────────────────┘
```

---

## Component descriptions

### MUSEAgent (`agent/agent.py`)

The central orchestrator. It owns:
- The `AgentContext` (DAG of conversation turns)
- The `MemoryManager` (all three memory layers)
- The `ToolDispatcher` (routes model tool calls to Python handlers)
- A lazy `ContextCompressor` (runs before each model call)
- A lazy `openai.OpenAI` client

**Key methods:**
- `run(task: str) → AgentResult` — execute the full ReAct loop
- `_step()` — single Plan→Action→Observe iteration
- `_get_compressor()` — lazy init of the compressor
- `_llm_summarise(prompt)` — thin LLM wrapper used by the compressor

**Factory functions:**
- `create_agent()` — bootstrap everything with default paths
- `save_session(agent)` — persist context to disk
- `resume_agent(session_id)` — load context and return a ready agent

---

### AgentContext (`agent/context.py`)

A DAG (directed acyclic graph) of `ConversationNode` objects. The "active chain" is the path from root to tip — this is what gets serialised into OpenAI messages. Other branches represent compressed-away history.

```
root (system)
  └── user: "parse the file"
        └── assistant: (plan)
              └── tool_call: read_skill("csv-parser")
                    └── tool_result: "..."
                          └── [SUMMARY NODE]   ← L2 compression inserted here
                                └── assistant: final_answer
```

**Key fields on `ConversationNode`:**
- `content` — original text
- `compressed_input` — L1-summarised text (if compressed)
- `is_summary` — True for L2 summary nodes
- `parent_id` — pointer to parent in DAG
- `tool_calls` — list of `ToolCall` objects with name, args, result
- `token_estimate` — rough token count used for compression decisions

---

### ContextCompressor (`agent/compressor.py`)

Runs before every model call. Two levels:

**Level-1 (per-node):** When `node.token_estimate >= NODE_COMPRESS_TOKEN_THRESHOLD` (15k tokens), the LLM summarises the node in place. Original content preserved; `compressed_input` set; `is_node_compressed = True`.

**Level-2 (window collapse):** When `ctx.active_chain_tokens() > COMPRESS_TOKEN_THRESHOLD` (180k tokens):
- Keeps first `COMPRESS_KEEP_FIRST_TURNS` (5) nodes verbatim
- Keeps last `COMPRESS_KEEP_LAST_TURNS` (5) nodes verbatim
- Collapses the middle window into a single `ConversationNode(is_summary=True)`
- Re-wires parent pointers so the active chain is consistent

---

### MemoryManager (`memory/memory_manager.py`)

Façade over three memory layers:

```
MemoryManager
  ├── ShortTermMemory   — deque(maxlen=50), in-process only
  ├── LongTermMemory    — file-backed ~/.autoskill/memory/.../memory.md
  └── SkillBank (ref)   — delegates read/write of .memory.md per skill
```

The agent calls `memory.append_long_term(note)` when it uses the `append_memory` tool. `memory.read_long_term()` is injected into the system prompt on every `run()` call.

---

### SkillBank (`skills/skill_bank.py`)

In-memory registry of all `SkillPackage` objects, backed by `~/.autoskill/skills/`. Every write is immediately flushed to disk.

**Key operations:**
- `register(pkg)` — copy skill dir into bank, create `.meta.json`
- `get(name)` — retrieve `SkillPackage`
- `catalog_markdown()` — render `| name | description |` table for prompt
- `record_use(name)` / `record_failure(name)` / `reset_failure(name)` — usage tracking
- `prune_stale()` — remove skills with failures ≥ threshold and zero uses

---

### SkillCreator (`skills/skill_creator.py`)

LLM-driven pipeline that generates a new skill from a specification:

```
spec (name, description, purpose, inputs, outputs, workflow)
  │
  ▼ _scaffold()
  SKILL.md + scripts/main.py + tests/test_skill.py  written to temp dir
  │
  ▼ SkillEvaluator.evaluate()
  ┌─ PASS → register → done
  └─ FAIL → _patch() using LLM + error trace
              └─ re-evaluate (up to 3 attempts)
                  ├─ PASS → register → done
                  └─ FAIL → return SkillCreationResult(success=False)
```

---

### SkillEvaluator (`skills/skill_evaluator.py`)

Runs a skill's tests inside a Docker container:

```
create_sandbox(image="python:3.11-slim")
  upload skill dir
  pip install requirements
  run: pytest tests/ -v --tb=short --timeout=30
  ── exit 0 → passed=True
  └─ exit != 0 → passed=False, error_trace = stdout/stderr
```

If `register_on_pass=True` (default), the skill is registered into the bank on success.

---

### SkillRefiner (`skills/skill_refiner.py`)

Monitors for degraded skills and patches them:

```
for skill in bank.names():
  if meta.failure_count >= PRUNE_FAILURE_THRESHOLD:
    copy skill to temp dir
    evaluate in sandbox
    if fail: LLM patch → re-evaluate (up to 3 times)
    if pass: sync back → reset_failure()
```

---

### SkillManager (`skills/skill_manager.py`)

Two hygiene operations:

**Prune** — delegates to `SkillBank.prune_stale()`.

**Merge** — pairwise cosine similarity check on skill descriptions:
```
for each pair (a, b) where similarity >= 0.85:
  LLM: "merge these two skills into one unified SKILL.md"
  register merged skill
  remove originals
```

Uses TF-IDF bag-of-words similarity by default; accepts a custom `embed_fn` (e.g. OpenAI embeddings) for higher accuracy.

---

### ToolDispatcher (`tools/builtin_tools.py`)

Routes tool names to Python callables:

| Tool | Handler | Source |
|---|---|---|
| `read_skill` | `MUSEAgent._handle_read_skill` | Wired in agent `__init__` |
| `skill_create` | `MUSEAgent._handle_skill_create` | Wired in agent `__init__` |
| `web_search` | `_real_web_search` | DuckDuckGo HTML, no API key |
| `append_memory` | `MUSEAgent._handle_append_memory` | Wired in agent `__init__` |
| `final_answer` | `MUSEAgent._handle_final_answer` | Wired in agent `__init__` |

---

### Sandbox (`sandbox/sandbox.py`)

Thin wrapper around the Docker Python SDK:

```python
with create_sandbox(image="python:3.11-slim") as sb:
    sb.upload(local_path, "/sandbox/inputs/skill")
    sb.pip_install(["-r", "requirements.txt"])
    result = sb.run_with_timeout(["pytest", "tests/", "-v"], timeout=30)
```

Containers are always cleaned up on context manager exit.

---

## Data flow: a typical task

```
1. create_agent()
   └── SkillBank.load_from_disk()
   └── bootstrap_builtin_skills()
   └── MemoryManager(ltm_path=~/.autoskill/memory/.../memory.md)

2. agent.run("task description")
   └── build_system_prompt() → inject skill catalog + long-term memory
   └── ctx.append("user", task)

3. for each turn:
   a. compressor.maybe_compress()   ← L1/L2 if needed
   b. ctx.to_openai_messages()      ← flatten active chain
   c. openai.chat.completions()     ← call GPT-4o
   d. parse response
      ├── tool_calls → dispatch each → observe result
      └── final_answer → set _final_answer, stop

4. return AgentResult(final_answer, turn_count, session_id, ...)
```

---

## Deployment topology

```
Your application
      │
      │  from agent.agent import create_agent
      │
      ▼
  MUSEAgent  ──HTTP──▶  OpenAI API (GPT-4o)
      │
      │  DockerSDK
      ▼
  Docker daemon  (local or remote)
      │
      ▼
  python:3.11-slim container (ephemeral, per evaluation)
```

The only external services required are:
- **OpenAI API** (or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`)
- **Docker** (only for skill creation; not needed for pure inference with an existing skill bank)
