# Integration Guide

How to embed MUSE-Autoskill into your own agentic application, pipeline, or service.

---

## 1. Minimal integration (5 lines)

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."

from agent.agent import create_agent

agent = create_agent()
result = agent.run("Summarise the top 10 rows of sales_data.csv by revenue")

if result.success:
    print(result.final_answer)
else:
    print(f"Failed after {result.turn_count} turns: {result.termination_reason}")
```

`create_agent()` automatically:
- Loads (or creates) the skill bank at `~/.autoskill/skills/`
- Registers built-in skills (`skill-create`, `web-search`)
- Loads persistent long-term memory from `~/.autoskill/memory/long_term_memory/memory.md`
- Bootstraps `SkillCreator`, `SkillEvaluator`, and `MemoryManager`

---

## 2. Custom skill bank directory

Useful for multi-tenant setups or project-scoped skill banks:

```python
from pathlib import Path
from agent.agent import create_agent

agent = create_agent(bank_dir=Path("/var/myapp/skill_bank"))
result = agent.run(task)
```

---

## 3. Cross-session resume

Save sessions after each run and resume them on reconnect:

```python
from agent.agent import create_agent, save_session, resume_agent

# First run
agent = create_agent()
result = agent.run("Analyse our Q1 sales data")
session_id = result.session_id
save_session(agent, sessions_dir="/var/myapp/sessions")

# Later — continue in the same context
agent = resume_agent(session_id, sessions_dir="/var/myapp/sessions")
result = agent.run("Now do the same for Q2")
save_session(agent, sessions_dir="/var/myapp/sessions")
```

---

## 4. Pre-seeding long-term memory

If your application has domain knowledge you always want the agent to have:

```python
from memory.memory_manager import MemoryManager
from agent.agent import MUSEAgent
from skills.skill_bank import SkillBank
from skills.bootstrap import bootstrap_builtin_skills

bank = SkillBank()
bootstrap_builtin_skills(bank)

mm = MemoryManager()
mm.append_long_term("Our database is PostgreSQL 15 on port 5433")
mm.append_long_term("All monetary values are in USD cents (integer)")
mm.append_long_term("The team uses pandas 2.x — avoid deprecated .append()")

from skills.skill_evaluator import SkillEvaluator
from skills.skill_creator import SkillCreator

agent = MUSEAgent(skill_bank=bank, memory_manager=mm)
agent._skill_creator = SkillCreator(bank, SkillEvaluator(bank))
```

---

## 5. Pre-registering domain skills

Ship your own skills with your application so the agent has them from the start:

```python
from pathlib import Path
from skills.skill_bank import SkillBank

bank = SkillBank()

# Register a hand-written skill from a directory
bank.register_from_dir(Path("my_skills/db-query-skill"))
bank.register_from_dir(Path("my_skills/pdf-parser-skill"))
```

Your skill directory must contain a valid `SKILL.md`. See [writing-skills.md](writing-skills.md) for the format.

---

## 6. Injecting a custom tool

Add your own tool alongside the built-ins:

```python
from tools.builtin_tools import build_default_dispatcher, ALL_TOOLS

dispatcher = build_default_dispatcher()

def my_db_query(sql: str) -> str:
    import psycopg2
    conn = psycopg2.connect("dbname=mydb user=app")
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    return str(rows[:50])

dispatcher.register("db_query", my_db_query)

# Also add the schema so the model knows the tool exists
MY_DB_TOOL = {
    "type": "function",
    "function": {
        "name": "db_query",
        "description": "Execute a read-only SQL query against the production database.",
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "The SQL SELECT statement."}
            },
            "required": ["sql"],
        },
    },
}

tools = ALL_TOOLS + [MY_DB_TOOL]

from agent.agent import MUSEAgent
from skills.skill_bank import SkillBank
from memory.memory_manager import MemoryManager

bank = SkillBank()
agent = MUSEAgent(
    skill_bank=bank,
    dispatcher=dispatcher,
    memory_manager=MemoryManager(),
)
# Patch the tools list the agent sends to the model
agent._tools = tools
```

---

## 7. Using a different OpenAI-compatible model

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4-turbo"
# Or point to a local LLM via LiteLLM proxy:
export OPENAI_BASE_URL="http://localhost:4000"
export OPENAI_MODEL="ollama/llama3"
```

Or programmatically:

```python
agent = create_agent()
agent.model = "gpt-4-turbo"
```

---

## 8. Disabling Docker (inference-only mode)

If you only need the agent to use **existing** skills and never create new ones, Docker is not required. Simply don't call `skill_create` or don't wire a `SkillCreator`:

```python
from agent.agent import MUSEAgent
from skills.skill_bank import SkillBank
from memory.memory_manager import MemoryManager
from tools.builtin_tools import ToolDispatcher

bank = SkillBank()
agent = MUSEAgent(
    skill_bank=bank,
    dispatcher=ToolDispatcher(),   # no skill_create registered
    memory_manager=MemoryManager(),
)
# agent._skill_creator is None — skill_create calls will return a stub message
```

---

## 9. Running as a FastAPI service

```python
from fastapi import FastAPI
from pydantic import BaseModel
from agent.agent import create_agent, save_session, resume_agent

app = FastAPI()

class TaskRequest(BaseModel):
    task: str
    session_id: str | None = None

class TaskResponse(BaseModel):
    answer: str | None
    session_id: str
    success: bool
    turns: int

@app.post("/run", response_model=TaskResponse)
def run_task(req: TaskRequest):
    if req.session_id:
        agent = resume_agent(req.session_id)
    else:
        agent = create_agent()

    result = agent.run(req.task)
    save_session(agent)

    return TaskResponse(
        answer=result.final_answer,
        session_id=result.session_id,
        success=result.success,
        turns=result.turn_count,
    )
```

---

## 10. Periodic maintenance (refinement + management)

Run this as a cron job or background task to keep the skill bank healthy:

```python
from skills.skill_bank import SkillBank
from skills.skill_evaluator import SkillEvaluator
from skills.skill_refiner import SkillRefiner
from skills.skill_manager import SkillManager

bank = SkillBank()
evaluator = SkillEvaluator(bank)

# Fix degraded skills
refiner = SkillRefiner(bank, evaluator)
results = refiner.refine_all_degraded()
for r in results:
    print(r)

# Merge near-duplicates and prune dead skills
manager = SkillManager(bank)
pruned = manager.prune()
merged = manager.merge_all_candidates()

print(f"Pruned: {pruned}")
print(f"Merged: {[str(m) for m in merged]}")
```

---

## Environment variables quick reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | (required) | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | Model name |
| `AUTOSKILL_HOME` | `~/.autoskill` | Root for all persisted data |
| `MAX_AGENT_TURNS` | `100` | Hard turn limit per `run()` |
| `COMPRESS_TOKEN_THRESHOLD` | `180000` | Triggers L2 compression |
| `NODE_COMPRESS_TOKEN_THRESHOLD` | `15000` | Triggers L1 per-node compression |
| `SANDBOX_IMAGE` | `python:3.11-slim` | Docker image for skill evaluation |

See [configuration.md](configuration.md) for the full reference.
