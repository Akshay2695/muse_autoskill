# Testing Guide

How to run the test suite, what each test file covers, and step-by-step walkthroughs for real use-case integration tests.

---

## Running the unit tests

```bash
# All 170 unit tests (no Docker, no API key needed)
python -m pytest tests/ -m "not integration" -v

# Single test file
python -m pytest tests/test_agent.py -v

# With coverage
python -m pytest tests/ -m "not integration" --cov=. --cov-report=term-missing
```

Expected output: **170 passed** in ~0.6 s.

---

## Test file map

| File | What it covers |
|---|---|
| `test_skill_schema.py` | SKILL.md parsing, frontmatter validation, scaffold, render |
| `test_skill_bank.py` | Register, retrieve, catalog, usage/failure tracking, prune |
| `test_skill_creator.py` | LLM generation, patch retry loop, doc-only skills, failure handling |
| `test_context.py` | ConversationNode DAG, active chain, full history, serialisation, OpenAI messages |
| `test_agent.py` | ReAct loop, tool dispatch, truncation, rate-limit retry, turn limits |
| `test_memory_manager.py` | Short-term ring buffer, long-term file persistence, MemoryManager façade |
| `test_compressor.py` | L1 per-node summarisation, L2 window collapse, threshold edge cases |
| `test_skill_refiner.py` | Degraded skill detection, patch+re-evaluate loop, doc-only, all retries |
| `test_skill_manager.py` | TF-IDF similarity, prune, merge candidates, merge success/failure |
| `test_resume_and_cli.py` | save/resume session, web_search parsing, CLI flag behaviour |

---

## Running Docker integration tests

These require a running Docker daemon and an `OPENAI_API_KEY`.

```bash
export OPENAI_API_KEY="sk-..."
python -m pytest tests/ -m integration -v -s
```

The two integration tests:
1. **`test_create_real_sandbox`** — spins up a `python:3.11-slim` container, runs `python --version`
2. **`test_evaluator_with_real_sandbox`** — evaluates a trivial skill end-to-end through Docker

---

## Real use-case walkthroughs

The following scenarios walk through exactly how to test common agentic use cases. Each requires `OPENAI_API_KEY` and Docker.

---

### Use case 1: File processing skill

**Goal:** Teach the agent to parse CSV files, have it create a skill, and reuse it.

```bash
# First run: agent will create a csv-parser skill
python -m muse_autoskill \
  "Read /tmp/sales.csv and return the row with the highest Revenue column" \
  --save

# Second run (different file, same skill reused)
python -m muse_autoskill \
  "Read /tmp/q2_sales.csv and return the top 3 rows by Revenue"
```

**What to observe:**
1. First run: agent calls `skill_create` → Docker evaluates → skill registered in `~/.autoskill/skills/`
2. Second run: agent calls `read_skill("csv-parser")` instead → no Docker involved → faster

---

### Use case 2: Web research with memory

**Goal:** Agent searches the web, saves a conclusion to long-term memory, uses it next run.

```bash
# Run 1: web search + memory
python -m muse_autoskill \
  "What is the current Python stable version? Save the answer to memory." \
  --save

# Run 2: agent already knows without searching
python -m muse_autoskill \
  "What Python version should I use for new projects?"
```

**What to observe:**
- After Run 1: `~/.autoskill/memory/long_term_memory/memory.md` contains a bullet note
- Run 2's system prompt shows the memory — the agent answers without calling `web_search`

---

### Use case 3: Multi-session long task

**Goal:** Break a large analysis across two sessions.

```python
from agent.agent import create_agent, save_session, resume_agent

# Session 1
agent = create_agent()
r1 = agent.run("Analyse sales_jan.csv: compute mean, median, and identify outliers")
session_id = r1.session_id
save_session(agent)
print("Session:", session_id)

# Session 2 (run in a new process or the next day)
agent = resume_agent(session_id)
r2 = agent.run("Now compare those stats with sales_feb.csv")
print(r2.final_answer)
```

---

### Use case 4: Skill bank warm-up (batch pre-creation)

Pre-populate the skill bank before deploying your agent in production:

```python
from agent.agent import create_agent

agent = create_agent()

skills_to_create = [
    "Parse a JSON Lines (.jsonl) file and return records matching a filter expression",
    "Call a REST API endpoint with optional Bearer token auth and return the JSON response",
    "Convert a pandas DataFrame to a Markdown table string",
    "Run a shell command safely and capture stdout/stderr with a timeout",
]

for desc in skills_to_create:
    result = agent.run(f"Create a skill for this capability: {desc}")
    print(result.final_answer)
```

After this batch, `~/.autoskill/skills/` will contain validated, tested skills ready to reuse.

---

### Use case 5: Skill refinement smoke test

Manually degrade a skill and verify the refiner fixes it:

```python
from pathlib import Path
from skills.skill_bank import SkillBank
from skills.skill_evaluator import SkillEvaluator
from skills.skill_refiner import SkillRefiner
from config import PRUNE_FAILURE_THRESHOLD

bank = SkillBank()

# Pick any skill with tests
skill_name = bank.names()[0]
skill_path = bank.get(skill_name).path

# Corrupt its script
main_py = skill_path / "scripts" / "main.py"
original = main_py.read_text()
main_py.write_text("raise RuntimeError('broken')\n")

# Mark it as degraded
for _ in range(PRUNE_FAILURE_THRESHOLD):
    bank.record_failure(skill_name)

# Refine — LLM should patch and fix it
evaluator = SkillEvaluator(bank)
refiner = SkillRefiner(bank, evaluator)
result = refiner.refine(skill_name)
print(result)  # RefinementResult[REFINED] ...

# Restore original just in case
main_py.write_text(original)
```

---

### Use case 6: Context compression verification

Verify that compression preserves correctness on a long multi-turn task:

```python
from agent.agent import create_agent
from agent.context import AgentContext

agent = create_agent()

# Run a deliberately long task that fills context
result = agent.run(
    "Process each of the following 50 items one by one, computing a Fibonacci number "
    "for each index: " + ", ".join(str(i) for i in range(50))
)

ctx = agent.ctx
active = ctx.active_chain()
full = ctx.full_history()

print(f"Active chain nodes: {len(active)}")
print(f"Full history nodes: {len(full)}")
print(f"L1 compressions: {agent._get_compressor().stats['l1_compressions']}")
print(f"L2 compressions: {agent._get_compressor().stats['l2_compressions']}")

# Full history should be larger than active chain if compression occurred
assert len(full) >= len(active)
print(result.final_answer[:500])
```

---

## Checking the skill bank state

```python
from skills.skill_bank import SkillBank

bank = SkillBank()
print(bank.summary())
# SkillBank @ ~/.autoskill/skills (4 skills)
#   csv-parser  uses=5 failures=0
#   json-filter uses=2 failures=0
#   rest-client uses=8 failures=1
#   ...
```

---

## Resetting the skill bank and memory (test teardown)

```bash
rm -rf ~/.autoskill/skills/*     # clear skill bank
rm -f ~/.autoskill/memory/long_term_memory/memory.md  # clear long-term memory
rm -rf ~/.autoskill/sessions/*   # clear saved sessions
```

Or in Python:

```python
import shutil
from config import SKILL_BANK_DIR, LONG_TERM_MEMORY_FILE, SESSIONS_DIR

shutil.rmtree(SKILL_BANK_DIR, ignore_errors=True)
LONG_TERM_MEMORY_FILE.unlink(missing_ok=True)
shutil.rmtree(SESSIONS_DIR, ignore_errors=True)
```

---

## CI integration

For CI pipelines (no Docker):

```yaml
# .github/workflows/test.yml
- name: Run unit tests
  run: python -m pytest tests/ -m "not integration" -q
  env:
    OPENAI_API_KEY: ""   # not needed for unit tests
```

For full integration CI (with Docker):

```yaml
- name: Run integration tests
  run: python -m pytest tests/ -m integration -v -s
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
  services:
    docker:
      image: docker:dind
```
