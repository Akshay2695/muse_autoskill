# Paper Summary: MUSE-Autoskill

> **Original paper:** *MUSE-Autoskill: A Multi-dimensional Universal Self-Evolving Agent with Continuous Skill Learning* (arXiv 2605.27366, 2025)

---

## The core problem

Modern LLM agents are stateless. Every time you run them they start from scratch — same reasoning steps, same mistakes, no memory of what worked before. As tasks grow more complex, the context window fills up, performance degrades, and there is no mechanism to carry knowledge forward.

MUSE-Autoskill proposes a system where the agent **continuously builds a library of reusable, tested skills** and **accumulates persistent memory**, so it improves with every task it completes.

---

## Key insight

Rather than prompting the LLM harder, MUSE-Autoskill externalises knowledge into two durable artefacts:

- **Skills** — self-contained, automatically tested Python packages that encapsulate a solved sub-problem
- **Memory** — a growing Markdown note file the agent reads on every run

Both survive restarts. The agent gets progressively more capable without retraining.

---

## The seven components

### 1. Skill Creation
When the agent encounters a novel sub-task, it generates a complete skill package:
- `SKILL.md` — structured documentation (frontmatter + body with workflow)
- `scripts/main.py` — executable Python implementation
- `tests/test_skill.py` — pytest tests

The LLM generates all three. The skill is executed inside an isolated **Docker sandbox**. If tests fail, an **LLM-driven patch retry loop** (up to 3 attempts) attempts to fix the code. Only skills that pass all tests are registered.

### 2. Skill Evaluation
The sandbox runs `pytest` in a `python:3.11-slim` container with no network access. This guarantees:
- Skills are deterministic and self-contained
- Broken skills never enter the bank
- Evaluation is reproducible

### 3. Memory System (three layers)

| Layer | Scope | Persistence | Purpose |
|---|---|---|---|
| Short-term | Single run | In-process ring buffer | Recent observations and intermediate results |
| Long-term | Cross-session | File-backed Markdown (`memory.md`) | Lessons, environment quirks, reusable conclusions |
| Skill-level | Per skill | Per-skill `.memory.md` | Notes about how a specific skill behaves |

The agent writes to long-term memory via the `append_memory` tool. Memory is injected verbatim into the system prompt on every run.

### 4. Context Compression
As a conversation grows, the active context token count can exceed model limits. MUSE-Autoskill applies two levels of compression:

- **Level-1 (per node):** When a single turn exceeds `NODE_COMPRESS_TOKEN_THRESHOLD` (15k tokens), the LLM summarises it in place. The original content is preserved in the DAG for full-history access.
- **Level-2 (window collapse):** When the total active chain exceeds `COMPRESS_TOKEN_THRESHOLD` (180k tokens), the middle window of turns is collapsed into a single summary node. The first and last 5 turns are always kept verbatim.

This allows the agent to operate on tasks of arbitrary length without hitting the model's context limit.

### 5. Skill Refinement
Skills can degrade over time (e.g. their dependencies change, or the environment shifts). When a skill accumulates `PRUNE_FAILURE_THRESHOLD` (3) consecutive test failures, the `SkillRefiner` activates:
1. Re-runs the skill's tests in a fresh sandbox
2. If still failing, calls the LLM with the failure trace to generate a patch
3. Applies the patch and re-evaluates
4. Repeats up to 3 times; on success, overwrites the live skill and resets the failure counter

### 6. Skill Management
As the skill bank grows, two hygiene operations run periodically:

- **Merge:** Pairs of skills whose description embeddings (cosine similarity) exceed `MERGE_SIMILARITY_THRESHOLD` (0.85) are candidates for merging. The LLM produces a unified skill that replaces both.
- **Prune:** Skills that have failed ≥ 3 times and have never been successfully used are removed from the bank entirely. Built-in skills are always exempt.

### 7. Cross-session Resume
The `AgentContext` is a DAG of `ConversationNode` objects. Nodes record content, role, tool calls and results, compression state, and parent pointers. The entire DAG serialises to JSON and can be loaded in a future session, giving the agent continuity across restarts.

---

## The ReAct loop

The agent operates in a **Plan → Action → Observe** cycle (ReAct framework):

```
System prompt (skill catalog + long-term memory)
  ↓
[PLAN] LLM reasons about what to do next
  ↓
[ACTION] Model emits a tool_call (read_skill / skill_create / web_search / append_memory / final_answer)
  ↓
[OBSERVE] Tool is dispatched; result appended to context
  ↓
  ↑ — repeat up to MAX_AGENT_TURNS (100)
```

Context compression runs **before each model call**, so the model always sees a coherent, within-budget view of the conversation.

---

## Experimental results (SkillsBench)

The paper evaluates on SkillsBench, a benchmark of 300 real-world programming and tool-use tasks. Key findings:

- MUSE-Autoskill outperforms baseline GPT-4o by a significant margin on complex multi-step tasks
- Skill reuse rate grows with the number of completed tasks — the agent genuinely gets faster over time
- Context compression preserves task performance on long-horizon tasks where uncompressed agents fail
- The refinement loop recovers ~70% of initially failing skills rather than discarding them

---

## How this implementation maps to the paper

| Paper section | Implementation |
|---|---|
| §3.1 Agent loop | `agent/agent.py` — `MUSEAgent.run()` |
| §3.2 Skill schema | `skills/skill_schema.py` — `SkillFrontmatter`, `SkillPackage` |
| §3.2 Skill creation | `skills/skill_creator.py` — `SkillCreator` |
| §3.2 Skill evaluation | `skills/skill_evaluator.py` — `SkillEvaluator` |
| §3.3 Memory | `memory/memory_manager.py` — `MemoryManager` |
| §3.4 Context compression | `agent/compressor.py` — `ContextCompressor` |
| §3.5 Skill refinement | `skills/skill_refiner.py` — `SkillRefiner` |
| §3.6 Skill management | `skills/skill_manager.py` — `SkillManager` |
| Appendix B Skill schema | `skills/skill_schema.py` — SKILL.md format |
| Appendix D Config | `config.py` |
