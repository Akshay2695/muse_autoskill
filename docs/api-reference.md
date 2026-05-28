# API Reference

Public Python API for all major classes and factory functions.

---

## `agent.agent`

### `create_agent`

```python
def create_agent(
    *,
    bank_dir: Path | None = None,
    long_term_memory_text: str = "",
    session_id: str | None = None,
) -> MUSEAgent
```

Factory function. Bootstraps a fully-wired agent with default paths.

| Parameter | Description |
|---|---|
| `bank_dir` | Override `SKILL_BANK_DIR`. Useful for project-scoped or test banks. |
| `long_term_memory_text` | Seed the memory file with pre-existing text (legacy compat). |
| `session_id` | Pass an existing ID to load that session's context on init. |

**Returns:** Ready-to-run `MUSEAgent`.

---

### `save_session`

```python
def save_session(agent: MUSEAgent, sessions_dir: Path | None = None) -> str
```

Persist the agent's `AgentContext` to `<sessions_dir>/<session_id>.json`.

**Returns:** Absolute path string of the saved file.

---

### `resume_agent`

```python
def resume_agent(
    session_id: str,
    *,
    bank_dir: Path | None = None,
    sessions_dir: Path | None = None,
) -> MUSEAgent
```

Load a previously saved session and return a ready-to-continue agent.

**Raises:** `FileNotFoundError` if the session file does not exist.

---

### `MUSEAgent`

```python
class MUSEAgent:
    def __init__(
        self,
        skill_bank: SkillBank,
        dispatcher: ToolDispatcher | None = None,
        *,
        model: str | None = None,
        long_term_memory_text: str = "",
        session_id: str | None = None,
        memory_manager: MemoryManager | None = None,
    )
```

The main agent class. Usually constructed via `create_agent()`.

#### Attributes

| Attribute | Type | Description |
|---|---|---|
| `skill_bank` | `SkillBank` | The live skill registry |
| `memory` | `MemoryManager` | All three memory layers |
| `ctx` | `AgentContext` | The conversation DAG |
| `model` | `str` | OpenAI model name |
| `dispatcher` | `ToolDispatcher` | Routes tool calls to handlers |

#### `run`

```python
def run(self, task: str) -> AgentResult
```

Execute the full ReAct loop on `task`. Blocks until completion (or `MAX_AGENT_TURNS`).

#### `_get_compressor`

```python
def _get_compressor(self) -> ContextCompressor
```

Lazy accessor for the `ContextCompressor` (shared LLM function, same context).

---

### `AgentResult`

```python
@dataclass
class AgentResult:
    final_answer: str | None
    success: bool
    turn_count: int
    termination_reason: str   # "final_answer" | "max_turns_reached" | "exception" | "implicit_final_answer"
    session_id: str
    total_tokens_used: int
    error: str | None
```

---

## `agent.context`

### `AgentContext`

```python
class AgentContext:
    def __init__(self, session_id: str | None = None)
```

DAG of `ConversationNode` objects representing the conversation history.

#### Key methods

| Method | Signature | Description |
|---|---|---|
| `append` | `(role, content, *, token_estimate) → ConversationNode` | Add a new node as child of current tip |
| `active_chain` | `() → list[ConversationNode]` | Ordered list from root to tip (what the model sees) |
| `full_history` | `() → list[ConversationNode]` | All nodes including compressed-away ones |
| `active_chain_tokens` | `() → int` | Sum of `token_estimate` across active chain |
| `to_openai_messages` | `() → list[dict]` | Flatten active chain to OpenAI messages format |
| `save` | `(path: Path) → None` | Serialise full DAG to JSON |
| `load` | `(path: Path) → AgentContext` | Classmethod. Deserialise from JSON. |

#### Properties

| Property | Type | Description |
|---|---|---|
| `tip` | `ConversationNode \| None` | Most recent active node |
| `session_id` | `str` | UUID for this session |
| `turn_count` | `int` | Number of assistant turns so far |

---

### `ConversationNode`

```python
@dataclass
class ConversationNode:
    node_id: str                  # UUID
    role: str                     # "system" | "user" | "assistant" | "tool"
    content: str                  # original content
    parent_id: str | None
    token_estimate: int
    tool_calls: list[ToolCall]
    compressed_input: str | None  # L1 summary (if compressed)
    is_node_compressed: bool      # True after L1 compression
    is_summary: bool              # True for L2 summary nodes
```

#### Key methods

| Method | Returns | Description |
|---|---|---|
| `active_content()` | `str` | `compressed_input` if compressed, else `content` |
| `original_content()` | `str` | Always returns `content` |

---

## `memory.memory_manager`

### `MemoryManager`

```python
class MemoryManager:
    def __init__(
        self,
        *,
        ltm_path: Path | None = None,
        stm_capacity: int = 50,
        skill_bank=None,
    )
```

Façade over all three memory layers.

#### Long-term memory

| Method | Signature | Description |
|---|---|---|
| `append_long_term` | `(note: str) → None` | Persist a timestamped bullet note |
| `read_long_term` | `() → str` | Full file contents |
| `long_term_notes` | `() → list[str]` | List of individual note strings |

#### Short-term memory

| Method | Signature | Description |
|---|---|---|
| `observe` | `(content, *, tag="observation") → None` | Add to ring buffer |
| `recent_observations` | `(n=10) → list[ShortTermEntry]` | Last N entries |
| `short_term_text` | `() → str` | Bulleted Markdown of all entries |
| `clear_short_term` | `() → None` | Wipe the ring buffer |

#### Skill-level memory

| Method | Signature | Description |
|---|---|---|
| `read_skill_memory` | `(skill_name) → str` | Read `.memory.md` for the named skill |
| `append_skill_memory` | `(skill_name, note) → None` | Append to `.memory.md` |

#### Prompt injection

| Method | Returns | Description |
|---|---|---|
| `prompt_block` | `str` | Formatted `## Long-term memory` section for system prompt |
| `compress_long_term` | `(llm_summarise_fn) → None` | Replace LTM with an LLM-generated summary |

---

## `skills.skill_bank`

### `SkillBank`

```python
class SkillBank:
    def __init__(self, bank_dir: Path | None = None)
```

Central registry of `SkillPackage` objects.

#### Registration

| Method | Signature | Description |
|---|---|---|
| `register` | `(pkg, *, is_builtin, overwrite) → None` | Register a `SkillPackage` |
| `register_from_dir` | `(path, *, is_builtin, overwrite) → SkillPackage` | Load + register from directory |

#### Retrieval

| Method | Signature | Returns |
|---|---|---|
| `get` | `(name)` | `SkillPackage \| None` |
| `get_meta` | `(name)` | `SkillMeta \| None` |
| `names` | `()` | `list[str]` — sorted |
| `__contains__` | `(name)` | `bool` |
| `__len__` | | `int` |
| `__iter__` | | `Iterator[SkillPackage]` |

#### Catalog

| Method | Returns | Description |
|---|---|---|
| `catalog` | `list[dict]` | `[{name, description}, ...]` |
| `catalog_markdown` | `str` | Markdown table for system prompt |

#### Usage tracking

| Method | Description |
|---|---|
| `record_use(name)` | Increment usage count |
| `record_failure(name)` | Increment failure count |
| `reset_failure(name)` | Reset failure count to 0 |

#### Management

| Method | Returns | Description |
|---|---|---|
| `remove(name, *, allow_builtin)` | `None` | Delete from bank and disk |
| `prune_stale()` | `list[str]` | Remove dead skills; returns pruned names |
| `update_skill_md(name, *, frontmatter, body)` | `None` | Overwrite SKILL.md in place |

---

## `skills.skill_creator`

### `SkillCreator`

```python
class SkillCreator:
    def __init__(self, skill_bank: SkillBank, evaluator: SkillEvaluator, *, model: str | None = None)
```

| Method | Signature | Returns |
|---|---|---|
| `create` | `(name, description, purpose, *, inputs, outputs, needs_code, workflow)` | `SkillCreationResult` |

### `SkillCreationResult`

```python
@dataclass
class SkillCreationResult:
    success: bool
    skill_name: str
    attempts: int
    registered: bool
    skill_package: SkillPackage | None
    error: str | None
    
    def to_tool_result(self) -> str   # formatted string for agent observation
```

---

## `skills.skill_evaluator`

### `SkillEvaluator`

```python
class SkillEvaluator:
    def __init__(self, skill_bank: SkillBank)
```

| Method | Signature | Returns |
|---|---|---|
| `evaluate` | `(skill_dir: Path, *, register_on_pass=True)` | `EvaluationResult` |

### `EvaluationResult`

```python
@dataclass
class EvaluationResult:
    passed: bool
    skill_name: str
    error_trace: str
    is_doc_only: bool
```

---

## `skills.skill_refiner`

### `SkillRefiner`

```python
class SkillRefiner:
    def __init__(self, skill_bank: SkillBank, evaluator: SkillEvaluator, *, model: str | None = None)
```

| Method | Returns | Description |
|---|---|---|
| `degraded_skills()` | `list[str]` | Skills with `failure_count >= PRUNE_FAILURE_THRESHOLD` |
| `refine(skill_name)` | `RefinementResult` | Patch a single skill |
| `refine_all_degraded()` | `list[RefinementResult]` | Patch all degraded skills |

### `RefinementResult`

```python
@dataclass
class RefinementResult:
    skill_name: str
    refined: bool
    attempts: int
    evaluation: EvaluationResult | None
    error: str | None
```

---

## `skills.skill_manager`

### `SkillManager`

```python
class SkillManager:
    def __init__(
        self,
        skill_bank: SkillBank,
        *,
        model: str | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
    )
```

| Method | Returns | Description |
|---|---|---|
| `prune()` | `list[str]` | Remove dead skills; returns pruned names |
| `find_merge_candidates()` | `list[tuple[str, str, float]]` | Pairs above similarity threshold |
| `merge(name_a, name_b)` | `MergeResult` | Merge two skills via LLM |
| `merge_all_candidates()` | `list[MergeResult]` | Merge all candidate pairs |

### `MergeResult`

```python
@dataclass
class MergeResult:
    merged: bool
    name_a: str
    name_b: str
    merged_name: str | None
    error: str | None
```

---

## `agent.compressor`

### `ContextCompressor`

```python
class ContextCompressor:
    def __init__(self, llm_fn: Callable[[str], str], ctx: AgentContext)
```

| Method | Returns | Description |
|---|---|---|
| `maybe_compress()` | `bool` | Run L1 + L2 checks; returns True if anything was compressed |
| `stats` | `dict` | `{l1_compressions: int, l2_compressions: int}` |

---

## `tools.builtin_tools`

### `ToolDispatcher`

```python
class ToolDispatcher:
    def register(name: str, handler: Callable, *, overwrite: bool = False) → None
    def dispatch(tool_name: str, arguments: dict) → str
    def registered_names() → list[str]
```

### `build_default_dispatcher`

```python
def build_default_dispatcher() -> ToolDispatcher
```

Returns a dispatcher with `skill_create` (stub), `web_search` (DuckDuckGo), and `append_memory` (stub) pre-registered. The agent overwrites `skill_create`, `read_skill`, `final_answer`, and `append_memory` with live implementations in `__init__`.

### Tool schemas

All five tool schemas are importable as module-level constants:

```python
from tools.builtin_tools import (
    READ_SKILL_TOOL,
    SKILL_CREATE_TOOL,
    WEB_SEARCH_TOOL,
    APPEND_MEMORY_TOOL,
    FINAL_ANSWER_TOOL,
    ALL_TOOLS,       # list of all five
)
```

---

## `sandbox.sandbox`

### `create_sandbox`

```python
def create_sandbox(
    image: str = SANDBOX_IMAGE,
    *,
    work_dir: str = SANDBOX_WORK_DIR,
) -> SandboxHandle
```

Context manager. Creates and starts a Docker container.

### `SandboxHandle`

```python
class SandboxHandle:
    def run(cmd: list[str]) -> SandboxRunResult
    def run_with_timeout(cmd: list[str], timeout: int) -> SandboxRunResult
    def upload(local_path: str | Path, container_path: str) -> str
    def upload_content(content: str, container_path: str) -> str
    def download(container_path: str, local_path: str | Path) -> None
    def pip_install(packages: list[str]) -> SandboxRunResult
    def close() -> None
```

### `SandboxRunResult`

```python
@dataclass
class SandboxRunResult:
    exit_code: int
    stdout: str
    stderr: str
```
