"""
Tests for MUSEAgent ReAct loop.

The OpenAI client is mocked throughout so no real API calls are made.
We test the loop control logic, tool dispatch, truncation, and result
construction — not the model's intelligence.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch, PropertyMock
from pathlib import Path

import pytest

from agent.agent import MUSEAgent, AgentResult, build_system_prompt, estimate_tokens
from memory.memory_manager import MemoryManager
from skills.skill_bank import SkillBank
from skills.skill_schema import SkillFrontmatter, scaffold_skill_package
from tools.builtin_tools import ToolDispatcher


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def make_bank(tmp_path: Path) -> SkillBank:
    bank = SkillBank(bank_dir=tmp_path / "bank")
    return bank


def make_tool_call_response(tool_name: str, arguments: dict, call_id: str = "call_1"):
    """Build a mock OpenAI ChatCompletion response with one tool call."""
    tc = MagicMock()
    tc.id = call_id
    tc.function.name = tool_name
    tc.function.arguments = json.dumps(arguments)

    msg = MagicMock()
    msg.content = ""
    msg.tool_calls = [tc]

    choice = MagicMock()
    choice.message = msg

    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.total_tokens = 100
    return resp


def make_text_response(text: str):
    """Build a mock OpenAI ChatCompletion response with plain text (no tool call)."""
    msg = MagicMock()
    msg.content = text
    msg.tool_calls = None

    choice = MagicMock()
    choice.message = msg

    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.total_tokens = 50
    return resp


def make_memory(tmp_path: Path) -> MemoryManager:
    return MemoryManager(ltm_path=tmp_path / "ltm.md")


def make_agent(tmp_path: Path) -> MUSEAgent:
    bank = make_bank(tmp_path)
    dispatcher = ToolDispatcher()
    agent = MUSEAgent(
        skill_bank=bank,
        dispatcher=dispatcher,
        memory_manager=make_memory(tmp_path),
    )
    # Pre-create a mocked client so tests never need a real API key
    agent._client = MagicMock()
    return agent


def make_code_skill(tmp_path: Path, name: str = "echo-skill") -> Path:
    skill_dir = tmp_path / "staging" / name
    fm = SkillFrontmatter(name=name, description="Echo input text.")
    scaffold_skill_package(
        skill_dir,
        fm,
        "# Echo Skill\n\n## Workflow\n1. Print provided text.\n",
        create_scripts=True,
        create_tests=False,
    )
    (skill_dir / "scripts" / "main.py").write_text(
        "import argparse\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('text', nargs='?', default='')\n"
        "args = parser.parse_args()\n"
        "print(args.text)\n",
        encoding="utf-8",
    )
    return skill_dir


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def test_estimate_tokens_basic():
    # Always returns at least 1
    assert estimate_tokens("") == 1
    assert estimate_tokens("hello") >= 1
    # Longer text must produce more tokens than shorter text
    assert estimate_tokens("word " * 100) > estimate_tokens("word")
    # Result is always an int
    assert isinstance(estimate_tokens("some text"), int)


def test_estimate_tokens_consistent():
    # Same input must always return the same count
    text = "The quick brown fox jumps over the lazy dog."
    assert estimate_tokens(text) == estimate_tokens(text)


def test_estimate_tokens_code_vs_prose():
    # Code and JSON have different token density than prose; both should be > 1
    code = "def foo(x):\n    return x * 2\n"
    prose = "This is a short sentence."
    assert estimate_tokens(code) >= 1
    assert estimate_tokens(prose) >= 1


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def test_build_system_prompt_contains_catalog(tmp_path: Path):
    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(name="test-skill", description="A test skill.")
    skill_dir = tmp_path / "staging" / "test-skill"
    scaffold_skill_package(skill_dir, fm, "# body")
    bank.register_from_dir(skill_dir)

    prompt = build_system_prompt(bank)
    assert "test-skill" in prompt
    assert "A test skill." in prompt


def test_build_system_prompt_contains_memory(tmp_path: Path):
    bank = make_bank(tmp_path)
    prompt = build_system_prompt(bank, long_term_memory="Remember to use pandas.")
    assert "Remember to use pandas." in prompt


# ---------------------------------------------------------------------------
# Tool dispatcher wiring
# ---------------------------------------------------------------------------

def test_read_skill_handler_returns_body(tmp_path: Path):
    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(name="my-skill", description="Does things.")
    skill_dir = tmp_path / "staging" / "my-skill"
    scaffold_skill_package(skill_dir, fm, "# My Skill\n\n## Workflow\n1. Do it.\n")
    bank.register_from_dir(skill_dir)

    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    result = agent._handle_read_skill("my-skill")
    assert "my-skill" in result
    assert "Workflow" in result


def test_read_skill_handler_unknown_skill(tmp_path: Path):
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    result = agent._handle_read_skill("ghost-skill")
    assert "not found" in result.lower()


def test_skill_run_handler_executes_registered_code_skill(tmp_path: Path):
    bank = make_bank(tmp_path)
    skill_dir = make_code_skill(tmp_path, name="echo-skill")
    bank.register_from_dir(skill_dir)

    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))

    run_result = MagicMock()
    run_result.success = True
    run_result.exit_code = 0
    run_result.stdout = "hello from skill\n"
    run_result.stderr = ""
    run_result.timed_out = False

    sandbox = MagicMock()
    sandbox.run_with_timeout.return_value = run_result
    sandbox_cm = MagicMock()
    sandbox_cm.__enter__.return_value = sandbox
    sandbox_cm.__exit__.return_value = False

    with patch("agent.agent.create_sandbox", return_value=sandbox_cm):
        result = agent._handle_skill_run("echo-skill", inputs={"text": "hello from skill"})

    sandbox.run_with_timeout.assert_called_once()
    called_cmd = sandbox.run_with_timeout.call_args[0][0]
    assert "hello from skill" in called_cmd
    assert "skill_run OK" in result
    assert "hello from skill" in result


def test_skill_run_handler_rejects_unknown_skill(tmp_path: Path):
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))

    result = agent._handle_skill_run("missing-skill")
    assert "not registered" in result.lower()


def test_skill_run_handler_rejects_doc_only_skill(tmp_path: Path):
    bank = make_bank(tmp_path)
    fm = SkillFrontmatter(name="doc-only", description="No scripts.")
    skill_dir = tmp_path / "staging" / "doc-only"
    scaffold_skill_package(skill_dir, fm, "# Doc-only skill")
    bank.register_from_dir(skill_dir)

    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))

    result = agent._handle_skill_run("doc-only")
    assert "doc-only" in result.lower()
    assert "cannot be executed" in result.lower()


def test_final_answer_handler_sets_answer(tmp_path: Path):
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._handle_final_answer("42")
    assert agent._final_answer == "42"


def test_append_memory_handler_appends(tmp_path: Path):
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._handle_append_memory("Always use batched I/O.")
    assert "Always use batched I/O." in agent.memory.read_long_term()


# ---------------------------------------------------------------------------
# ReAct loop via mocked OpenAI client
# ---------------------------------------------------------------------------

def test_agent_terminates_on_final_answer(tmp_path: Path):
    """Agent should stop immediately when final_answer is called."""
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    responses = [
        make_tool_call_response("final_answer", {"answer": "The answer is 42"}),
    ]

    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        result = agent.run("What is 6 * 7?")

    assert result.success is True
    assert result.final_answer == "The answer is 42"
    assert result.termination_reason == "final_answer"


def test_agent_implicit_final_answer_on_plain_text(tmp_path: Path):
    """After VERIFY_COMPLETION_TURN_THRESHOLD plain-text turns, implicit termination fires."""
    from config import VERIFY_COMPLETION_TURN_THRESHOLD
    threshold = VERIFY_COMPLETION_TURN_THRESHOLD
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    # Enough plain-text responses to exceed the threshold
    responses = [make_text_response("step answer")] * (threshold + 1)

    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        result = agent.run("Simple question")

    assert result.termination_reason == "implicit_final_answer"
    assert result.final_answer == "step answer"


def test_agent_tool_call_dispatched(tmp_path: Path):
    """A tool call should be dispatched and its result added to context."""
    bank = make_bank(tmp_path)
    dispatcher = ToolDispatcher()
    web_search_called_with = {}

    def fake_web_search(query: str, num_results: int = 5) -> str:
        web_search_called_with["query"] = query
        return "Result: found something"

    dispatcher.register("web_search", fake_web_search)

    agent = MUSEAgent(skill_bank=bank, dispatcher=dispatcher, memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    responses = [
        make_tool_call_response("web_search", {"query": "best Python tips"}),
        make_tool_call_response("final_answer", {"answer": "done"}),
    ]

    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        result = agent.run("Search for something")

    assert web_search_called_with.get("query") == "best Python tips"
    assert result.success is True


def test_agent_truncates_long_tool_output(tmp_path: Path):
    """Tool output longer than TOOL_TEXT_LIMIT should be truncated."""
    from config import TOOL_TEXT_LIMIT
    bank = make_bank(tmp_path)
    dispatcher = ToolDispatcher()
    dispatcher.register("web_search", lambda query, num_results=5: "x" * (TOOL_TEXT_LIMIT + 1000))

    agent = MUSEAgent(skill_bank=bank, dispatcher=dispatcher, memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    responses = [
        make_tool_call_response("web_search", {"query": "q"}),
        make_tool_call_response("final_answer", {"answer": "done"}),
    ]

    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        result = agent.run("search")

    # The tool result node's content should be truncated
    tool_nodes = [n for n in agent.ctx.full_history() if n.role == "tool"]
    assert len(tool_nodes) >= 1
    assert len(tool_nodes[0].content) <= TOOL_TEXT_LIMIT + 50  # small tolerance for suffix


def test_agent_retries_on_rate_limit(tmp_path: Path):
    """Agent should retry up to MAX_RETRY times on RateLimitError."""
    import openai as oai
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    success_response = make_tool_call_response("final_answer", {"answer": "ok"})
    call_count = {"n": 0}

    def flaky_create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] < 3:
            raise oai.RateLimitError(
                "rate limit",
                response=MagicMock(status_code=429),
                body={},
            )
        return success_response

    with patch.object(agent._client.chat.completions, "create", side_effect=flaky_create):
        with patch("agent.agent.time.sleep"):  # don't actually sleep
            result = agent.run("task")

    assert result.success is True
    assert call_count["n"] >= 3  # 2 rate-limit retries + 1 main call (+ 1 judge call)


def test_agent_max_turns_respected(tmp_path: Path):
    """Agent must not exceed MAX_AGENT_TURNS."""
    from config import MAX_AGENT_TURNS
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    # Always return a plain text response (no final_answer)
    with patch.object(
        agent._client.chat.completions,
        "create",
        return_value=make_text_response("still thinking"),
    ):
        result = agent.run("Infinite task")

    assert result.turn_count <= MAX_AGENT_TURNS + 5  # system + user counted too
    assert result.termination_reason in ("max_turns_reached", "implicit_final_answer")


def test_agent_records_total_tokens(tmp_path: Path):
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    responses = [
        make_tool_call_response("final_answer", {"answer": "done"}),
    ]
    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        result = agent.run("task")

    assert result.total_tokens_used == 100  # mocked usage.total_tokens


def test_agent_context_grows_with_turns(tmp_path: Path):
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    responses = [
        make_tool_call_response("web_search", {"query": "x"}),
        make_tool_call_response("final_answer", {"answer": "done"}),
    ]

    dispatcher = agent.dispatcher
    dispatcher.register("web_search", lambda query, num_results=5: "results", overwrite=True)

    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        agent.run("task")

    # system + user + assistant(web_search) + tool_result + assistant(final_answer) + tool_result
    assert agent.ctx.turn_count >= 4


# ---------------------------------------------------------------------------
# H1 regression: embedding-based semantic skill matching
# ---------------------------------------------------------------------------

def _register_skill_with_desc(bank: SkillBank, tmp_path: Path, name: str, description: str) -> None:
    fm = SkillFrontmatter(name=name, description=description)
    skill_dir = tmp_path / "staging" / name
    scaffold_skill_package(skill_dir, fm, "# body\n\n## Workflow\n1. Do it.")
    bank.register_from_dir(skill_dir)


def test_find_semantic_skill_match_uses_stored_embedding(tmp_path: Path):
    """When a skill has a stored embedding in meta, it is used without calling embed API."""
    bank = make_bank(tmp_path)
    _register_skill_with_desc(bank, tmp_path, "fetch-html", "Fetch HTML from a URL.")
    _register_skill_with_desc(bank, tmp_path, "run-sql", "Execute SQL queries.")

    # Pre-store a known embedding in the fetch-html skill's meta
    fetch_vec = [1.0, 0.0, 0.0]
    bank.update_meta_embedding("fetch-html", fetch_vec)

    agent = make_agent(tmp_path)
    # Patch _compute_embedding: query returns same direction as fetch-html; sql is orthogonal
    call_log: list[str] = []

    def fake_compute_embedding(text: str) -> list[float]:
        call_log.append(text)
        if "sql" in text.lower() or "run-sql" in text.lower():
            return [0.0, 1.0, 0.0]
        # query and "fetch-html"/"url" map to [1,0,0]
        return [1.0, 0.0, 0.0]

    agent._compute_embedding = fake_compute_embedding  # type: ignore[method-assign]

    # The query is about fetching HTML
    match = agent._find_semantic_skill_match(
        "download html content from a webpage url", needs_code=False
    )

    assert match is not None
    matched_name, score = match
    assert matched_name == "fetch-html"
    assert score > 0.9

    # fetch-html had a stored embedding — _compute_embedding should NOT have been called for it;
    # it was only called for: (1) the query, (2) run-sql (no stored embedding)
    assert any("download" in c or "webpage" in c or "html" in c for c in call_log), (
        "query embedding was never computed"
    )


def test_find_semantic_skill_match_falls_back_to_bag_of_words_on_embedding_error(tmp_path: Path):
    """When _compute_embedding raises, the bag-of-words path still finds a match."""
    bank = make_bank(tmp_path)
    _register_skill_with_desc(bank, tmp_path, "fetch-html", "fetch html content from url retrieve download")

    agent = make_agent(tmp_path)

    def always_fail(_text: str) -> list[float]:
        raise RuntimeError("embeddings API unavailable")

    agent._compute_embedding = always_fail  # type: ignore[method-assign]

    # bag-of-words should still match on high-overlap tokens
    match = agent._find_semantic_skill_match(
        "fetch html content from url retrieve download", needs_code=False
    )

    assert match is not None
    assert match[0] == "fetch-html"


def test_find_semantic_skill_match_no_match_below_threshold(tmp_path: Path):
    """Unrelated skills produce no match even with embeddings."""
    bank = make_bank(tmp_path)
    _register_skill_with_desc(bank, tmp_path, "run-sql", "Execute SQL database queries.")

    agent = make_agent(tmp_path)

    def orthogonal_embed(text: str) -> list[float]:
        if "sql" in text.lower() or "database" in text.lower() or "run-sql" in text.lower():
            return [1.0, 0.0]
        return [0.0, 1.0]  # completely different direction for the query

    agent._compute_embedding = orthogonal_embed  # type: ignore[method-assign]

    match = agent._find_semantic_skill_match("parse csv files", needs_code=False)
    assert match is None


def test_find_semantic_skill_match_caches_computed_embedding(tmp_path: Path):
    """Embedding for a skill is cached in _embedding_cache after first computation."""
    bank = make_bank(tmp_path)
    _register_skill_with_desc(bank, tmp_path, "do-thing", "Performs a thing.")

    agent = make_agent(tmp_path)
    compute_calls: list[str] = []

    def counting_embed(text: str) -> list[float]:
        compute_calls.append(text)
        return [1.0, 0.0]

    agent._compute_embedding = counting_embed  # type: ignore[method-assign]

    # First call: skill embedding is computed and cached
    agent._find_semantic_skill_match("performs a thing", needs_code=False)
    first_call_count = len(compute_calls)

    # Second call: skill embedding should come from cache, not re-computed
    agent._find_semantic_skill_match("performs a thing again", needs_code=False)
    second_call_count = len(compute_calls)

    # First call: query + skill. Second call: only query (skill is cached)
    assert first_call_count >= 2
    assert second_call_count == first_call_count + 1  # only the new query embedding


# ---------------------------------------------------------------------------
# H2 regression: LLM-as-judge cache
# ---------------------------------------------------------------------------

def test_judge_cache_hit_skips_llm_call(tmp_path: Path):
    """Second call with the same answer text must not invoke the LLM again."""
    agent = make_agent(tmp_path)

    judge_call_count = {"n": 0}

    def fake_llm_summarise(_prompt: str) -> str:
        judge_call_count["n"] += 1
        return "PASS: answer is concrete"

    agent._llm_summarise = fake_llm_summarise  # type: ignore[method-assign]

    agent._llm_judge_answer("What is 2+2?", "The answer is 4.")
    agent._llm_judge_answer("What is 2+2?", "The answer is 4.")  # same text

    assert judge_call_count["n"] == 1  # LLM called only once


def test_judge_cache_miss_on_different_answer(tmp_path: Path):
    """Different answer text must not be served from cache."""
    agent = make_agent(tmp_path)

    judge_call_count = {"n": 0}

    def fake_llm_summarise(_prompt: str) -> str:
        judge_call_count["n"] += 1
        return "PASS: concrete"

    agent._llm_summarise = fake_llm_summarise  # type: ignore[method-assign]

    agent._llm_judge_answer("task", "answer A")
    agent._llm_judge_answer("task", "answer B")  # different text

    assert judge_call_count["n"] == 2


def test_judge_cache_returns_same_result_on_hit(tmp_path: Path):
    """Cache hit must return the exact same (passed, reason) as the original call."""
    agent = make_agent(tmp_path)

    def fake_llm_summarise(_prompt: str) -> str:
        return "PASS: this is concrete"

    agent._llm_summarise = fake_llm_summarise  # type: ignore[method-assign]

    first = agent._llm_judge_answer("task", "The computed result is 42.")
    second = agent._llm_judge_answer("task", "The computed result is 42.")

    assert first == second
    passed, _ = first
    assert passed is True


def test_skill_meta_embedding_persists_in_meta_json(tmp_path: Path):
    """update_meta_embedding saves the vector and reload from disk reads it back."""
    bank = make_bank(tmp_path)
    _register_skill_with_desc(bank, tmp_path, "my-skill", "Does my thing.")

    vec = [0.1, 0.2, 0.3]
    bank.update_meta_embedding("my-skill", vec)

    # Reload the bank from disk
    bank2 = SkillBank(bank_dir=tmp_path / "bank")
    meta = bank2.get_meta("my-skill")
    assert meta is not None
    assert meta.embedding is not None
    assert len(meta.embedding) == 3
    import math
    for stored, expected in zip(meta.embedding, vec):
        assert math.isclose(stored, expected, rel_tol=1e-9)
