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


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def test_estimate_tokens_basic():
    assert estimate_tokens("hello") == 1
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("") == 1  # minimum 1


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
    """After VERIFY_COMPLETION_TURN_THRESHOLD, plain text is treated as answer."""
    from config import VERIFY_COMPLETION_TURN_THRESHOLD
    bank = make_bank(tmp_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=make_memory(tmp_path))
    agent._client = MagicMock()

    # Enough plain-text responses to exceed the threshold
    responses = [make_text_response("step answer")] * (VERIFY_COMPLETION_TURN_THRESHOLD + 1)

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
    assert call_count["n"] == 3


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
