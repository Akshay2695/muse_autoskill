"""
Tests for Phase 8 (cross-session resume), Phase 9 (web_search), and
Phase 10 (CLI entrypoint).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import importlib.util

from agent.agent import MUSEAgent, create_agent, save_session, resume_agent
from memory.memory_manager import MemoryManager
from skills.skill_bank import SkillBank
from tools.builtin_tools import ToolDispatcher, _real_web_search


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "_muse_main",
        str(Path(__file__).parents[1] / "__main__.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


cli_main = _load_cli()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_bank(tmp_path: Path) -> SkillBank:
    return SkillBank(bank_dir=tmp_path / "bank")


def make_agent(tmp_path: Path) -> MUSEAgent:
    bank = make_bank(tmp_path)
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)
    agent._client = MagicMock()
    return agent


# ---------------------------------------------------------------------------
# Phase 8: save / resume
# ---------------------------------------------------------------------------

def test_save_session_creates_file(tmp_path: Path):
    agent = make_agent(tmp_path)
    path = save_session(agent, sessions_dir=tmp_path / "sessions")
    assert Path(path).exists()
    data = json.loads(Path(path).read_text())
    assert data["session_id"] == agent.ctx.session_id


def test_resume_agent_restores_context(tmp_path: Path):
    agent = make_agent(tmp_path)
    agent.ctx.append("user", "hello", token_estimate=5)
    agent.ctx.append("assistant", "world", token_estimate=5)

    sessions_dir = tmp_path / "sessions"
    save_session(agent, sessions_dir=sessions_dir)
    session_id = agent.ctx.session_id

    resumed = resume_agent(
        session_id,
        bank_dir=tmp_path / "bank",
        sessions_dir=sessions_dir,
    )
    assert resumed.ctx.session_id == session_id
    roles = [n.role for n in resumed.ctx.full_history()]
    assert "user" in roles
    assert "assistant" in roles


def test_resume_agent_raises_on_missing_session(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="not found"):
        resume_agent(
            "does-not-exist",
            bank_dir=tmp_path / "bank",
            sessions_dir=tmp_path / "sessions",
        )


def test_resumed_agent_context_is_independent(tmp_path: Path):
    """Modifying the resumed agent's context doesn't affect a second load."""
    agent = make_agent(tmp_path)
    sessions_dir = tmp_path / "sessions"
    save_session(agent, sessions_dir=sessions_dir)
    sid = agent.ctx.session_id

    r1 = resume_agent(sid, bank_dir=tmp_path / "bank", sessions_dir=sessions_dir)
    r1.ctx.append("user", "extra turn", token_estimate=5)
    # Re-save r1's modified context
    save_session(r1, sessions_dir=sessions_dir)

    r2 = resume_agent(sid, bank_dir=tmp_path / "bank", sessions_dir=sessions_dir)
    turns = [n.content for n in r2.ctx.full_history()]
    assert "extra turn" in turns


# ---------------------------------------------------------------------------
# Phase 9: web_search
# ---------------------------------------------------------------------------

def test_real_web_search_returns_error_when_no_api_key():
    with patch("tools.builtin_tools._real_web_search", wraps=_real_web_search):
        with patch("config.TAVILY_API_KEY", ""):
            result = _real_web_search("python tutorial", num_results=3)
    assert "TAVILY_API_KEY" in result or "error" in result.lower()


def test_real_web_search_returns_error_on_client_failure():
    mock_client = MagicMock()
    mock_client.search.side_effect = OSError("connection refused")
    with patch("config.TAVILY_API_KEY", "fake-key"), \
         patch("tavily.TavilyClient", return_value=mock_client):
        result = _real_web_search("python tutorial", num_results=3)
    assert "error" in result.lower()


def test_real_web_search_returns_no_results_on_empty_response():
    mock_client = MagicMock()
    mock_client.search.return_value = {"results": []}
    with patch("config.TAVILY_API_KEY", "fake-key"), \
         patch("tavily.TavilyClient", return_value=mock_client):
        result = _real_web_search("xyzzy obscure query", num_results=3)
    assert "no results" in result.lower()


def test_real_web_search_parses_results():
    mock_client = MagicMock()
    mock_client.search.return_value = {
        "results": [
            {"title": "Example Title", "url": "https://example.com", "content": "A short snippet."},
        ]
    }
    with patch("config.TAVILY_API_KEY", "fake-key"), \
         patch("tavily.TavilyClient", return_value=mock_client):
        result = _real_web_search("example", num_results=5)
    assert "Example Title" in result
    assert "example.com" in result


def test_web_search_registered_in_default_dispatcher():
    from tools.builtin_tools import (
        build_default_dispatcher,
        _real_web_search,
        _stub_skill_run,
    )
    d = build_default_dispatcher()
    assert "web_search" in d.registered_names()
    assert "skill_run" in d.registered_names()
    # The registered handler should be the real one (not the stub)
    handler = d._handlers["web_search"]
    assert handler is _real_web_search
    assert d._handlers["skill_run"] is _stub_skill_run


# ---------------------------------------------------------------------------
# Phase 10: CLI
# ---------------------------------------------------------------------------

def test_cli_runs_task_and_prints_answer(tmp_path: Path, capsys):
    from unittest.mock import MagicMock, patch

    bank = make_bank(tmp_path)
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mock_agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)
    mock_agent._client = MagicMock()

    from agent.agent import AgentResult
    mock_result = AgentResult(
        final_answer="Paris",
        success=True,
        turn_count=1,
        termination_reason="final_answer",
        session_id="test-sess",
        total_tokens_used=10,
    )

    with patch("agent.agent.create_agent", return_value=mock_agent), \
         patch.object(mock_agent, "run", return_value=mock_result):
        rc = cli_main(["What is the capital of France?"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "Paris" in captured.out


def test_cli_nonzero_exit_on_no_final_answer(tmp_path: Path, capsys):
    from agent.agent import AgentResult

    bank = make_bank(tmp_path)
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mock_agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)
    mock_agent._client = MagicMock()

    mock_result = AgentResult(
        final_answer=None,
        success=False,
        turn_count=100,
        termination_reason="max_turns_reached",
        session_id="test-sess",
        total_tokens_used=1000,
    )

    with patch("agent.agent.create_agent", return_value=mock_agent), \
         patch.object(mock_agent, "run", return_value=mock_result):
        rc = cli_main(["Impossible task"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "max_turns_reached" in captured.err


def test_cli_resume_flag_calls_resume_agent(tmp_path: Path, capsys):
    from agent.agent import AgentResult

    bank = make_bank(tmp_path)
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mock_agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)
    mock_agent._client = MagicMock()

    mock_result = AgentResult(
        final_answer="done",
        success=True,
        turn_count=1,
        termination_reason="final_answer",
        session_id="abc123",
        total_tokens_used=5,
    )

    with patch("agent.agent.resume_agent", return_value=mock_agent) as mock_resume, \
         patch.object(mock_agent, "run", return_value=mock_result):
        rc = cli_main(["Continue", "--resume", "abc123"])

    assert rc == 0
    mock_resume.assert_called_once()
    assert mock_resume.call_args[0][0] == "abc123"


def test_cli_save_flag_calls_save_session(tmp_path: Path, capsys):
    from agent.agent import AgentResult

    bank = make_bank(tmp_path)
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mock_agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)
    mock_agent._client = MagicMock()

    mock_result = AgentResult(
        final_answer="done",
        success=True,
        turn_count=1,
        termination_reason="final_answer",
        session_id="sess",
        total_tokens_used=5,
    )

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()

    with patch("agent.agent.create_agent", return_value=mock_agent), \
         patch.object(mock_agent, "run", return_value=mock_result), \
         patch("agent.agent.save_session", return_value=str(sessions_dir / "sess.json")) as mock_save:
        rc = cli_main(["task", "--save", f"--sessions-dir={sessions_dir}"])

    assert rc == 0
    mock_save.assert_called_once()
