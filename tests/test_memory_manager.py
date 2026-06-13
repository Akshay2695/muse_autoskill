"""Tests for MemoryManager, LongTermMemory, and ShortTermMemory."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from memory.memory_manager import LongTermMemory, MemoryManager, ShortTermMemory


# ---------------------------------------------------------------------------
# ShortTermMemory
# ---------------------------------------------------------------------------

def test_stm_append_and_retrieve():
    stm = ShortTermMemory(capacity=10)
    stm.append("step 1", tag="observation")
    stm.append("step 2", tag="result")
    entries = stm.all()
    assert len(entries) == 2
    assert entries[0].content == "step 1"
    assert entries[1].tag == "result"


def test_stm_ring_buffer_evicts_oldest():
    stm = ShortTermMemory(capacity=3)
    for i in range(5):
        stm.append(f"entry {i}")
    entries = stm.all()
    assert len(entries) == 3
    assert entries[0].content == "entry 2"
    assert entries[-1].content == "entry 4"


def test_stm_recent_returns_last_n():
    stm = ShortTermMemory(capacity=20)
    for i in range(10):
        stm.append(f"e{i}")
    recent = stm.recent(3)
    assert len(recent) == 3
    assert recent[-1].content == "e9"


def test_stm_clear():
    stm = ShortTermMemory()
    stm.append("x")
    stm.clear()
    assert len(stm) == 0


def test_stm_to_text_empty():
    stm = ShortTermMemory()
    assert stm.to_text() == ""


def test_stm_to_text_nonempty():
    stm = ShortTermMemory()
    stm.append("thing A", tag="obs")
    text = stm.to_text()
    assert "thing A" in text
    assert "obs" in text


# ---------------------------------------------------------------------------
# LongTermMemory
# ---------------------------------------------------------------------------

def test_ltm_creates_file_on_init(tmp_path: Path):
    path = tmp_path / "mem" / "ltm.md"
    ltm = LongTermMemory(path=path)
    assert path.exists()


def test_ltm_append_and_read(tmp_path: Path):
    ltm = LongTermMemory(path=tmp_path / "ltm.md")
    ltm.append("Use pandas for dataframes.")
    ltm.append("Prefer list comprehensions.")
    content = ltm.read()
    assert "Use pandas for dataframes." in content
    assert "Prefer list comprehensions." in content


def test_ltm_notes_strips_bullet_prefix(tmp_path: Path):
    ltm = LongTermMemory(path=tmp_path / "ltm.md")
    ltm.append("note one")
    ltm.append("note two")
    notes = ltm.notes()
    # notes() strips the "- [timestamp] " prefix; should contain raw content
    assert any("note one" in n for n in notes)
    assert any("note two" in n for n in notes)


def test_ltm_len(tmp_path: Path):
    ltm = LongTermMemory(path=tmp_path / "ltm.md")
    assert len(ltm) == 0
    ltm.append("a")
    ltm.append("b")
    assert len(ltm) == 2


def test_ltm_clear(tmp_path: Path):
    ltm = LongTermMemory(path=tmp_path / "ltm.md")
    ltm.append("important note")
    ltm.clear()
    assert ltm.read() == ""
    assert len(ltm) == 0


def test_ltm_replace_all(tmp_path: Path):
    ltm = LongTermMemory(path=tmp_path / "ltm.md")
    ltm.append("old note")
    ltm.replace_all("- new summarised content\n")
    assert "new summarised content" in ltm.read()
    assert "old note" not in ltm.read()


def test_ltm_persists_across_instances(tmp_path: Path):
    path = tmp_path / "ltm.md"
    ltm1 = LongTermMemory(path=path)
    ltm1.append("persisted note")

    ltm2 = LongTermMemory(path=path)
    assert "persisted note" in ltm2.read()


def test_ltm_ignores_empty_append(tmp_path: Path):
    ltm = LongTermMemory(path=tmp_path / "ltm.md")
    ltm.append("")
    ltm.append("   ")
    assert len(ltm) == 0


# ---------------------------------------------------------------------------
# Process-safety regression: concurrent process writes must not corrupt file
# ---------------------------------------------------------------------------

def _worker_append(ltm_path: str, note: str) -> None:
    """Subprocess worker: appends one note and exits."""
    # Re-import inside subprocess so it gets its own LongTermMemory instance.
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
    from memory.memory_manager import LongTermMemory
    LongTermMemory(path=pathlib.Path(ltm_path)).append(note)


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_ltm_concurrent_process_writes_no_corruption(tmp_path: Path):
    """Spawn N processes that all append simultaneously; every note must survive."""
    path = tmp_path / "ltm.md"
    LongTermMemory(path=path)  # ensure file exists before workers start

    notes = [f"note-{i}" for i in range(20)]
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_worker_append, args=(str(path), n)) for n in notes]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)

    ltm = LongTermMemory(path=path)
    content = ltm.read()
    missing = [n for n in notes if n not in content]
    assert missing == [], f"Notes lost due to concurrent write corruption: {missing}"


# ---------------------------------------------------------------------------
# MemoryManager
# ---------------------------------------------------------------------------

def test_memory_manager_append_and_read_long_term(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.append_long_term("Always document edge cases.")
    text = mm.read_long_term()
    assert "Always document edge cases." in text


def test_memory_manager_observe_and_retrieve(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.observe("Tool returned 200 OK", tag="http")
    mm.observe("Parsed 42 rows")
    entries = mm.recent_observations(5)
    assert len(entries) == 2
    assert entries[0].tag == "http"


def test_memory_manager_short_term_text(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.observe("obs A")
    text = mm.short_term_text()
    assert "obs A" in text


def test_memory_manager_clear_short_term(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.observe("transient")
    mm.clear_short_term()
    assert len(mm.stm) == 0


def test_memory_manager_prompt_block_empty(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    assert mm.prompt_block() == ""


def test_memory_manager_prompt_block_nonempty(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.append_long_term("Use retry logic.")
    block = mm.prompt_block()
    assert "Long-term memory" in block
    assert "Use retry logic." in block


def test_memory_manager_skill_memory_no_bank(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md", skill_bank=None)
    assert mm.read_skill_memory("anything") == ""


def test_memory_manager_skill_memory_delegates_to_bank(tmp_path: Path):
    mock_bank = MagicMock()
    mock_bank.read_skill_memory.return_value = "skill note"
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md", skill_bank=mock_bank)
    result = mm.read_skill_memory("my-skill")
    assert result == "skill note"
    mock_bank.read_skill_memory.assert_called_once_with("my-skill")


def test_memory_manager_append_skill_memory_delegates(tmp_path: Path):
    mock_bank = MagicMock()
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md", skill_bank=mock_bank)
    mm.append_skill_memory("my-skill", "note text")
    mock_bank.append_skill_memory.assert_called_once_with("my-skill", "note text")


def test_memory_manager_compress_long_term(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.append_long_term("long verbose note A")
    mm.append_long_term("long verbose note B")

    summarise = MagicMock(return_value="- condensed summary")
    mm.compress_long_term(summarise)

    summarise.assert_called_once()
    assert "condensed summary" in mm.read_long_term()
    assert "long verbose note A" not in mm.read_long_term()


def test_memory_manager_compress_skips_empty(tmp_path: Path):
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    summarise = MagicMock()
    mm.compress_long_term(summarise)
    summarise.assert_not_called()


# ---------------------------------------------------------------------------
# Integration: MemoryManager wired into MUSEAgent
# ---------------------------------------------------------------------------

def test_agent_memory_injected_into_system_prompt(tmp_path: Path):
    from agent.agent import MUSEAgent, build_system_prompt
    from skills.skill_bank import SkillBank
    from tools.builtin_tools import ToolDispatcher

    bank = SkillBank(bank_dir=tmp_path / "bank")
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    mm.append_long_term("Always validate inputs.")

    prompt = build_system_prompt(bank, memory_manager=mm)
    assert "Always validate inputs." in prompt


def test_agent_append_memory_persists_to_file(tmp_path: Path):
    from agent.agent import MUSEAgent
    from skills.skill_bank import SkillBank
    from tools.builtin_tools import ToolDispatcher

    ltm_path = tmp_path / "ltm.md"
    bank = SkillBank(bank_dir=tmp_path / "bank")
    mm = MemoryManager(ltm_path=ltm_path)
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)

    agent._handle_append_memory("Cache DB connections.")

    # Read fresh from disk
    ltm2 = LongTermMemory(path=ltm_path)
    assert "Cache DB connections." in ltm2.read()


def test_agent_long_term_memory_seeds_from_text(tmp_path: Path):
    """Legacy long_term_memory_text= kwarg should seed the MemoryManager."""
    from agent.agent import MUSEAgent
    from skills.skill_bank import SkillBank
    from tools.builtin_tools import ToolDispatcher

    bank = SkillBank(bank_dir=tmp_path / "bank")
    agent = MUSEAgent(
        skill_bank=bank,
        dispatcher=ToolDispatcher(),
        long_term_memory_text="- Pre-existing lesson",
        memory_manager=MemoryManager(ltm_path=tmp_path / "ltm.md"),
    )
    # The seed was passed via memory_manager, not long_term_memory_text —
    # check the memory_manager is empty (since the seeding happens in create_agent,
    # not __init__ when memory_manager is explicitly provided).
    # But if no memory_manager is passed, seeding should happen.
    bank2 = SkillBank(bank_dir=tmp_path / "bank2")
    agent2 = MUSEAgent(
        skill_bank=bank2,
        dispatcher=ToolDispatcher(),
        long_term_memory_text="- Pre-existing lesson",
    )
    assert "Pre-existing lesson" in agent2.memory.read_long_term()
