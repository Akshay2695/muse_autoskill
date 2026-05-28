"""Tests for ContextCompressor (Level-1 and Level-2)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from agent.compressor import ContextCompressor
from agent.context import AgentContext, ConversationNode
from config import (
    COMPRESS_KEEP_FIRST_TURNS,
    COMPRESS_KEEP_LAST_TURNS,
    COMPRESS_TOKEN_THRESHOLD,
    NODE_COMPRESS_TOKEN_THRESHOLD,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ctx() -> AgentContext:
    return AgentContext()


def fake_llm(prompt: str) -> str:
    return "[summary]"


def make_compressor(ctx: AgentContext, llm_fn=None) -> ContextCompressor:
    return ContextCompressor(llm_fn=llm_fn or fake_llm, ctx=ctx)


def add_node(ctx: AgentContext, role: str, content: str, tokens: int) -> ConversationNode:
    """Append a node with an explicit token estimate."""
    node = ctx.append(role, content, token_estimate=tokens)
    return node


# ---------------------------------------------------------------------------
# Level-1: per-node summarisation
# ---------------------------------------------------------------------------

def test_l1_compresses_oversized_node():
    ctx = make_ctx()
    node = add_node(ctx, "assistant", "x" * 10_000, NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    compressor = make_compressor(ctx)

    compressor.maybe_compress()

    assert node.is_node_compressed is True
    assert node.compressed_input == "[summary]"
    assert node.active_content() == "[summary]"
    assert node.original_content() == "x" * 10_000


def test_l1_does_not_compress_small_node():
    ctx = make_ctx()
    node = add_node(ctx, "user", "short text", 5)
    compressor = make_compressor(ctx)

    compressor.maybe_compress()

    assert node.is_node_compressed is False


def test_l1_does_not_compress_already_compressed_node():
    ctx = make_ctx()
    node = add_node(ctx, "assistant", "long content", NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    node.is_node_compressed = True
    node.compressed_input = "previous summary"

    llm = MagicMock(return_value="new summary")
    compressor = make_compressor(ctx, llm_fn=llm)
    compressor.maybe_compress()

    llm.assert_not_called()
    assert node.compressed_input == "previous summary"


def test_l1_does_not_compress_summary_node():
    ctx = make_ctx()
    node = add_node(ctx, "assistant", "summary content", NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    node.is_summary = True

    llm = MagicMock(return_value="[summary]")
    compressor = make_compressor(ctx, llm_fn=llm)
    compressor.maybe_compress()

    llm.assert_not_called()


def test_l1_updates_token_estimate_after_compression():
    ctx = make_ctx()
    node = add_node(ctx, "assistant", "x" * 10_000, NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    compressor = make_compressor(ctx, llm_fn=lambda p: "short")
    compressor.maybe_compress()

    assert node.token_estimate == max(1, len("short") // 4)


def test_l1_handles_llm_failure_gracefully():
    ctx = make_ctx()
    node = add_node(ctx, "assistant", "big content", NODE_COMPRESS_TOKEN_THRESHOLD + 1)

    def failing_llm(p):
        raise RuntimeError("API error")

    compressor = make_compressor(ctx, llm_fn=failing_llm)
    compressor.maybe_compress()  # should not raise

    assert node.is_node_compressed is False


def test_l1_stats_count():
    ctx = make_ctx()
    add_node(ctx, "assistant", "big A", NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    add_node(ctx, "assistant", "big B", NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    compressor = make_compressor(ctx)
    compressor.maybe_compress()

    assert compressor.stats["l1_compressions"] == 2


# ---------------------------------------------------------------------------
# Level-2: window-based context collapse
# ---------------------------------------------------------------------------

def _make_long_ctx(n_middle: int = 10) -> AgentContext:
    """
    Build a context with keep_first + n_middle + keep_last nodes and a total
    token count that exceeds COMPRESS_TOKEN_THRESHOLD.
    """
    ctx = make_ctx()
    # How many tokens each node must have to exceed the threshold
    total_needed = COMPRESS_TOKEN_THRESHOLD + 1
    total_nodes = COMPRESS_KEEP_FIRST_TURNS + n_middle + COMPRESS_KEEP_LAST_TURNS
    tokens_per_node = (total_needed // total_nodes) + 1

    for i in range(COMPRESS_KEEP_FIRST_TURNS):
        add_node(ctx, "user", f"first-{i}", tokens_per_node)
    for i in range(n_middle):
        add_node(ctx, "assistant", f"middle-{i}", tokens_per_node)
    for i in range(COMPRESS_KEEP_LAST_TURNS):
        add_node(ctx, "user", f"last-{i}", tokens_per_node)
    return ctx


def test_l2_collapses_middle_window():
    ctx = _make_long_ctx(n_middle=10)
    original_full_count = len(ctx.full_history())

    compressor = make_compressor(ctx)
    compressor.maybe_compress()

    # Active chain should shrink: keep_first + 1 summary + keep_last
    active = ctx.active_chain()
    expected_active = COMPRESS_KEEP_FIRST_TURNS + 1 + COMPRESS_KEEP_LAST_TURNS
    assert len(active) == expected_active

    # Full history is intact
    assert len(ctx.full_history()) == original_full_count

    # The summary node is in the active chain
    summary_nodes = [n for n in active if n.is_summary]
    assert len(summary_nodes) == 1
    assert summary_nodes[0].content == "[summary]"


def test_l2_summary_node_positioned_between_kept_windows():
    ctx = _make_long_ctx(n_middle=6)
    compressor = make_compressor(ctx)
    compressor.maybe_compress()

    active = ctx.active_chain()
    roles = [(n.role, n.is_summary) for n in active]

    # First COMPRESS_KEEP_FIRST_TURNS should not be summaries
    for i in range(COMPRESS_KEEP_FIRST_TURNS):
        assert roles[i][1] is False

    # Middle entry should be the summary
    mid = COMPRESS_KEEP_FIRST_TURNS
    assert roles[mid][1] is True

    # Last COMPRESS_KEEP_LAST_TURNS should not be summaries
    for i in range(1, COMPRESS_KEEP_LAST_TURNS + 1):
        assert roles[-i][1] is False


def test_l2_does_not_compress_when_under_threshold():
    ctx = make_ctx()
    # Add a modest number of nodes well under COMPRESS_TOKEN_THRESHOLD
    for i in range(5):
        add_node(ctx, "user", f"msg {i}", 10)

    llm = MagicMock(return_value="[summary]")
    compressor = make_compressor(ctx, llm_fn=llm)
    compressor.maybe_compress()

    # No L2 call should have been made (L1 also won't trigger with 10 tokens)
    llm.assert_not_called()
    assert compressor.stats["l2_compressions"] == 0


def test_l2_protected_window_covers_all_skips():
    """When chain length ≤ keep_first + keep_last, L2 is skipped entirely."""
    ctx = make_ctx()
    small = COMPRESS_KEEP_FIRST_TURNS + COMPRESS_KEEP_LAST_TURNS
    # Give each node enough tokens to exceed threshold individually
    tokens_per = (COMPRESS_TOKEN_THRESHOLD // small) + 1
    for i in range(small):
        add_node(ctx, "user", f"m{i}", tokens_per)

    llm = MagicMock(return_value="[summary]")
    compressor = make_compressor(ctx, llm_fn=llm)
    compressor.maybe_compress()

    assert compressor.stats["l2_compressions"] == 0


def test_l2_handles_llm_failure_gracefully():
    ctx = _make_long_ctx(n_middle=8)
    original_active = len(ctx.active_chain())

    def failing_llm(p):
        raise RuntimeError("API timeout")

    compressor = make_compressor(ctx, llm_fn=failing_llm)
    compressor.maybe_compress()  # must not raise

    # Active chain unchanged after failure
    assert len(ctx.active_chain()) == original_active


def test_l2_stats_count():
    ctx = _make_long_ctx(n_middle=10)
    compressor = make_compressor(ctx)
    compressor.maybe_compress()

    assert compressor.stats["l2_compressions"] == 1


# ---------------------------------------------------------------------------
# maybe_compress return value
# ---------------------------------------------------------------------------

def test_maybe_compress_returns_false_when_nothing_to_do():
    ctx = make_ctx()
    add_node(ctx, "user", "hi", 5)
    compressor = make_compressor(ctx)
    assert compressor.maybe_compress() is False


def test_maybe_compress_returns_true_when_l1_triggered():
    ctx = make_ctx()
    add_node(ctx, "assistant", "big", NODE_COMPRESS_TOKEN_THRESHOLD + 1)
    compressor = make_compressor(ctx)
    assert compressor.maybe_compress() is True


def test_maybe_compress_returns_true_when_l2_triggered():
    ctx = _make_long_ctx(n_middle=10)
    compressor = make_compressor(ctx)
    assert compressor.maybe_compress() is True


# ---------------------------------------------------------------------------
# Agent integration: compressor is called each turn
# ---------------------------------------------------------------------------

def test_agent_wires_compressor(tmp_path: Path):
    """_get_compressor() returns the same ContextCompressor instance each call."""
    from agent.agent import MUSEAgent
    from memory.memory_manager import MemoryManager
    from skills.skill_bank import SkillBank
    from tools.builtin_tools import ToolDispatcher

    bank = SkillBank(bank_dir=tmp_path / "bank")
    mm = MemoryManager(ltm_path=tmp_path / "ltm.md")
    agent = MUSEAgent(skill_bank=bank, dispatcher=ToolDispatcher(), memory_manager=mm)
    agent._client = MagicMock()

    c1 = agent._get_compressor()
    c2 = agent._get_compressor()
    assert c1 is c2
    assert isinstance(c1, ContextCompressor)
    assert c1.ctx is agent.ctx
