"""Tests for AgentContext and ConversationNode DAG."""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from agent.context import AgentContext, ConversationNode, ToolCall


# ---------------------------------------------------------------------------
# ConversationNode
# ---------------------------------------------------------------------------

def test_node_active_content_uncompressed():
    node = ConversationNode(role="user", content="Hello world")
    assert node.active_content() == "Hello world"


def test_node_active_content_compressed():
    node = ConversationNode(role="assistant", content="Long original text")
    node.compressed_input = "Short summary"
    node.is_node_compressed = True
    assert node.active_content() == "Short summary"
    assert node.original_content() == "Long original text"


def test_node_serialisation_roundtrip():
    tc = ToolCall(tool_call_id="id1", tool_name="web_search", arguments={"query": "x"}, result="results")
    node = ConversationNode(role="assistant", content="thinking", tool_calls=[tc])
    d = node.to_dict()
    restored = ConversationNode.from_dict(d)
    assert restored.node_id == node.node_id
    assert restored.role == node.role
    assert restored.content == node.content
    assert len(restored.tool_calls) == 1
    assert restored.tool_calls[0].tool_name == "web_search"
    assert restored.tool_calls[0].result == "results"


# ---------------------------------------------------------------------------
# AgentContext: append and chain traversal
# ---------------------------------------------------------------------------

def test_empty_context():
    ctx = AgentContext()
    assert len(ctx) == 0
    assert ctx.tip is None
    assert ctx.active_chain() == []
    assert ctx.full_history() == []


def test_append_single_node():
    ctx = AgentContext()
    node = ctx.append("user", "Hi there")
    assert ctx.tip is node
    assert len(ctx) == 1
    chain = ctx.active_chain()
    assert len(chain) == 1
    assert chain[0].content == "Hi there"


def test_append_multiple_nodes_preserves_order():
    ctx = AgentContext()
    ctx.append("system", "You are an agent.")
    ctx.append("user", "Task 1")
    ctx.append("assistant", "Thinking...")
    chain = ctx.active_chain()
    assert [n.role for n in chain] == ["system", "user", "assistant"]


def test_active_chain_tokens():
    ctx = AgentContext()
    ctx.append("user", "hello", token_estimate=5)
    ctx.append("assistant", "world", token_estimate=10)
    assert ctx.active_chain_tokens() == 15


def test_full_history_matches_append_order():
    ctx = AgentContext()
    ctx.append("system", "sys")
    ctx.append("user", "u1")
    ctx.append("assistant", "a1")
    history = ctx.full_history()
    assert [n.content for n in history] == ["sys", "u1", "a1"]


def test_history_pointers_are_immutable_after_append():
    ctx = AgentContext()
    n1 = ctx.append("user", "first")
    n2 = ctx.append("assistant", "second")
    n3 = ctx.append("user", "third")

    # Full history chain via history_prev/next
    assert n1.history_prev is None
    assert n1.history_next == n2.node_id
    assert n2.history_prev == n1.node_id
    assert n2.history_next == n3.node_id
    assert n3.history_prev == n2.node_id
    assert n3.history_next is None


# ---------------------------------------------------------------------------
# AgentContext: active chain rewiring (simulates compression side-effects)
# ---------------------------------------------------------------------------

def test_rewiring_parent_id_changes_active_chain():
    ctx = AgentContext()
    n1 = ctx.append("system", "sys")
    n2 = ctx.append("user", "u1")
    n3 = ctx.append("assistant", "a1")
    n4 = ctx.append("user", "u2")

    # Simulate Level-2 compression: create a summary node that replaces n2+n3
    summary = ConversationNode(
        role="assistant",
        content="[summary of n2 and n3]",
        is_summary=True,
        parent_id=n1.node_id,
    )
    ctx._nodes[summary.node_id] = summary
    n4.parent_id = summary.node_id

    # Active chain should now be: n1 → summary → n4
    chain = ctx.active_chain()
    assert len(chain) == 3
    assert chain[0].node_id == n1.node_id
    assert chain[1].node_id == summary.node_id
    assert chain[2].node_id == n4.node_id

    # Full history should still contain n1, n2, n3, n4 (no synthetic node)
    history = ctx.full_history()
    assert len(history) == 4
    ids = [n.node_id for n in history]
    assert n1.node_id in ids
    assert n2.node_id in ids
    assert n3.node_id in ids
    assert n4.node_id in ids


# ---------------------------------------------------------------------------
# AgentContext: to_openai_messages
# ---------------------------------------------------------------------------

def test_to_openai_messages_basic():
    ctx = AgentContext()
    ctx.append("system", "You are helpful.")
    ctx.append("user", "What is 2+2?")
    ctx.append("assistant", "4")

    msgs = ctx.to_openai_messages()
    assert len(msgs) == 3
    assert msgs[0] == {"role": "system", "content": "You are helpful."}
    assert msgs[1] == {"role": "user", "content": "What is 2+2?"}
    assert msgs[2] == {"role": "assistant", "content": "4"}


def test_to_openai_messages_with_tool_calls():
    ctx = AgentContext()
    ctx.append("system", "sys")
    ctx.append("user", "Search for X")
    tc = ToolCall(
        tool_call_id="call_abc",
        tool_name="web_search",
        arguments={"query": "X"},
        result="Found X",
    )
    ctx.append("assistant", "", tool_calls=[tc])

    msgs = ctx.to_openai_messages()
    # system, user, assistant(tool_calls), tool result
    assert len(msgs) == 4

    assistant_msg = msgs[2]
    assert assistant_msg["role"] == "assistant"
    assert "tool_calls" in assistant_msg
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "web_search"

    tool_result_msg = msgs[3]
    assert tool_result_msg["role"] == "tool"
    assert tool_result_msg["tool_call_id"] == "call_abc"
    assert tool_result_msg["content"] == "Found X"


def test_to_openai_messages_uses_compressed_content():
    ctx = AgentContext()
    ctx.append("system", "sys")
    n = ctx.append("user", "Very long user message that was compressed")
    n.compressed_input = "Short summary"
    n.is_node_compressed = True

    msgs = ctx.to_openai_messages()
    user_msg = next(m for m in msgs if m["role"] == "user")
    assert user_msg["content"] == "Short summary"


# ---------------------------------------------------------------------------
# AgentContext: serialisation / persistence
# ---------------------------------------------------------------------------

def test_context_save_and_load(tmp_path: Path):
    ctx = AgentContext(session_id="test-session-123")
    ctx.append("system", "sys")
    ctx.append("user", "hello")
    ctx.append("assistant", "world")

    save_path = tmp_path / "ctx_state.json"
    ctx.save(save_path)

    assert save_path.exists()

    ctx2 = AgentContext.load(save_path)
    assert ctx2.session_id == "test-session-123"
    assert ctx2.turn_count == 3

    chain = ctx2.active_chain()
    assert len(chain) == 3
    assert chain[0].content == "sys"
    assert chain[1].content == "hello"
    assert chain[2].content == "world"


def test_context_load_preserves_compression_state(tmp_path: Path):
    ctx = AgentContext()
    ctx.append("user", "original long content")
    n = ctx.tip
    n.compressed_input = "summary"
    n.is_node_compressed = True

    save_path = tmp_path / "ctx.json"
    ctx.save(save_path)

    ctx2 = AgentContext.load(save_path)
    tip = ctx2.tip
    assert tip.is_node_compressed is True
    assert tip.active_content() == "summary"
    assert tip.original_content() == "original long content"


# ---------------------------------------------------------------------------
# AgentContext: summary display
# ---------------------------------------------------------------------------

def test_context_summary_runs_without_error():
    ctx = AgentContext()
    ctx.append("system", "You are helpful.")
    ctx.append("user", "Do something.")
    ctx.append("assistant", "Done.")
    summary = ctx.summary()
    assert "AgentContext" in summary
    assert "turns=3" in summary
