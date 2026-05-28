"""
Context management: ConversationNode DAG and AgentContext.

The paper (§3.4) stores conversation history as a DAG of nodes, one per turn.
Each node has:
  - parent_id           : mutable pointer defining the current active chain
  - history_prev/next   : immutable pointers preserving full original ordering

The active chain is the linked list reachable by following parent_id from tip
to root.  Compression rewires parent_id pointers but never mutates
history_prev/history_next, so the full original sequence is always recoverable.

AgentContext is the top-level object the agent carries throughout a session.
It owns the node registry, the tip pointer, short-term memory text, and
session metadata.  It can be serialised to / from ctx_state.json for
cross-session resume (Phase 8).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional


# ---------------------------------------------------------------------------
# ConversationNode
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """A single tool invocation within one agent turn."""
    tool_call_id: str
    tool_name: str
    arguments: dict          # parsed JSON arguments
    result: Optional[str] = None   # raw string result returned by the tool
    token_usage: int = 0           # estimated tokens for this call's output


@dataclass
class ConversationNode:
    """
    One turn in the agent's conversation history.

    Fields
    ------
    node_id          : unique identifier (UUID4 string)
    role             : 'user' | 'assistant' | 'tool' | 'system'
    content          : original raw content of this turn
    tool_calls       : list of ToolCall objects (assistant turns only)
    parent_id        : mutable — defines position in the active chain
    history_prev     : immutable — previous node in original sequence
    history_next     : immutable — next node in original sequence
    compressed_input : set by Level-1 compression; replaces content in reads
    is_node_compressed: True when compressed_input has been set
    is_summary       : True for Level-2 synthetic summary nodes
    token_estimate   : estimated token count for this node's content
    created_at       : ISO-8601 timestamp
    """

    node_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    role: str = "assistant"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    # Chain pointers
    parent_id: Optional[str] = None       # active chain (mutable)
    history_prev: Optional[str] = None    # full history (immutable)
    history_next: Optional[str] = None    # full history (immutable)

    # Compression state
    compressed_input: Optional[str] = None
    is_node_compressed: bool = False
    is_summary: bool = False

    # Metadata
    token_estimate: int = 0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # ------------------------------------------------------------------
    # Content access (returns compressed version when available)
    # ------------------------------------------------------------------

    def active_content(self) -> str:
        """
        Return the content as seen in the active chain.

        If Level-1 compression has been applied (is_node_compressed=True),
        returns the summary instead of the original content.
        """
        if self.is_node_compressed and self.compressed_input is not None:
            return self.compressed_input
        return self.content

    def original_content(self) -> str:
        """Always return the original, uncompressed content."""
        return self.content

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "role": self.role,
            "content": self.content,
            "tool_calls": [
                {
                    "tool_call_id": tc.tool_call_id,
                    "tool_name": tc.tool_name,
                    "arguments": tc.arguments,
                    "result": tc.result,
                    "token_usage": tc.token_usage,
                }
                for tc in self.tool_calls
            ],
            "parent_id": self.parent_id,
            "history_prev": self.history_prev,
            "history_next": self.history_next,
            "compressed_input": self.compressed_input,
            "is_node_compressed": self.is_node_compressed,
            "is_summary": self.is_summary,
            "token_estimate": self.token_estimate,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConversationNode":
        tool_calls = [
            ToolCall(
                tool_call_id=tc["tool_call_id"],
                tool_name=tc["tool_name"],
                arguments=tc["arguments"],
                result=tc.get("result"),
                token_usage=tc.get("token_usage", 0),
            )
            for tc in d.get("tool_calls", [])
        ]
        return cls(
            node_id=d["node_id"],
            role=d["role"],
            content=d["content"],
            tool_calls=tool_calls,
            parent_id=d.get("parent_id"),
            history_prev=d.get("history_prev"),
            history_next=d.get("history_next"),
            compressed_input=d.get("compressed_input"),
            is_node_compressed=d.get("is_node_compressed", False),
            is_summary=d.get("is_summary", False),
            token_estimate=d.get("token_estimate", 0),
            created_at=d.get("created_at", ""),
        )

    def __repr__(self) -> str:
        flag = " [compressed]" if self.is_node_compressed else ""
        flag += " [summary]" if self.is_summary else ""
        preview = self.active_content()[:60].replace("\n", " ")
        return f"ConversationNode({self.role}, {preview!r}{flag})"


# ---------------------------------------------------------------------------
# AgentContext
# ---------------------------------------------------------------------------

class AgentContext:
    """
    Manages the full conversation history and active chain for one session.

    The registry maps node_id → ConversationNode.
    The tip_id always points to the most recently appended node in the
    active chain; None means the context is empty.

    History root is the node with history_prev=None.
    """

    def __init__(self, session_id: Optional[str] = None):
        self.session_id: str = session_id or uuid.uuid4().hex
        self._nodes: dict[str, ConversationNode] = {}
        self._tip_id: Optional[str] = None      # latest node in active chain
        self._history_tip_id: Optional[str] = None  # latest in full history
        self.turn_count: int = 0
        self.created_at: str = datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Appending nodes
    # ------------------------------------------------------------------

    def append(
        self,
        role: str,
        content: str,
        *,
        tool_calls: Optional[list[ToolCall]] = None,
        token_estimate: int = 0,
    ) -> ConversationNode:
        """
        Append a new node to both the active chain and the full history.

        Returns the newly created ConversationNode.
        """
        node = ConversationNode(
            role=role,
            content=content,
            tool_calls=tool_calls or [],
            parent_id=self._tip_id,          # active chain parent
            history_prev=self._history_tip_id,  # full history prev
            token_estimate=token_estimate,
        )

        # Wire history_next on the previous history tip
        if self._history_tip_id is not None:
            self._nodes[self._history_tip_id].history_next = node.node_id

        self._nodes[node.node_id] = node
        self._tip_id = node.node_id
        self._history_tip_id = node.node_id
        self.turn_count += 1
        return node

    # ------------------------------------------------------------------
    # Active chain traversal
    # ------------------------------------------------------------------

    def active_chain(self) -> list[ConversationNode]:
        """
        Return the active chain as an ordered list from root to tip.

        Follows parent_id pointers from the current tip backward to root,
        then reverses for chronological order.
        """
        chain: list[ConversationNode] = []
        current_id = self._tip_id
        while current_id is not None:
            node = self._nodes.get(current_id)
            if node is None:
                break
            chain.append(node)
            current_id = node.parent_id
        chain.reverse()
        return chain

    def active_chain_tokens(self) -> int:
        """Sum of token_estimate across all nodes in the active chain."""
        return sum(n.token_estimate for n in self.active_chain())

    # ------------------------------------------------------------------
    # Full history traversal (immutable, ignores compression rewiring)
    # ------------------------------------------------------------------

    def full_history(self) -> list[ConversationNode]:
        """
        Return the complete original history in chronological order,
        ignoring any active-chain rewiring from compression.

        Walks history_next from the root node.
        """
        # Find root: node with history_prev=None
        root = self._find_history_root()
        if root is None:
            return []

        history: list[ConversationNode] = []
        current: Optional[ConversationNode] = root
        while current is not None:
            if not current.is_summary:   # skip synthetic summary nodes
                history.append(current)
            next_id = current.history_next
            current = self._nodes.get(next_id) if next_id else None
        return history

    def _find_history_root(self) -> Optional[ConversationNode]:
        for node in self._nodes.values():
            if node.history_prev is None:
                return node
        return None

    # ------------------------------------------------------------------
    # OpenAI message list construction
    # ------------------------------------------------------------------

    def to_openai_messages(self) -> list[dict]:
        """
        Convert the active chain to the list[dict] format expected by the
        OpenAI chat completions API.

        For assistant nodes that have tool_calls, the message includes the
        tool_calls field followed by individual tool-result messages.
        """
        messages: list[dict] = []
        for node in self.active_chain():
            if node.role == "tool":
                # Tool result messages are embedded after their assistant turn
                continue
            msg: dict = {"role": node.role, "content": node.active_content()}
            if node.role == "assistant" and node.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tc.tool_name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in node.tool_calls
                ]
                # Append as assistant message first
                messages.append(msg)
                # Then add each tool result as a separate tool message
                for tc in node.tool_calls:
                    if tc.result is not None:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.tool_call_id,
                                "content": tc.result,
                            }
                        )
            else:
                messages.append(msg)
        return messages

    # ------------------------------------------------------------------
    # Node access helpers
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Optional[ConversationNode]:
        return self._nodes.get(node_id)

    @property
    def tip(self) -> Optional[ConversationNode]:
        return self._nodes.get(self._tip_id) if self._tip_id else None

    def __len__(self) -> int:
        """Number of nodes in active chain."""
        return len(self.active_chain())

    def __iter__(self) -> Iterator[ConversationNode]:
        return iter(self.active_chain())

    # ------------------------------------------------------------------
    # Serialisation (for cross-session resume — Phase 8)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "tip_id": self._tip_id,
            "history_tip_id": self._history_tip_id,
            "turn_count": self.turn_count,
            "created_at": self.created_at,
            "nodes": {nid: n.to_dict() for nid, n in self._nodes.items()},
        }

    def save(self, path: Path) -> None:
        """Persist the full context DAG to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AgentContext":
        """Restore an AgentContext from a previously saved JSON file."""
        data = json.loads(path.read_text(encoding="utf-8"))
        ctx = cls(session_id=data["session_id"])
        ctx._tip_id = data["tip_id"]
        ctx._history_tip_id = data["history_tip_id"]
        ctx.turn_count = data.get("turn_count", 0)
        ctx.created_at = data.get("created_at", "")
        ctx._nodes = {
            nid: ConversationNode.from_dict(nd)
            for nid, nd in data["nodes"].items()
        }
        return ctx

    # ------------------------------------------------------------------
    # Debug / display
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"AgentContext session={self.session_id}",
            f"  turns={self.turn_count}  active_chain_len={len(self.active_chain())}",
            f"  total_nodes={len(self._nodes)}",
            f"  active_tokens≈{self.active_chain_tokens()}",
        ]
        for node in self.active_chain():
            flag = " [C]" if node.is_node_compressed else ""
            flag += " [S]" if node.is_summary else ""
            preview = node.active_content()[:50].replace("\n", " ")
            lines.append(f"  [{node.role}]{flag} {preview!r}")
        return "\n".join(lines)
