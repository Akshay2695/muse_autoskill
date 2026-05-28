"""
Context compression for MUSE-Autoskill.

The paper (§3.4) defines two compression levels triggered when the active
chain exceeds token budgets:

  Level-1 (per-node)
    A single node whose token_estimate exceeds NODE_COMPRESS_TOKEN_THRESHOLD
    is summarised in place: the LLM produces a shorter version and the result
    is stored in node.compressed_input.  The original content is preserved in
    node.content for full_history traversal.

  Level-2 (whole-context)
    When the total active-chain token count exceeds COMPRESS_TOKEN_THRESHOLD,
    a contiguous window of middle turns is collapsed into a single summary
    ConversationNode (role="assistant", is_summary=True).  The first
    COMPRESS_KEEP_FIRST_TURNS and last COMPRESS_KEEP_LAST_TURNS nodes are
    always kept verbatim.

Both levels call the same LLM client used by the agent (passed in), so no
extra API credentials are needed.

Public API
----------
  ContextCompressor(llm_fn, ctx)
  compressor.maybe_compress()   → called after every agent turn
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from agent.context import AgentContext, ConversationNode
from config import (
    COMPRESS_KEEP_FIRST_TURNS,
    COMPRESS_KEEP_LAST_TURNS,
    COMPRESS_TOKEN_THRESHOLD,
    NODE_COMPRESS_TOKEN_THRESHOLD,
)

logger = logging.getLogger(__name__)

# Type alias for the LLM callable: text → summary text
LLMSummariseFn = Callable[[str], str]


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_L1_PROMPT = """\
Summarise the following conversation turn concisely, preserving all key facts,
tool call results, and decisions. Remove repetition and verbose phrasing.
Return only the summary text, no preamble.

--- TURN ---
{content}
--- END ---
"""

_L2_PROMPT = """\
Summarise the following conversation history segment concisely.
Preserve every important fact, tool result, decision, and intermediate conclusion.
Format as a short bulleted list (Markdown).
Return only the summary, no preamble.

--- HISTORY SEGMENT ---
{segment}
--- END ---
"""


# ---------------------------------------------------------------------------
# ContextCompressor
# ---------------------------------------------------------------------------

class ContextCompressor:
    """
    Checks token budgets and applies Level-1 / Level-2 compression as needed.

    Parameters
    ----------
    llm_fn : callable(prompt: str) -> str
        Function that calls the LLM and returns the response text.
        Typically a thin wrapper around openai chat.completions.create.
    ctx    : AgentContext to compress in-place
    """

    def __init__(self, llm_fn: LLMSummariseFn, ctx: AgentContext):
        self.llm_fn = llm_fn
        self.ctx = ctx
        self._l1_compressions: int = 0
        self._l2_compressions: int = 0

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def maybe_compress(self) -> bool:
        """
        Check thresholds and compress if needed.

        Returns True if any compression was performed.
        """
        compressed = False

        # Level-1: per-node
        for node in self.ctx.active_chain():
            if (
                not node.is_node_compressed
                and not node.is_summary
                and node.token_estimate >= NODE_COMPRESS_TOKEN_THRESHOLD
            ):
                self._compress_node_l1(node)
                compressed = True

        # Level-2: whole-context (re-check after L1 in case it helped)
        if self.ctx.active_chain_tokens() > COMPRESS_TOKEN_THRESHOLD:
            self._compress_context_l2()
            compressed = True

        return compressed

    # ------------------------------------------------------------------
    # Level-1: single-node in-place summarisation
    # ------------------------------------------------------------------

    def _compress_node_l1(self, node: ConversationNode) -> None:
        logger.info(
            "L1 compress node %s (role=%s, tokens≈%d)",
            node.node_id[:8], node.role, node.token_estimate,
        )
        prompt = _L1_PROMPT.format(content=node.content)
        try:
            summary = self.llm_fn(prompt).strip()
        except Exception as exc:
            logger.warning("L1 compression LLM call failed: %s", exc)
            return

        node.compressed_input = summary
        node.is_node_compressed = True
        # Update the token estimate to the compressed size
        node.token_estimate = max(1, len(summary) // 4)
        self._l1_compressions += 1
        logger.info(
            "L1 compressed node %s: %d → %d chars",
            node.node_id[:8], len(node.content), len(summary),
        )

    # ------------------------------------------------------------------
    # Level-2: window-based context collapse
    # ------------------------------------------------------------------

    def _compress_context_l2(self) -> None:
        chain = self.ctx.active_chain()
        n = len(chain)

        keep_first = min(COMPRESS_KEEP_FIRST_TURNS, n)
        keep_last = min(COMPRESS_KEEP_LAST_TURNS, n)

        # Nothing to compress if the protected window covers everything
        if keep_first + keep_last >= n:
            logger.debug("L2 skip: protected window covers entire chain (%d nodes)", n)
            return

        # The middle window is what we collapse
        middle = chain[keep_first : n - keep_last]
        if not middle:
            return

        logger.info(
            "L2 compress: collapsing %d middle nodes (chain=%d, keep_first=%d, keep_last=%d)",
            len(middle), n, keep_first, keep_last,
        )

        segment = self._render_segment(middle)
        try:
            summary_text = self.llm_fn(_L2_PROMPT.format(segment=segment)).strip()
        except Exception as exc:
            logger.warning("L2 compression LLM call failed: %s", exc)
            return

        # Build a summary node that sits between the kept-first and kept-last
        first_kept_node = chain[keep_first - 1] if keep_first > 0 else None
        last_kept_node = chain[n - keep_last] if keep_last > 0 else None

        summary_node = ConversationNode(
            role="assistant",
            content=summary_text,
            is_summary=True,
            token_estimate=max(1, len(summary_text) // 4),
            parent_id=first_kept_node.node_id if first_kept_node else None,
        )
        self.ctx._nodes[summary_node.node_id] = summary_node

        # Re-wire the first of the kept-last nodes to point at the summary
        if last_kept_node is not None:
            last_kept_node.parent_id = summary_node.node_id

        self._l2_compressions += 1
        logger.info(
            "L2 compressed %d nodes → summary node %s (%d chars)",
            len(middle), summary_node.node_id[:8], len(summary_text),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _render_segment(nodes: list[ConversationNode]) -> str:
        """Render a list of nodes as a plain-text segment for the L2 prompt."""
        lines = []
        for node in nodes:
            content = node.active_content()
            lines.append(f"[{node.role.upper()}]: {content}")
            for tc in node.tool_calls:
                lines.append(
                    f"  → tool_call {tc.tool_name}({tc.arguments}) "
                    f"= {tc.result or '(pending)'}"
                )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def stats(self) -> dict:
        return {
            "l1_compressions": self._l1_compressions,
            "l2_compressions": self._l2_compressions,
        }
