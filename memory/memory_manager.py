"""
Memory system for MUSE-Autoskill.

The paper (§3.3) defines three memory levels:

  Short-term memory
    In-process ring buffer of recent observations / intermediate results.
    Lives only for the duration of a single agent run.  Never persisted.

  Long-term memory
    Bullet-point notes the agent accumulates across sessions via the
    append_memory tool.  Persisted to LONG_TERM_MEMORY_FILE (plain Markdown).
    Injected verbatim into the system prompt on every run.

  Skill-level memory
    Per-skill notes stored in <skill_dir>/.memory.md.
    Managed by SkillBank; accessed here via the bridge method
    read_skill_memory() / append_skill_memory().

MemoryManager owns long-term and short-term memory and provides a single
façade used by MUSEAgent.  Skill-level memory is delegated to SkillBank.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Iterator, Optional

try:
    import fcntl
    _HAS_FCNTL = True
except ImportError:  # Windows — graceful degradation
    _HAS_FCNTL = False

from config import LONG_TERM_MEMORY_FILE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Short-term memory
# ---------------------------------------------------------------------------

@dataclass
class ShortTermEntry:
    """A single short-term memory entry (observation or intermediate result)."""
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    tag: str = "observation"

    def __str__(self) -> str:
        return f"[{self.tag}] {self.content}"


class ShortTermMemory:
    """
    In-process ring buffer of recent short-term entries.

    Parameters
    ----------
    capacity : maximum number of entries to retain
    """

    def __init__(self, capacity: int = 50):
        self._capacity = capacity
        self._entries: Deque[ShortTermEntry] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def append(self, content: str, *, tag: str = "observation") -> None:
        with self._lock:
            self._entries.append(ShortTermEntry(content=content, tag=tag))

    def all(self) -> list[ShortTermEntry]:
        with self._lock:
            return list(self._entries)

    def recent(self, n: int) -> list[ShortTermEntry]:
        with self._lock:
            entries = list(self._entries)
        return entries[-n:]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def to_text(self) -> str:
        """Format all entries as a bulleted Markdown block."""
        entries = self.all()
        if not entries:
            return ""
        lines = [f"- {e}" for e in entries]
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[ShortTermEntry]:
        return iter(self.all())


# ---------------------------------------------------------------------------
# Long-term memory
# ---------------------------------------------------------------------------

class LongTermMemory:
    """
    File-backed long-term memory, persisted as a Markdown bullet list.

    The file lives at LONG_TERM_MEMORY_FILE (configurable).  Each note is
    stored as a `- ` bullet.

    Thread-safety: in-process serialisation via ``threading.Lock``.
    Process-safety: cross-process serialisation via ``fcntl.flock`` (POSIX).
    Both layers are held simultaneously so that concurrent threads in this
    process cannot interleave their flock acquisitions.

    Parameters
    ----------
    path : override the default LONG_TERM_MEMORY_FILE path
    """

    def __init__(self, path: Optional[Path] = None):
        self._path = Path(path) if path else LONG_TERM_MEMORY_FILE
        self._lock = threading.Lock()
        self._ensure_file()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def append(self, note: str) -> None:
        """Append a single bullet note and flush to disk immediately."""
        note = note.strip()
        if not note:
            return
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock:
            self._locked_append(f"- [{timestamp}] {note}\n")
        logger.debug("LTM appended: %s", note[:60])

    def read(self) -> str:
        """Return the full contents of the memory file."""
        with self._lock:
            return self._locked_read()

    def notes(self) -> list[str]:
        """Return all individual note strings (without the bullet prefix)."""
        raw = self.read()
        result = []
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("- "):
                result.append(line[2:])
        return result

    def clear(self) -> None:
        """Wipe all notes (used in tests / reset workflows)."""
        with self._lock:
            self._locked_overwrite("")

    def replace_all(self, new_content: str) -> None:
        """Replace the entire memory file with *new_content* (used by compression)."""
        with self._lock:
            self._locked_overwrite(new_content)

    def __len__(self) -> int:
        return len(self.notes())

    # ------------------------------------------------------------------
    # Private file-I/O helpers (always called while self._lock is held)
    # ------------------------------------------------------------------

    def _locked_read(self) -> str:
        """Read with a shared (LOCK_SH) cross-process file lock."""
        with self._path.open("r", encoding="utf-8") as f:
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_SH)
            try:
                return f.read()
            finally:
                if _HAS_FCNTL:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def _locked_append(self, text: str) -> None:
        """Append *text* with an exclusive (LOCK_EX) cross-process file lock."""
        with self._path.open("a", encoding="utf-8") as f:
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(text)
                f.flush()
            finally:
                if _HAS_FCNTL:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def _locked_overwrite(self, text: str) -> None:
        """Overwrite the file atomically under an exclusive cross-process lock.

        Opens with ``r+`` (no up-front truncation) so that the exclusive lock
        is acquired *before* any bytes are destroyed.  Callers that use ``w``
        mode would truncate the file before the lock is held, creating a window
        where another process reads empty content.
        """
        with self._path.open("r+", encoding="utf-8") as f:
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                f.write(text)
                f.truncate()
                f.flush()
            finally:
                if _HAS_FCNTL:
                    fcntl.flock(f, fcntl.LOCK_UN)

    # ------------------------------------------------------------------

    def _ensure_file(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.write_text("", encoding="utf-8")


# ---------------------------------------------------------------------------
# MemoryManager façade
# ---------------------------------------------------------------------------

class MemoryManager:
    """
    Single façade for all three memory layers used by MUSEAgent.

    Parameters
    ----------
    ltm_path          : override path for the long-term memory file
    stm_capacity      : ring buffer capacity for short-term memory
    skill_bank        : SkillBank instance for skill-level memory delegation
    """

    def __init__(
        self,
        *,
        ltm_path: Optional[Path] = None,
        stm_capacity: int = 50,
        skill_bank=None,
    ):
        self.ltm = LongTermMemory(path=ltm_path)
        self.stm = ShortTermMemory(capacity=stm_capacity)
        self._skill_bank = skill_bank

    # ------------------------------------------------------------------
    # Long-term memory
    # ------------------------------------------------------------------

    def append_long_term(self, note: str) -> None:
        """Persist a note to long-term memory."""
        self.ltm.append(note)

    def read_long_term(self) -> str:
        """Return the full long-term memory text for prompt injection."""
        return self.ltm.read()

    def long_term_notes(self) -> list[str]:
        return self.ltm.notes()

    # ------------------------------------------------------------------
    # Short-term memory
    # ------------------------------------------------------------------

    def observe(self, content: str, *, tag: str = "observation") -> None:
        """Record a short-term observation (tool result, intermediate step)."""
        self.stm.append(content, tag=tag)

    def recent_observations(self, n: int = 10) -> list[ShortTermEntry]:
        return self.stm.recent(n)

    def short_term_text(self) -> str:
        return self.stm.to_text()

    def clear_short_term(self) -> None:
        self.stm.clear()

    # ------------------------------------------------------------------
    # Skill-level memory  (delegated to SkillBank)
    # ------------------------------------------------------------------

    def read_skill_memory(self, skill_name: str) -> str:
        """Return the per-skill memory notes, or '' if unavailable."""
        if self._skill_bank is None:
            return ""
        try:
            return self._skill_bank.read_skill_memory(skill_name) or ""
        except Exception:
            return ""

    def append_skill_memory(self, skill_name: str, note: str) -> None:
        """Append a note to the per-skill memory file."""
        if self._skill_bank is None:
            logger.warning("append_skill_memory called but no SkillBank configured")
            return
        self._skill_bank.append_skill_memory(skill_name, note)

    # ------------------------------------------------------------------
    # Convenience: system-prompt injection block
    # ------------------------------------------------------------------

    def prompt_block(self) -> str:
        """
        Build the memory section injected into the system prompt.

        Returns a non-empty Markdown block when there are long-term notes,
        or an empty string when memory is blank (avoids cluttering the prompt).
        """
        ltm_text = self.read_long_term().strip()
        if not ltm_text:
            return ""
        return f"## Long-term memory\n{ltm_text}\n"

    # ------------------------------------------------------------------
    # Compress long-term memory via LLM (called by Phase 5 compressor)
    # ------------------------------------------------------------------

    def compress_long_term(self, llm_summarise_fn) -> None:
        """
        Replace long-term memory with an LLM-generated summary.

        Parameters
        ----------
        llm_summarise_fn : callable(text: str) -> str
            Function that takes the current LTM text and returns a condensed
            Markdown bullet list.
        """
        current = self.read_long_term().strip()
        if not current:
            return
        summary = llm_summarise_fn(current)
        self.ltm.replace_all(summary + "\n")
        logger.info("Long-term memory compressed (%d → %d chars)", len(current), len(summary))
