"""
Built-in tool definitions in OpenAI function-calling schema.

Each tool is defined as a dict matching the OpenAI `tools` parameter spec.
The corresponding Python handlers live in ToolDispatcher, which the agent
calls after receiving a tool_calls response from the model.

Phase 2 ships stubs for skill_create and web_search.
Their real implementations arrive in Phase 3 (skill_create) and are wired
into the dispatcher then.  The stubs return a clear "not yet implemented"
message so the agent can still run end-to-end in tests.
"""

from __future__ import annotations

import html
import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Any, Callable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# OpenAI tool schema definitions
# ---------------------------------------------------------------------------

READ_SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "read_skill",
        "description": (
            "Load and return the full SKILL.md body for a named skill from the "
            "skill bank. Use this after selecting a skill from the catalog to "
            "understand its interface and workflow before invoking it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "The kebab-case name of the skill to read.",
                }
            },
            "required": ["skill_name"],
        },
    },
}

SKILL_CREATE_TOOL = {
    "type": "function",
    "function": {
        "name": "skill_create",
        "description": (
            "Create a new reusable skill package from a specification. "
            "Use this when no existing skill covers the required capability. "
            "The system will generate SKILL.md, optional scripts, and unit tests, "
            "run the tests, and register the skill only if all tests pass."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Kebab-case identifier for the new skill.",
                },
                "description": {
                    "type": "string",
                    "description": "One-paragraph description of what the skill does.",
                },
                "purpose": {
                    "type": "string",
                    "description": "What problem this skill solves.",
                },
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of input parameter names.",
                },
                "outputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of output value names.",
                },
                "needs_code": {
                    "type": "boolean",
                    "description": (
                        "Whether the skill requires executable scripts. "
                        "False means the skill is doc-only (SKILL.md only)."
                    ),
                },
                "workflow": {
                    "type": "string",
                    "description": (
                        "Step-by-step workflow the skill should follow at runtime."
                    ),
                },
            },
            "required": ["name", "description", "purpose"],
        },
    },
}

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for current information. Returns a list of results "
            "with title, url, and snippet. Use when you need up-to-date facts "
            "not available in the skill bank or training knowledge."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}

APPEND_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "append_memory",
        "description": (
            "Append a persistent note to long-term memory. "
            "Use this to record reusable conclusions, environment quirks, or "
            "lessons learned that should persist across tasks and sessions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "The text to append to long-term memory.",
                }
            },
            "required": ["note"],
        },
    },
}

FINAL_ANSWER_TOOL = {
    "type": "function",
    "function": {
        "name": "final_answer",
        "description": (
            "Submit the final answer for the current task and end the agent loop. "
            "Only call this when you are confident the task is fully complete."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The complete final answer or result.",
                }
            },
            "required": ["answer"],
        },
    },
}

# The full list of tools provided to the model in every API call
ALL_TOOLS: list[dict] = [
    READ_SKILL_TOOL,
    SKILL_CREATE_TOOL,
    WEB_SEARCH_TOOL,
    APPEND_MEMORY_TOOL,
    FINAL_ANSWER_TOOL,
]


# ---------------------------------------------------------------------------
# ToolDispatcher
# ---------------------------------------------------------------------------

class ToolDispatcher:
    """
    Routes model tool-call requests to their Python handler functions.

    Handlers are registered by name.  The agent calls dispatch(tool_name, args)
    after receiving a tool_calls block from the model.

    Phase 2 registers stubs for skill_create and web_search.
    Phases 3+ replace the stubs with real implementations by calling
    register() with the same name (overwrite=True).
    """

    def __init__(self):
        self._handlers: dict[str, Callable[..., Any]] = {}

    def register(
        self,
        name: str,
        handler: Callable[..., Any],
        *,
        overwrite: bool = False,
    ) -> None:
        if name in self._handlers and not overwrite:
            raise ValueError(
                f"Tool '{name}' already registered. Use overwrite=True to replace."
            )
        self._handlers[name] = handler

    def dispatch(self, tool_name: str, arguments: dict) -> str:
        """
        Call the handler for *tool_name* with *arguments*.

        Always returns a string (tool result).  Exceptions are caught and
        returned as error strings so the agent can observe the failure.
        """
        handler = self._handlers.get(tool_name)
        if handler is None:
            return f"ERROR: unknown tool '{tool_name}'"
        try:
            result = handler(**arguments)
            if not isinstance(result, str):
                result = json.dumps(result, ensure_ascii=False, default=str)
            return result
        except Exception as exc:
            logger.exception("Tool '%s' raised an exception", tool_name)
            return f"ERROR: {tool_name} failed — {exc}"

    def registered_names(self) -> list[str]:
        return sorted(self._handlers)


# ---------------------------------------------------------------------------
# Default stub handlers (replaced by real implementations in later phases)
# ---------------------------------------------------------------------------

def _stub_skill_create(**kwargs) -> str:
    return (
        "skill_create is not yet fully implemented (Phase 3). "
        f"Received spec: {json.dumps(kwargs)}"
    )


# ---------------------------------------------------------------------------
# Real web_search via DuckDuckGo HTML (no API key required)
# ---------------------------------------------------------------------------

_DDG_URL = "https://html.duckduckgo.com/html/?q={query}"
_USER_AGENT = "Mozilla/5.0 (compatible; MUSE-Autoskill/1.0)"
_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
    r'.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
    re.DOTALL,
)


def _strip_tags(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def _real_web_search(query: str, num_results: int = 5) -> str:
    """
    Fetch results from DuckDuckGo HTML endpoint.

    Returns a Markdown-formatted list of results.  Falls back to an error
    message on network / parsing failure so the agent can observe it.
    """
    url = _DDG_URL.format(query=urllib.parse.quote_plus(query))
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            body = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.warning("web_search network error: %s", exc)
        return f"web_search error: {exc}"

    results = []
    for m in _RESULT_RE.finditer(body):
        href, title_raw, snippet_raw = m.group(1), m.group(2), m.group(3)
        title = _strip_tags(title_raw)
        snippet = _strip_tags(snippet_raw)
        # DuckDuckGo wraps URLs; unwrap if needed
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        url_clean = parsed.get("uddg", [href])[0]
        results.append(f"- **{title}**\n  {url_clean}\n  {snippet}")
        if len(results) >= num_results:
            break

    if not results:
        return f"web_search: no results found for query {query!r}."

    return f"## Search results for: {query}\n\n" + "\n\n".join(results)


def _stub_append_memory(note: str) -> str:
    return f"append_memory stub — note recorded locally: {note!r}"


def build_default_dispatcher() -> ToolDispatcher:
    """
    Construct a ToolDispatcher pre-loaded with Phase-2 stub handlers.

    The skill_bank and memory handlers are wired in by the agent at startup
    because they need access to live SkillBank / memory objects.
    """
    dispatcher = ToolDispatcher()
    dispatcher.register("skill_create", _stub_skill_create)
    dispatcher.register("web_search", _real_web_search)
    dispatcher.register("append_memory", _stub_append_memory)
    return dispatcher
