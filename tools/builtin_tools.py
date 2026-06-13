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

import inspect
import json
import logging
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

SKILL_RUN_TOOL = {
    "type": "function",
    "function": {
        "name": "skill_run",
        "description": (
            "Execute a registered code skill and return its concrete output. "
            "Use this after read_skill/skill_create when you need to actually run "
            "the skill's script and capture stdout/stderr."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "Registered skill name to execute.",
                },
                "inputs": {
                    "type": "object",
                    "description": (
                        "Input values for the skill as a JSON object. Keys should "
                        "match the skill's declared input names where possible."
                    ),
                    "default": {},
                },
                "allow_network": {
                    "type": "boolean",
                    "description": (
                        "Whether this execution needs outbound network access. "
                        "Default false for safer sandboxing."
                    ),
                    "default": False,
                },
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
                    "description": (
                        "Kebab-case identifier for the new skill. "
                        "MUST be a generic, reusable capability name (e.g. "
                        "'run-python-snippet', 'parse-csv-data', 'call-rest-api') "
                        "— NOT a task-specific name like 'generate_fibonacci_list'. "
                        "The skill must be useful for any similar future task, not "
                        "just the current one."
                    ),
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
                "needs_network": {
                    "type": "boolean",
                    "description": (
                        "Whether the skill needs outbound internet access during "
                        "test execution (e.g. downloading files, calling external APIs). "
                        "Set to true only when the skill must reach the internet to pass its tests."
                    ),
                },
                "workflow": {
                    "type": "string",
                    "description": (
                        "Step-by-step workflow the skill should follow at runtime."
                    ),
                },
            },
            "required": ["name"],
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
    SKILL_RUN_TOOL,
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
            # Strip any hallucinated kwargs the LLM invented that the handler
            # doesn't accept, to prevent TypeError crashes.
            try:
                sig = inspect.signature(handler)
                valid_params = set(sig.parameters)
                has_var_keyword = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                if not has_var_keyword:
                    arguments = {k: v for k, v in arguments.items() if k in valid_params}
            except (ValueError, TypeError):
                pass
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


def _stub_skill_run(**kwargs) -> str:
    return (
        "skill_run is not yet fully implemented. "
        f"Received request: {json.dumps(kwargs)}"
    )


# ---------------------------------------------------------------------------
# Real web_search via Tavily API
# ---------------------------------------------------------------------------

def _real_web_search(query: str, num_results: int = 5) -> str:
    """
    Search the web using the Tavily API.

    Requires TAVILY_API_KEY to be set in the environment.
    Returns a Markdown-formatted list of results, or an error message
    the agent can observe and act on.
    """
    from config import TAVILY_API_KEY

    if not TAVILY_API_KEY:
        return (
            "web_search error: TAVILY_API_KEY is not set. "
            "Export TAVILY_API_KEY=<your-key> and retry."
        )

    try:
        from tavily import TavilyClient
    except ImportError:
        return (
            "web_search error: tavily-python is not installed. "
            "Run: pip install tavily-python"
        )

    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(
            query=query,
            max_results=num_results,
            search_depth="basic",
        )
    except Exception as exc:
        logger.warning("web_search Tavily error: %s", exc)
        return f"web_search error: {exc}"

    raw_results = response.get("results", [])
    if not raw_results:
        return f"web_search: no results found for query {query!r}."

    lines = []
    for r in raw_results[:num_results]:
        title = r.get("title", "(no title)")
        url = r.get("url", "")
        snippet = r.get("content", "").strip()
        lines.append(f"- **{title}**\n  {url}\n  {snippet}")

    return f"## Search results for: {query}\n\n" + "\n\n".join(lines)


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
    dispatcher.register("skill_run", _stub_skill_run)
    dispatcher.register("web_search", _real_web_search)
    dispatcher.register("append_memory", _stub_append_memory)
    return dispatcher
