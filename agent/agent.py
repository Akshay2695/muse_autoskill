"""
MUSE-Autoskill Agent: the core ReAct loop.

Architecture (paper §3.1)
-------------------------
The agent operates in an iterative Plan → Action → Observe cycle.

  Planning   : The model receives the task + skill catalog + memory in its
               system prompt and decides what to do next.
  Action     : The model emits a tool_call (or plain text if done).
               The dispatcher executes the tool and returns a result string.
  Observation: The result is appended to the context and the loop repeats.

The loop terminates when:
  - The model calls final_answer (normal completion).
  - MAX_AGENT_TURNS is reached (hard limit).
  - The model returns a plain text response with no tool calls after
    VERIFY_COMPLETION_TURN_THRESHOLD turns (treated as implicit answer).

OpenAI integration
------------------
We use the openai Python SDK's chat.completions.create endpoint with the
`tools` parameter.  All tool-call dispatching is handled by ToolDispatcher.

Token estimation
----------------
We use a simple heuristic (len(text) // 4) for token counting; this is
replaced in Phase 6 when the tiktoken-based estimator is added.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import openai

from config import (
    MAX_AGENT_TURNS,
    MAX_TOKENS,
    MODEL_TIMEOUT_SECONDS,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    TOOL_TEXT_LIMIT,
    VERIFY_COMPLETION_TURN_THRESHOLD,
)
from agent.compressor import ContextCompressor
from agent.context import AgentContext, ToolCall
from memory.memory_manager import MemoryManager
from skills.skill_bank import SkillBank
from tools.builtin_tools import ALL_TOOLS, ToolDispatcher, build_default_dispatcher

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session result
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    """Outcome of a single agent run."""

    final_answer: Optional[str] = None
    success: bool = False
    turn_count: int = 0
    termination_reason: str = "unknown"
    session_id: str = ""
    total_tokens_used: int = 0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """\
You are MUSE-Autoskill, a self-evolving agent that solves tasks by creating,
reusing, and refining reusable skills.

## Available skills
{skill_catalog}

## Long-term memory
{long_term_memory}

## Instructions
- Always check the skill catalog before writing new code.
- Use read_skill to load a skill's full interface before invoking it.
- Use skill_create when no suitable skill exists.
- Use final_answer when the task is complete.
- Use append_memory to record lessons that should persist across tasks.
- Think step by step. Prefer reusing existing skills over ad-hoc reasoning.
"""


def build_system_prompt(
    skill_bank: SkillBank,
    long_term_memory: str = "",
    memory_manager: Optional[MemoryManager] = None,
) -> str:
    catalog_md = skill_bank.catalog_markdown()
    if memory_manager is not None:
        ltm_text = memory_manager.read_long_term().strip()
    else:
        ltm_text = long_term_memory.strip()
    return SYSTEM_PROMPT_TEMPLATE.format(
        skill_catalog=catalog_md or "_No skills registered yet._",
        long_term_memory=ltm_text or "_No long-term memory yet._",
    )


# ---------------------------------------------------------------------------
# Token estimation (heuristic — replaced by tiktoken in Phase 6)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class MUSEAgent:
    """
    The MUSE-Autoskill ReAct agent.

    Parameters
    ----------
    skill_bank   : SkillBank instance (loaded before construction)
    dispatcher   : ToolDispatcher with all tool handlers wired in
    model        : OpenAI model name (overrides config)
    long_term_memory_text : pre-loaded long-term memory content
    session_id   : optional — pass an existing id for resume (Phase 8)
    """

    def __init__(
        self,
        skill_bank: SkillBank,
        dispatcher: Optional[ToolDispatcher] = None,
        *,
        model: Optional[str] = None,
        long_term_memory_text: str = "",
        session_id: Optional[str] = None,
        memory_manager: Optional[MemoryManager] = None,
    ):
        self.skill_bank = skill_bank
        self.model = model or OPENAI_MODEL

        # Memory: use injected MemoryManager if provided, else create a
        # transient one seeded with any pre-loaded long_term_memory_text.
        if memory_manager is not None:
            self.memory = memory_manager
        else:
            self.memory = MemoryManager(skill_bank=skill_bank)
            if long_term_memory_text.strip():
                # Seed from legacy plain-text argument
                for line in long_term_memory_text.splitlines():
                    line = line.strip().lstrip("- ").strip()
                    if line:
                        self.memory.append_long_term(line)

        self.ctx = AgentContext(session_id=session_id)
        self.dispatcher = dispatcher or build_default_dispatcher()
        self._skill_creator: Optional["SkillCreator"] = None  # injected after init

        # Wire the read_skill and final_answer handlers that need live references
        self.dispatcher.register("read_skill", self._handle_read_skill, overwrite=True)
        self.dispatcher.register("final_answer", self._handle_final_answer, overwrite=True)
        self.dispatcher.register("append_memory", self._handle_append_memory, overwrite=True)
        self.dispatcher.register("skill_create", self._handle_skill_create, overwrite=True)

        self._final_answer: Optional[str] = None
        self._total_tokens: int = 0
        self._client: Optional[openai.OpenAI] = None
        # Compressor is wired lazily (needs _llm_summarise which needs the client)
        self._compressor: Optional[ContextCompressor] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        """
        Run the agent on *task* and return an AgentResult.

        This is the main entry point.  It appends the user message, then
        drives the Plan → Action → Observe loop until termination.
        """
        logger.info("Agent starting task: %s", task[:120])
        self._final_answer = None

        # Build system prompt and inject it as the first message
        system_prompt = build_system_prompt(
            self.skill_bank, memory_manager=self.memory
        )
        self.ctx.append(
            "system",
            system_prompt,
            token_estimate=estimate_tokens(system_prompt),
        )
        self.ctx.append(
            "user",
            task,
            token_estimate=estimate_tokens(task),
        )

        termination_reason = "max_turns_reached"
        error: Optional[str] = None

        for turn in range(MAX_AGENT_TURNS):
            logger.debug("Turn %d / %d", turn + 1, MAX_AGENT_TURNS)
            # Run context compression before calling the model
            self._get_compressor().maybe_compress()
            try:
                stop = self._step()
            except Exception as exc:
                logger.exception("Agent step %d raised an exception", turn + 1)
                error = str(exc)
                termination_reason = "exception"
                break

            if stop:
                termination_reason = "final_answer"
                break

            # Implicit termination: plain text after enough turns
            tip = self.ctx.tip
            if (
                tip is not None
                and tip.role == "assistant"
                and not tip.tool_calls
                and self.ctx.turn_count >= VERIFY_COMPLETION_TURN_THRESHOLD
            ):
                self._final_answer = tip.content
                termination_reason = "implicit_final_answer"
                break

        success = self._final_answer is not None
        logger.info(
            "Agent finished: success=%s reason=%s turns=%d",
            success,
            termination_reason,
            self.ctx.turn_count,
        )

        return AgentResult(
            final_answer=self._final_answer,
            success=success,
            turn_count=self.ctx.turn_count,
            termination_reason=termination_reason,
            session_id=self.ctx.session_id,
            total_tokens_used=self._total_tokens,
            error=error,
        )

    # ------------------------------------------------------------------
    # Single ReAct step
    # ------------------------------------------------------------------

    def _step(self) -> bool:
        """
        Execute one Plan → Action → Observe cycle.

        Returns True if the agent called final_answer (loop should stop).
        """
        messages = self.ctx.to_openai_messages()
        response = self._call_model(messages)

        choice = response.choices[0]
        msg = choice.message

        # Track token usage
        if response.usage:
            self._total_tokens += response.usage.total_tokens

        # Build ToolCall objects if the model issued tool calls
        tool_calls_parsed: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {"_raw": tc.function.arguments}
                tool_calls_parsed.append(
                    ToolCall(
                        tool_call_id=tc.id,
                        tool_name=tc.function.name,
                        arguments=args,
                    )
                )

        # Append the assistant node
        assistant_content = msg.content or ""
        assistant_node = self.ctx.append(
            "assistant",
            assistant_content,
            tool_calls=tool_calls_parsed,
            token_estimate=estimate_tokens(assistant_content),
        )

        if not tool_calls_parsed:
            # Plain text response — no tools called
            return False

        # Execute each tool call and record results
        final_answer_called = False
        for tc_obj in tool_calls_parsed:
            logger.debug("Dispatching tool: %s(%s)", tc_obj.tool_name, tc_obj.arguments)
            result = self.dispatcher.dispatch(tc_obj.tool_name, tc_obj.arguments)
            result = self._truncate_tool_output(result)

            # Store result on the ToolCall object for serialisation
            tc_obj.result = result
            tc_obj.token_usage = estimate_tokens(result)

            # Append tool result as a context node
            self.ctx.append(
                "tool",
                result,
                token_estimate=estimate_tokens(result),
            )

            if tc_obj.tool_name == "final_answer":
                final_answer_called = True

        return final_answer_called

    # ------------------------------------------------------------------
    # OpenAI API call
    # ------------------------------------------------------------------

    @property
    def _openai_client(self) -> openai.OpenAI:
        """Lazy-initialise the OpenAI client on first use."""
        if self._client is None:
            self._client = openai.OpenAI(
                api_key=OPENAI_API_KEY or None,
                timeout=MODEL_TIMEOUT_SECONDS,
            )
        return self._client

    def _llm_summarise(self, prompt: str) -> str:
        """Thin wrapper used by ContextCompressor to call the model for summaries."""
        response = self._openai_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()

    def _get_compressor(self) -> ContextCompressor:
        """Lazy-initialise the ContextCompressor (shares the same LLM fn)."""
        if self._compressor is None:
            self._compressor = ContextCompressor(
                llm_fn=self._llm_summarise,
                ctx=self.ctx,
            )
        return self._compressor

    def _call_model(self, messages: list[dict]) -> "openai.types.chat.ChatCompletion":
        """Call the OpenAI chat completions API with retry on transient errors."""
        from config import MAX_RETRY

        last_exc: Optional[Exception] = None
        for attempt in range(MAX_RETRY):
            try:
                response = self._openai_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=ALL_TOOLS,
                    tool_choice="auto",
                    max_tokens=MAX_TOKENS,
                )
                return response
            except (openai.RateLimitError, openai.APIStatusError) as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "OpenAI API error (attempt %d/%d): %s — retrying in %ds",
                    attempt + 1,
                    MAX_RETRY,
                    exc,
                    wait,
                )
                time.sleep(wait)
            except openai.APIConnectionError as exc:
                last_exc = exc
                logger.error("OpenAI connection error: %s", exc)
                raise
        raise RuntimeError(
            f"OpenAI API failed after {MAX_RETRY} retries"
        ) from last_exc

    # ------------------------------------------------------------------
    # Built-in tool handlers
    # ------------------------------------------------------------------

    def _handle_read_skill(self, skill_name: str) -> str:
        if skill_name not in self.skill_bank:
            available = ", ".join(self.skill_bank.names())
            return (
                f"Skill '{skill_name}' not found in bank.\n"
                f"Available skills: {available}"
            )
        self.skill_bank.record_use(skill_name)
        body = self.skill_bank.read_skill_body(skill_name)
        memory = self.memory.read_skill_memory(skill_name)
        result = body
        if memory:
            result += f"\n\n---\n## Skill Memory\n{memory}"
        return result

    def _handle_final_answer(self, answer: str) -> str:
        self._final_answer = answer
        return f"Final answer recorded: {answer}"

    def _handle_append_memory(self, note: str) -> str:
        self.memory.append_long_term(note)
        return "Note appended to long-term memory."

    def _handle_skill_create(
        self,
        name: str,
        description: str,
        purpose: str,
        inputs: Optional[list] = None,
        outputs: Optional[list] = None,
        needs_code: bool = False,
        workflow: str = "",
    ) -> str:
        if self._skill_creator is None:
            return (
                "skill_create is not available: no SkillCreator configured. "
                "Use create_agent() to build an agent with full skill creation support."
            )
        result = self._skill_creator.create(
            name=name,
            description=description,
            purpose=purpose,
            inputs=inputs or [],
            outputs=outputs or [],
            needs_code=needs_code,
            workflow=workflow,
        )
        return result.to_tool_result()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _truncate_tool_output(text: str) -> str:
        """Hard cap tool outputs at TOOL_TEXT_LIMIT characters."""
        if len(text) > TOOL_TEXT_LIMIT:
            truncated = text[:TOOL_TEXT_LIMIT]
            return truncated + f"\n[...truncated at {TOOL_TEXT_LIMIT} chars]"
        return text


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def create_agent(
    *,
    bank_dir=None,
    long_term_memory_text: str = "",
    session_id: Optional[str] = None,
) -> MUSEAgent:
    """
    Convenience factory: bootstrap skill bank and return a ready-to-run agent.

    Parameters
    ----------
    bank_dir             : override SKILL_BANK_DIR (useful for tests)
    long_term_memory_text: pre-loaded long-term memory
    session_id           : for cross-session resume (Phase 8)
    """
    from skills.skill_bank import SkillBank
    from skills.bootstrap import bootstrap_builtin_skills
    from skills.skill_evaluator import SkillEvaluator
    from skills.skill_creator import SkillCreator

    bank = SkillBank(bank_dir=bank_dir)
    bootstrap_builtin_skills(bank)

    from memory.memory_manager import MemoryManager

    evaluator = SkillEvaluator(bank)
    creator = SkillCreator(bank, evaluator)

    memory = MemoryManager(skill_bank=bank)
    if long_term_memory_text.strip():
        for line in long_term_memory_text.splitlines():
            line = line.strip().lstrip("- ").strip()
            if line:
                memory.append_long_term(line)

    agent = MUSEAgent(
        skill_bank=bank,
        session_id=session_id,
        memory_manager=memory,
    )
    agent._skill_creator = creator
    return agent


def save_session(agent: MUSEAgent, sessions_dir=None) -> str:
    """
    Persist the agent's context to disk for later resume.

    Returns the path of the saved session file.
    """
    from config import SESSIONS_DIR
    from pathlib import Path

    sdir = Path(sessions_dir or SESSIONS_DIR)
    sdir.mkdir(parents=True, exist_ok=True)
    save_path = sdir / f"{agent.ctx.session_id}.json"
    agent.ctx.save(save_path)
    logger.info("Session saved: %s", save_path)
    return str(save_path)


def resume_agent(
    session_id: str,
    *,
    bank_dir=None,
    sessions_dir=None,
) -> MUSEAgent:
    """
    Load a previously saved session and return a ready-to-continue agent.

    Parameters
    ----------
    session_id   : the session ID string (maps to <sessions_dir>/<id>.json)
    bank_dir     : override SKILL_BANK_DIR
    sessions_dir : override SESSIONS_DIR
    """
    from config import SESSIONS_DIR
    from pathlib import Path
    from agent.context import AgentContext
    from skills.skill_bank import SkillBank
    from skills.bootstrap import bootstrap_builtin_skills
    from skills.skill_evaluator import SkillEvaluator
    from skills.skill_creator import SkillCreator
    from memory.memory_manager import MemoryManager

    sdir = Path(sessions_dir or SESSIONS_DIR)
    save_path = sdir / f"{session_id}.json"
    if not save_path.exists():
        raise FileNotFoundError(
            f"Session file not found: {save_path}. "
            "Check that the session_id is correct and save_session() was called."
        )

    ctx = AgentContext.load(save_path)
    bank = SkillBank(bank_dir=bank_dir)
    bootstrap_builtin_skills(bank)

    evaluator = SkillEvaluator(bank)
    creator = SkillCreator(bank, evaluator)
    memory = MemoryManager(skill_bank=bank)

    agent = MUSEAgent(
        skill_bank=bank,
        session_id=ctx.session_id,
        memory_manager=memory,
    )
    agent.ctx = ctx  # replace freshly-created ctx with the loaded one
    agent._skill_creator = creator
    logger.info("Session resumed: %s (%d turns)", session_id, ctx.turn_count)
    return agent
