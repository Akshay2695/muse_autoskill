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
Uses tiktoken (cl100k_base encoding — matches gpt-4/gpt-4o/gpt-3.5-turbo).
Falls back to the len//4 heuristic when tiktoken is not installed.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
import time
from dataclasses import dataclass
from typing import Optional

import openai

try:
    import tiktoken as _tiktoken
    _TIKTOKEN_ENC = _tiktoken.get_encoding("cl100k_base")
    _HAS_TIKTOKEN = True
except Exception:  # not installed or encoding unavailable
    _TIKTOKEN_ENC = None  # type: ignore[assignment]
    _HAS_TIKTOKEN = False

from config import (
    EXEC_CODE_TIMEOUT_SECONDS,
    MAX_AGENT_TURNS,
    MAX_TOKENS,
    MODEL_TIMEOUT_SECONDS,
    OPENAI_MODEL,
    TOOL_TEXT_LIMIT,
    VERIFY_COMPLETION_TURN_THRESHOLD,
    build_openai_client,
    resolve_model,
)
from agent.compressor import ContextCompressor
from agent.context import AgentContext, ToolCall
from memory.memory_manager import MemoryManager
from sandbox.sandbox import create_sandbox
from skills.skill_bank import SkillBank
from tools.builtin_tools import ALL_TOOLS, ToolDispatcher, build_default_dispatcher

logger = logging.getLogger(__name__)

MAX_SKILL_CREATES_PER_TASK = 3
SEMANTIC_REUSE_THRESHOLD = 0.60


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

## Core principle
You have NO built-in ability to execute code, access the internet, read files,
or interact with the world. Every concrete action MUST go through a skill.

## Workflow
1. Check the skill catalog. If a suitable skill exists, use it.
2. If no skill exists for a required action, call skill_create to build one.
3. Execute the skill and observe its output.
4. Only call final_answer once every required action has been executed and
   you can report a concrete result (file path, extracted text, computed value,
   confirmation of action). Do NOT call final_answer with advice, links, or
   instructions for the user to complete the task themselves.

## Skill creation rules
- **Name skills by capability, not by task instance.**
  Use broad, reusable names like `run-python-snippet`, `compute-sequence`,
  `parse-csv-data`, `call-rest-api` — NOT `generate_fibonacci_list` or
  `fetch_todays_weather_for_london`. The same skill must work for any
  similar input by accepting parameters.
- Before calling skill_create, check whether any existing skill in the
  catalog covers the capability (even partially). Prefer reuse over creation.
- A skill that needs to run arbitrary Python code should be named
  `run-python-snippet` or similar and accept the code as a parameter.

## Other tools
- read_skill: load a skill's full interface before invoking it.
- skill_run: execute a registered code skill and capture concrete stdout/stderr.
- web_search: search the web for information.
- append_memory: record lessons that should persist across tasks.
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
# Token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Return the token count for *text* using tiktoken when available.

    Uses cl100k_base (the encoding for gpt-4 / gpt-4o / gpt-3.5-turbo).
    Falls back to the len//4 heuristic when tiktoken is not installed so the
    system degrades gracefully rather than hard-crashing.
    """
    if not text:
        return 1
    if _HAS_TIKTOKEN:
        return max(1, len(_TIKTOKEN_ENC.encode(text)))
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
        self.model = resolve_model(model or OPENAI_MODEL)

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
        self.dispatcher.register("skill_run", self._handle_skill_run, overwrite=True)

        self._final_answer: Optional[str] = None
        self._total_tokens: int = 0
        self._client: Optional[openai.OpenAI] = None
        # Compressor is wired lazily (needs _llm_summarise which needs the client)
        self._compressor: Optional[ContextCompressor] = None
        # Tracks skill names that have exhausted all creation retries this session
        self._failed_skill_names: set[str] = set()
        # SkillManager and SkillRefiner — injected after init by create_agent()
        self._skill_manager: Optional["SkillManager"] = None
        self._skill_refiner: Optional["SkillRefiner"] = None
        # Current task text — used by the LLM-as-judge for final_answer validation
        self._current_task: str = ""
        # Number of successful/attempted skill_create calls this run
        self._skill_create_calls: int = 0
        # Session-scoped cache: skill name → embedding vector (avoids redundant API calls)
        self._embedding_cache: dict[str, list[float]] = {}
        # Session-scoped judge cache: sha256(answer) → (passed, reason)
        self._judge_cache: dict[str, tuple[bool, str]] = {}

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
        self._failed_skill_names = set()
        self._current_task = task
        self._skill_create_calls = 0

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

            # Implicit termination: plain text with no tool calls after many turns
            # — only trigger this as a last resort after a high turn count so
            # the agent is forced to reason through capability gaps before giving up.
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
        self.ctx.append(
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

            if tc_obj.tool_name == "final_answer" and self._final_answer is not None:
                final_answer_called = True

        return final_answer_called

    # ------------------------------------------------------------------
    # OpenAI API call
    # ------------------------------------------------------------------

    @property
    def _openai_client(self) -> openai.OpenAI:
        """Lazy-initialise ONE shared client on first use and propagate to sub-components."""
        if self._client is None:
            self._client = build_openai_client(timeout=MODEL_TIMEOUT_SECONDS)
            # Share the same client with all LLM-calling sub-components
            for component in (self._skill_creator, self._skill_refiner, self._skill_manager):
                if component is not None and hasattr(component, "set_client"):
                    component.set_client(self._client)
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

    # LLM-as-judge prompt for evaluating whether a final answer is concrete
    _JUDGE_PROMPT = """\
You are evaluating whether an AI agent has produced a CONCRETE final answer.

Original task: {task}

Proposed answer:
{answer}

A CONCRETE answer:
- Contains the actual result (text summary, transcription, computed value, local file path, extracted data)
- Directly fulfils the task without asking the user to do anything further
- Does NOT just provide links/URLs for the user to visit
- Does NOT apologise, say the task cannot be done, or suggest the user use another tool

Reply with exactly one of:
  PASS: <one sentence explaining why this is concrete>
  FAIL: <one sentence explaining what is missing or wrong>

Your verdict:"""

    def _llm_judge_answer(self, task: str, answer: str) -> tuple[bool, str]:
        """Call the LLM to judge whether *answer* is a concrete result for *task*.

        Results are cached by SHA-256(answer) for the session lifetime so that
        repeated ``final_answer`` calls with the same text avoid extra API calls.
        Falls back to True on any LLM error so a judge failure never blocks output.
        """
        import hashlib
        cache_key = hashlib.sha256(answer.encode("utf-8", errors="replace")).hexdigest()
        if cache_key in self._judge_cache:
            cached_passed, cached_reason = self._judge_cache[cache_key]
            logger.debug("LLM judge cache hit (key=%s…) → %s", cache_key[:8], "PASS" if cached_passed else "FAIL")
            return cached_passed, cached_reason

        prompt = self._JUDGE_PROMPT.format(
            task=task.strip()[:800],
            answer=answer.strip()[:2000],
        )
        try:
            verdict = self._llm_summarise(prompt).strip()
            if not verdict:
                logger.warning("LLM judge returned empty verdict — accepting answer as-is.")
                result = (True, "judge returned empty response")
            else:
                first_line = verdict.splitlines()[0].strip().upper()
                passed = first_line.startswith("PASS")
                reason = verdict[5:].strip() if ":" in verdict[:8] else verdict
                logger.info(
                    "LLM judge verdict: %s | reason: %s",
                    "PASS" if passed else "FAIL", reason[:120],
                )
                result = (passed, reason)
        except Exception as exc:
            logger.warning("LLM judge call failed (%s) — accepting answer as-is.", exc)
            result = (True, "judge unavailable")

        self._judge_cache[cache_key] = result
        return result

    def _handle_final_answer(self, answer: str) -> str:
        passed, reason = self._llm_judge_answer(self._current_task, answer)
        if not passed:
            return (
                f"ERROR: final_answer rejected by judge. Reason: {reason}\n"
                "You must execute the task yourself and return a concrete result "
                "(extracted text, file path, computed value). "
                "Call skill_create with needs_code=true/needs_network=true as needed, "
                "then run the skill before calling final_answer again."
            )
        self._final_answer = answer
        return f"Final answer recorded: {answer}"

    def _handle_append_memory(self, note: str) -> str:
        self.memory.append_long_term(note)
        return "Note appended to long-term memory."

    def _handle_skill_run(
        self,
        skill_name: str,
        inputs: Optional[dict] = None,
        allow_network: bool = False,
    ) -> str:
        skill_name = (skill_name or "").strip()
        if not skill_name:
            return "ERROR: skill_run requires a non-empty skill_name."
        pkg = self.skill_bank.get(skill_name)
        if pkg is None:
            return f"ERROR: skill '{skill_name}' is not registered in the skill bank."
        if not pkg.has_scripts:
            return (
                f"ERROR: skill '{skill_name}' is doc-only (no scripts/ directory). "
                "It cannot be executed with skill_run."
            )

        payload = inputs if isinstance(inputs, dict) else {}
        remote_skill_dir = f"/sandbox/inputs/{pkg.name}"
        remote_script = f"{remote_skill_dir}/scripts/main.py"

        with create_sandbox(allow_network=bool(allow_network)) as sandbox:
            self._upload_dir_to_sandbox(sandbox, pkg.path, remote_skill_dir)
            cmd = self._build_skill_run_command(
                remote_script,
                declared_inputs=pkg.frontmatter.inputs,
                inputs=payload,
            )
            run_result = sandbox.run_with_timeout(cmd, timeout=EXEC_CODE_TIMEOUT_SECONDS)

        stdout = (run_result.stdout or "").strip()
        stderr = (run_result.stderr or "").strip()
        if run_result.success:
            self.skill_bank.record_use(skill_name)
            return (
                f"skill_run OK: {skill_name}\n"
                f"exit_code={run_result.exit_code}\n"
                f"stdout:\n{stdout or '(empty)'}"
            )

        return (
            f"ERROR: skill_run failed for '{skill_name}'\n"
            f"exit_code={run_result.exit_code}\n"
            f"timed_out={run_result.timed_out}\n"
            f"stdout:\n{stdout or '(empty)'}\n"
            f"stderr:\n{stderr or '(empty)'}"
        )

    def _handle_skill_create(
        self,
        name: str,
        description: str = "",
        purpose: str = "",
        inputs: Optional[list] = None,
        outputs: Optional[list] = None,
        needs_code: bool = False,
        needs_network: bool = False,
        workflow: str = "",
    ) -> str:
        needs_code = bool(needs_code)
        needs_network = bool(needs_network)
        inputs = inputs or []
        outputs = outputs or []
        description = description or name
        purpose = purpose or description
        name = (name or "").strip()

        if not needs_code and self._request_implies_code_execution(
            name=name,
            description=description,
            purpose=purpose,
            workflow=workflow,
            task=self._current_task,
        ):
            logger.info(
                "Forcing needs_code=True for skill_create('%s') due to executable-code intent.",
                name,
            )
            needs_code = True

        if not name:
            return "ERROR: skill_create requires a non-empty skill name."
        if self._skill_creator is None:
            return (
                "skill_create is not available: no SkillCreator configured. "
                "Use create_agent() to build an agent with full skill creation support."
            )

        canonical = self._infer_canonical_skill_name(
            name=name,
            description=description,
            purpose=purpose,
            workflow=workflow,
            needs_code=needs_code,
            inputs=inputs,
            outputs=outputs,
        )
        if canonical and canonical != name:
            logger.info("Canonicalising requested skill name '%s' -> '%s'", name, canonical)
            name = canonical
            if canonical == "run-python-snippet":
                description = (
                    "Execute arbitrary Python snippets with provided inputs and "
                    "return concrete stdout."
                )
                purpose = "Reusable Python execution capability for code tasks."

        if name in self.skill_bank:
            return (
                f"Skill '{name}' already exists in the skill bank. "
                "Do NOT recreate it. Call read_skill to inspect its workflow and "
                "reuse it for this task."
            )

        capability_text = self._build_capability_text(
            name=name,
            description=description,
            purpose=purpose,
            workflow=workflow,
            inputs=inputs,
            outputs=outputs,
        )
        match = self._find_semantic_skill_match(capability_text, needs_code=needs_code)
        if match is not None:
            matched_name, score = match
            return (
                f"Reuse existing skill '{matched_name}' (semantic similarity={score:.2f}) "
                "instead of creating a new one. Call read_skill to inspect it, then "
                "call skill_run with appropriate inputs."
            )

        if self._skill_create_calls >= MAX_SKILL_CREATES_PER_TASK:
            return (
                "ERROR: skill_create budget exceeded for this task. "
                f"Maximum {MAX_SKILL_CREATES_PER_TASK} creations per run. "
                "Reuse existing skills, decompose the task, or complete with the "
                "skills already available."
            )
        # Reject duplicate attempts for skills that already exhausted retries
        if name in self._failed_skill_names:
            return (
                f"ERROR: skill '{name}' has already exhausted all creation retries this "
                f"session. Do NOT attempt to create another variant with a similar name. "
                f"Decompose the task differently: break it into simpler sub-skills, "
                f"use web_search to find an alternative approach, or reconsider whether "
                f"the task requires a different strategy entirely."
            )
        self._skill_create_calls += 1
        result = self._skill_creator.create(
            name=name,
            description=description,
            purpose=purpose,
            inputs=inputs,
            outputs=outputs,
            needs_code=needs_code,
            needs_network=needs_network,
            workflow=workflow,
        )
        tool_result = result.to_tool_result()
        if result.success:
            # Store embedding for the new skill so future similarity searches are fast
            registered_pkg = self.skill_bank.get(name)
            if registered_pkg is not None:
                try:
                    vec = self._compute_embedding(registered_pkg.description)
                    self.skill_bank.update_meta_embedding(name, vec)
                    self._embedding_cache[name] = vec
                except Exception as emb_exc:
                    logger.debug(
                        "Embedding computation for new skill '%s' failed (non-critical): %s",
                        name, emb_exc,
                    )
            # Auto prune + merge after every successful registration
            if self._skill_manager is not None:
                try:
                    pruned = self._skill_manager.prune()
                    if pruned:
                        logger.info("Auto-pruned %d stale skill(s): %s", len(pruned), pruned)
                    candidates = self._skill_manager.find_merge_candidates()
                    if candidates:
                        top_a, top_b, sim = candidates[0]
                        logger.info(
                            "Auto-merging near-duplicate skills '%s' + '%s' (sim=%.2f)",
                            top_a, top_b, sim,
                        )
                        self._skill_manager.merge(top_a, top_b)
                except Exception as mgr_exc:
                    logger.warning("SkillManager post-create maintenance failed: %s", mgr_exc)
            if needs_code:
                tool_result += (
                    f"\n\n[SYSTEM] Skill '{name}' is now registered. "
                    f"You MUST now call skill_run with skill_name='{name}' "
                    f"and the appropriate inputs to execute it. "
                    f"Do NOT call final_answer until you have run the skill and have a concrete result."
                )
        elif not result.success:
            # Record exhausted skill so the agent cannot retry the same name
            self._failed_skill_names.add(name)
            logger.warning(
                "Skill '%s' failed all retries — added to session block-list.", name
            )
        return tool_result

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

    @staticmethod
    def _build_skill_run_command(
        remote_script: str,
        *,
        declared_inputs: list[str],
        inputs: dict,
    ) -> str:
        base = ["python", remote_script]
        if not inputs:
            return " ".join(shlex.quote(part) for part in base)

        # Prefer positional ordering if declared inputs are fully provided.
        if declared_inputs and all(name in inputs for name in declared_inputs):
            for name in declared_inputs:
                base.append(str(inputs[name]))
            return " ".join(shlex.quote(part) for part in base)

        # Fallback to --key value arguments.
        for key in sorted(inputs.keys()):
            flag = f"--{str(key).replace('_', '-')}"
            value = inputs[key]
            if isinstance(value, bool):
                if value:
                    base.append(flag)
                continue
            if isinstance(value, (dict, list)):
                base.extend([flag, json.dumps(value)])
            else:
                base.extend([flag, str(value)])
        return " ".join(shlex.quote(part) for part in base)

    @staticmethod
    def _upload_dir_to_sandbox(sandbox, local_dir, remote_dir) -> None:
        sandbox.run(f"mkdir -p {remote_dir}")
        for fpath in sorted(local_dir.rglob("*")):
            if fpath.is_dir():
                rel = fpath.relative_to(local_dir)
                sandbox.run(f"mkdir -p {remote_dir}/{rel}")
                continue
            if fpath.name.startswith("."):
                continue
            rel = fpath.relative_to(local_dir)
            content = fpath.read_bytes()
            try:
                text = content.decode("utf-8")
                sandbox.upload_content(text, remote_name=f"{remote_dir}/{rel}")
            except UnicodeDecodeError:
                import base64
                b64 = base64.b64encode(content).decode()
                sandbox.run(f"echo '{b64}' | base64 -d > {remote_dir}/{rel}")

    @staticmethod
    def _build_capability_text(
        *,
        name: str,
        description: str,
        purpose: str,
        workflow: str,
        inputs: list,
        outputs: list,
    ) -> str:
        return " ".join(
            [
                name or "",
                description or "",
                purpose or "",
                workflow or "",
                " ".join(str(x) for x in inputs),
                " ".join(str(x) for x in outputs),
            ]
        ).strip()

    def _find_semantic_skill_match(
        self,
        capability_text: str,
        *,
        needs_code: bool,
    ) -> Optional[tuple[str, float]]:
        """Return (skill_name, score) for the best-matching existing skill.

        Tries OpenAI text-embedding-3-small first; falls back to bag-of-words
        cosine when the embeddings API is unavailable or raises.
        """
        if not capability_text.strip():
            return None

        # --- Embedding path ---
        try:
            query_vec = self._compute_embedding(capability_text)
            best_name, best_score = self._find_by_embedding(query_vec, needs_code=needs_code)
            if best_name is not None and best_score >= SEMANTIC_REUSE_THRESHOLD:
                return best_name, best_score
            return None
        except Exception as exc:
            logger.warning(
                "Embedding-based skill search failed (%s) — falling back to bag-of-words.", exc
            )

        # --- Bag-of-words fallback ---
        query_tokens = self._tokenise_capability(capability_text)
        if not query_tokens:
            return None
        best_name = None
        best_score = 0.0
        for pkg in self.skill_bank:
            if needs_code and not pkg.has_scripts:
                continue
            candidate_text = f"{pkg.name} {pkg.description}"
            score = self._cosine_token_similarity(
                query_tokens,
                self._tokenise_capability(candidate_text),
            )
            if score > best_score:
                best_score = score
                best_name = pkg.name
        if best_name is None or best_score < SEMANTIC_REUSE_THRESHOLD:
            return None
        return best_name, best_score

    def _find_by_embedding(
        self,
        query_vec: list[float],
        *,
        needs_code: bool,
    ) -> tuple[Optional[str], float]:
        """Return (skill_name, score) for the best embedding-cosine match."""
        from skills.embedding import cosine
        best_name: Optional[str] = None
        best_score = 0.0
        for pkg in self.skill_bank:
            if needs_code and not pkg.has_scripts:
                continue
            skill_vec = self._get_cached_skill_embedding(pkg)
            if skill_vec is None:
                continue
            score = cosine(query_vec, skill_vec)
            if score > best_score:
                best_score = score
                best_name = pkg.name
        return best_name, best_score

    def _get_cached_skill_embedding(self, pkg) -> Optional[list[float]]:
        """Return the embedding for *pkg*, computing and persisting it if absent."""
        name = pkg.name
        if name in self._embedding_cache:
            return self._embedding_cache[name]
        meta = self.skill_bank.get_meta(name)
        if meta is not None and meta.embedding:
            self._embedding_cache[name] = meta.embedding
            return meta.embedding
        # Compute, store for future sessions, and warm the cache.
        try:
            vec = self._compute_embedding(pkg.description)
            self._embedding_cache[name] = vec
            self.skill_bank.update_meta_embedding(name, vec)
            return vec
        except Exception as exc:
            logger.debug(
                "Cannot compute embedding for skill '%s' (%s) — skipped in embedding search.",
                name, exc,
            )
            return None

    def _compute_embedding(self, text: str) -> list[float]:
        """Call the embeddings API via the shared client.

        On Azure, raises immediately when ``AZURE_OPENAI_EMBEDDING_DEPLOYMENT``
        is not set so callers fall back to bag-of-words without a 404 round-trip.
        """
        from config import resolve_embedding_model
        from skills.embedding import embed_text
        model = resolve_embedding_model()
        if not model:
            raise RuntimeError(
                "Embedding deployment not configured. "
                "Set AZURE_OPENAI_EMBEDDING_DEPLOYMENT to your Azure embedding "
                "deployment name to enable semantic similarity search."
            )
        return embed_text(text, self._openai_client, model=model)

    @staticmethod
    def _infer_canonical_skill_name(
        *,
        name: str,
        description: str,
        purpose: str,
        workflow: str,
        needs_code: bool,
        inputs: list,
        outputs: list,
    ) -> Optional[str]:
        if not needs_code:
            return None
        text = " ".join(
            [
                name,
                description,
                purpose,
                workflow,
                " ".join(str(x) for x in inputs),
                " ".join(str(x) for x in outputs),
            ]
        ).lower()

        python_runner_markers = (
            "python snippet",
            "run python",
            "execute python",
            "python script",
            "run script",
            "execute script",
        )
        if any(marker in text for marker in python_runner_markers):
            return "run-python-snippet"

        if "csv" in text and ("parse" in text or "extract" in text):
            return "parse-csv-data"

        if any(k in text for k in ("rest api", "http api", "endpoint", "http request")):
            return "call-rest-api"

        return None

    @staticmethod
    def _tokenise_capability(text: str) -> dict[str, int]:
        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        bag: dict[str, int] = {}
        for tok in tokens:
            bag[tok] = bag.get(tok, 0) + 1
        return bag

    @staticmethod
    def _request_implies_code_execution(
        *,
        name: str,
        description: str,
        purpose: str,
        workflow: str,
        task: str,
    ) -> bool:
        text = " ".join([name, description, purpose, workflow, task]).lower()
        markers = (
            "python",
            "script",
            "run code",
            "execute code",
            "execute the script",
            "write and run",
            "program",
            "fibonacci",
        )
        return any(m in text for m in markers)

    @staticmethod
    def _cosine_token_similarity(a: dict[str, int], b: dict[str, int]) -> float:
        if not a or not b:
            return 0.0
        vocab = set(a) | set(b)
        dot = sum(a.get(t, 0) * b.get(t, 0) for t in vocab)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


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
    from skills.skill_refiner import SkillRefiner
    from skills.skill_manager import SkillManager

    bank = SkillBank(bank_dir=bank_dir)
    bootstrap_builtin_skills(bank)

    from memory.memory_manager import MemoryManager

    evaluator = SkillEvaluator(bank)
    creator = SkillCreator(bank, evaluator)
    refiner = SkillRefiner(bank, evaluator)
    manager = SkillManager(bank)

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
    # Sub-components receive the shared client lazily via _openai_client property on first LLM call
    agent._skill_creator = creator
    agent._skill_refiner = refiner
    agent._skill_manager = manager
    # Wire real embeddings into SkillManager so find_merge_candidates uses cosine on vectors
    manager._embed_fn = agent._compute_embedding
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
    from skills.skill_refiner import SkillRefiner
    from skills.skill_manager import SkillManager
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
    refiner = SkillRefiner(bank, evaluator)
    manager = SkillManager(bank)
    memory = MemoryManager(skill_bank=bank)

    agent = MUSEAgent(
        skill_bank=bank,
        session_id=ctx.session_id,
        memory_manager=memory,
    )
    agent.ctx = ctx  # replace freshly-created ctx with the loaded one
    # Sub-components receive the shared client lazily via _openai_client property on first LLM call
    agent._skill_creator = creator
    agent._skill_refiner = refiner
    agent._skill_manager = manager
    logger.info("Session resumed: %s (%d turns)", session_id, ctx.turn_count)
    return agent
