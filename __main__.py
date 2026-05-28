"""
CLI entrypoint: python -m muse_autoskill "task description" [--resume SESSION_ID]

Usage
-----
  python -m muse_autoskill "What is the capital of France?"
  python -m muse_autoskill "Continue the analysis" --resume abc123
  python -m muse_autoskill "task" --save          # saves session after completion
  python -m muse_autoskill "task" --bank-dir /custom/bank
"""

from __future__ import annotations

import argparse
import logging
import sys


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=level,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="muse_autoskill",
        description="MUSE-Autoskill: a self-evolving LLM agent.",
    )
    parser.add_argument("task", help="The task for the agent to solve.")
    parser.add_argument(
        "--resume",
        metavar="SESSION_ID",
        default=None,
        help="Resume an existing session by its ID.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=False,
        help="Save the session to disk after the run completes.",
    )
    parser.add_argument(
        "--bank-dir",
        default=None,
        metavar="PATH",
        help="Override the skill bank directory.",
    )
    parser.add_argument(
        "--sessions-dir",
        default=None,
        metavar="PATH",
        help="Override the sessions directory.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=False,
        help="Enable debug logging.",
    )
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    from agent.agent import create_agent, resume_agent, save_session

    if args.resume:
        try:
            agent = resume_agent(
                args.resume,
                bank_dir=args.bank_dir,
                sessions_dir=args.sessions_dir,
            )
            print(f"[Resumed session: {args.resume}]")
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        agent = create_agent(bank_dir=args.bank_dir)

    result = agent.run(args.task)

    if args.save:
        path = save_session(agent, sessions_dir=args.sessions_dir)
        print(f"[Session saved: {path}]")

    if result.success:
        print(result.final_answer)
        return 0
    else:
        print(f"Agent did not reach a final answer. Reason: {result.termination_reason}", file=sys.stderr)
        if result.error:
            print(f"Error: {result.error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
