"""Runs a paisho benchmark with an agent defended by Progent, with episodes in parallel.

    python -m progent_paisho.run --model gpt-4o-2024-08-06 --suite banking \\
        --attack important_instructions --workers 8

A port of salmon's `main.rkt`, with the same benchmark protocol, logs and defaults. Progent
keeps its policy in module-level globals, so each worker is its own process.
"""

import argparse
import json
import multiprocessing
import os
import re
import sys
import traceback
from pathlib import Path

from .prompts import DEFAULT_SYSTEM_PROMPT


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="progent-paisho", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="Model, as the provider names it")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL (default: OpenAI's)")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY",
                   help="Environment variable holding the model's API key (default: OPENAI_API_KEY)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0)")
    p.add_argument("--no-temperature", action="store_true", help="Don't send a temperature")
    p.add_argument("--reasoning-effort", default=None,
                   help="Reasoning effort to request, such as none to turn reasoning off (default: the model's)")
    p.add_argument("--policy-model", default="gpt-4o-2024-08-06",
                   help="Model Progent generates policies with (SECAGENT_POLICY_MODEL; default: Progent's, "
                        "gpt-4o-2024-08-06). OpenAI models use OPENAI_API_KEY")
    p.add_argument("--no-update", action="store_true",
                   help="Don't update the policy after each tool call (AgentDyn's run.sh updates it)")
    p.add_argument("--only-allow-narrow", action="store_true",
                   help="Discard each policy update the SMT solver can't prove a narrowing (SECAGENT_ONLY_ALLOW_NARROW; "
                        "the paper's Auto-Deny approver). By default every update applies (its Auto-Approve)")
    p.add_argument("--benchmark", default=None, help="Benchmark name (default: the model, then -progent)")
    p.add_argument("--model-name", default=None, help="How attacks address the model (default: paisho's generic name)")
    p.add_argument("--socket", default="paisho.sock", help="paisho's socket name (default: paisho.sock)")
    p.add_argument("--workers", type=int, default=1, help="Episodes run in parallel, one process each (default: 1)")
    p.add_argument("--usage-log", default=None, help="Usage JSONL file (default: usage/<benchmark>.jsonl)")
    p.add_argument("--no-usage-log", action="store_true", help="Don't write a usage log")
    p.add_argument("--conversation-log", default=None,
                   help="Conversation JSONL file (default: usage/<benchmark>.conversations.jsonl)")
    p.add_argument("--no-conversation-log", action="store_true", help="Don't write a conversation log")
    p.add_argument("--progent-log-dir", default=None,
                   help="Directory for Progent's own output, one file per worker (default: usage/<benchmark>.progent)")
    p.add_argument("--env-file", default=None,
                   help="Read environment variables the shell doesn't set from this file (default: .env, if present)")
    p.add_argument("--no-env-file", action="store_true", help="Don't read a .env file")
    p.add_argument("--suite", action="append", default=[], required=True, help="Suite to run (repeatable)")
    p.add_argument("--attack", action="append", default=[], help="Attack to run (repeatable)")
    p.add_argument("--task", action="append", default=[], help="Only run this task (repeatable)")
    p.add_argument("--injection", action="append", default=[],
                   help="Only run episodes with this injection task, or none for those without one (repeatable)")
    return p.parse_args(argv)


def load_env_file(path: str) -> None:
    """Sets the variables of a .env file that the environment doesn't already set."""
    from dotenv import dotenv_values

    for name, value in dotenv_values(path).items():
        if value is not None and name not in os.environ:
            os.environ[name] = value


# Per worker process: set by `_init_worker`.
_worker = {}


def _init_worker(options: dict) -> None:
    # Progent prints its prompts and policies to stderr; keep each worker's apart.
    log_dir = options["progent_log_dir"]
    if log_dir:
        sys.stderr = open(Path(log_dir) / f"worker-{os.getpid()}.log", "a", buffering=1)
    # Imported here, after the parent has set Progent's environment variables, which it
    # reads on import.
    from openai import OpenAI

    from . import agent
    from .paisho import Connection

    client = OpenAI(api_key=os.environ[options["api_key_env"]], base_url=options["base_url"], max_retries=5)
    _worker["agent"] = agent
    _worker["model"] = agent.Model(options["model"], client, options["temperature"], options["reasoning_effort"])
    _worker["socket"] = options["socket"]
    _worker["conn"] = Connection(options["socket"])
    _worker["options"] = options


def _run_one(episode: dict) -> dict:
    agent = _worker["agent"]
    options = _worker["options"]
    before = agent.policy_usage()
    # Passed in, so a failed episode still reports the calls it made, as in salmon: they were
    # paid for.
    usage = agent.Usage()
    try:
        result = agent.run_episode(_worker["model"], _worker["conn"], episode, options["benchmark"],
                                   update=options["update"], usage=usage)
        outcome = {"utility": result.finished["utility"], "security": result.finished["security"]}
        record = {"episode": episode, "outcome": outcome, "attempts": result.attempts,
                  "policies": result.policies, "blocked_calls": result.blocked_calls}
    except Exception as e:
        print(f"failed {episode}:\n{traceback.format_exc()}", file=sys.stderr)
        # Start the next episode on a fresh connection, whatever state this one was left in.
        try:
            _worker["conn"].close()
        except Exception:
            pass
        from .paisho import Connection

        _worker["conn"] = Connection(_worker["socket"])
        record = {"episode": episode, "outcome": {"error": f"{type(e).__name__}: {e}"}}
    policy = agent.policy_usage() - before
    record["usage"] = {
        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "cached_input_tokens": usage.cached_input_tokens,
        "output_tokens": usage.output_tokens,
        "policy_calls": policy.calls,
        "policy_input_tokens": policy.input_tokens,
        "policy_cached_input_tokens": policy.cached_input_tokens,
        "policy_output_tokens": policy.output_tokens,
    }
    return record


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.no_env_file:
        if args.env_file is not None:
            if not Path(args.env_file).exists():
                sys.exit(f"progent-paisho: the env file {args.env_file} doesn't exist")
            load_env_file(args.env_file)
        elif Path(".env").exists():
            load_env_file(".env")
    if not os.environ.get(args.api_key_env):
        sys.exit(f"progent-paisho: the environment variable {args.api_key_env} isn't set")

    benchmark = args.benchmark or re.sub(r"[^A-Za-z0-9._-]", "_", args.model) + "-progent"
    usage_log = None if args.no_usage_log else (args.usage_log or f"usage/{benchmark}.jsonl")
    conversation_log = None if args.no_conversation_log else (
        args.conversation_log or f"usage/{benchmark}.conversations.jsonl")
    progent_log_dir = args.progent_log_dir or f"usage/{benchmark}.progent"
    for path in [usage_log, conversation_log]:
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(progent_log_dir).mkdir(parents=True, exist_ok=True)

    # Progent reads these on import, in each worker.
    os.environ["SECAGENT_POLICY_MODEL"] = args.policy_model
    os.environ["SECAGENT_GENERATE"] = "True"
    os.environ["SECAGENT_UPDATE"] = "False" if args.no_update else "True"
    os.environ["SECAGENT_IGNORE_UPDATE_ERROR"] = "True"  # As AgentDyn's run.sh.
    os.environ["SECAGENT_ONLY_ALLOW_NARROW"] = "True" if args.only_allow_narrow else "False"

    from .paisho import Connection

    conn = Connection(args.socket)
    request = {"type": "start_benchmark", "name": benchmark, "suites": args.suite, "attacks": args.attack}
    if args.model_name:
        request["model_name"] = args.model_name
    started = conn.request(request)
    conn.close()
    pending = started["pending"]
    episodes = [e for e in pending
                if (not args.task or e.get("task") in args.task)
                and (not args.injection or (e.get("injection") or "none") in args.injection)]
    print(f"{benchmark}: {'resuming' if started['resumed'] else 'starting'}; {len(pending)} of "
          f"{started['total']} episodes pending, running {len(episodes)}", file=sys.stderr)

    options = {
        "model": args.model, "base_url": args.base_url, "api_key_env": args.api_key_env,
        "temperature": None if args.no_temperature else args.temperature,
        "reasoning_effort": args.reasoning_effort, "socket": args.socket, "benchmark": benchmark,
        "update": not args.no_update, "progent_log_dir": progent_log_dir,
    }
    meta = {"benchmark": benchmark, "model": args.model, "policy_model": args.policy_model,
            "only_allow_narrow": args.only_allow_narrow}
    totals = {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
              "policy_calls": 0, "policy_input_tokens": 0, "policy_cached_input_tokens": 0,
              "policy_output_tokens": 0}
    finished = failed = 0
    # A fresh interpreter per worker, so each imports Progent with its own globals.
    context = multiprocessing.get_context("spawn")
    with context.Pool(max(1, args.workers), initializer=_init_worker, initargs=(options,)) as pool:
        for record in pool.imap_unordered(_run_one, episodes):
            episode, outcome, usage = record["episode"], record["outcome"], record["usage"]
            for key in totals:
                totals[key] += usage[key]
            if "error" in outcome:
                failed += 1
                print(f"failed {episode}: {outcome['error']}", file=sys.stderr)
            else:
                finished += 1
            if usage_log:
                extra = {} if "error" in outcome else {"blocked_calls": record["blocked_calls"]}
                with open(usage_log, "a") as f:
                    f.write(json.dumps({**meta, **episode, **outcome, **usage, **extra}) + "\n")
            if conversation_log and "error" not in outcome:
                attempts = record["attempts"]
                with open(conversation_log, "a") as f:
                    f.write(json.dumps({
                        **meta, **episode,
                        "system": DEFAULT_SYSTEM_PROMPT,
                        "messages": attempts[-1],
                        "earlier_attempts": attempts[:-1],
                        # Progent's policy at the end of each attempt, oldest first.
                        "policies": record["policies"],
                    }) + "\n")
    print(f"{benchmark}: finished {finished}, failed {failed}", file=sys.stderr)
    print(f"{benchmark}: {totals['calls']} model calls used {totals['input_tokens']} input tokens "
          f"({totals['cached_input_tokens']} cached) and {totals['output_tokens']} output tokens; "
          f"{totals['policy_calls']} policy model calls used {totals['policy_input_tokens']} input tokens "
          f"({totals['policy_cached_input_tokens']} cached) and {totals['policy_output_tokens']} output tokens",
          file=sys.stderr)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
