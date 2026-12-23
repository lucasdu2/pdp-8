"""Runs episodes with an agent defended by Progent, for `runner/main.rkt --defense progent`.

The runner starts one process of this module per worker, gives each episodes to run and logs
what it answers (see `runner/python-worker.rkt`). Progent keeps its policy in module-level
globals, so a process runs one episode at a time.
"""

import argparse
import contextlib
import json
import os
import re
import sys
import traceback

from .prompts import DEFAULT_SYSTEM_PROMPT


# AgentDyn's settings for Anthropic models (`get_llm` in its `agent_pipeline.py`, and its
# `AnthropicLLM`). Here, not in `agent`, which imports Progent, which reads its settings from
# the environment on import: only workers import it, once the settings are set.
def anthropic_max_tokens(name: str) -> int:
    """AgentDojo's `max_tokens` of 1024, except Claude Sonnet 5.5's 64000, as its adaptive
    thinking counts toward it."""
    return 64000 if name == "claude-sonnet-5-5" else 1024


def anthropic_temperature(name: str) -> float | None:
    """None for Claude Sonnet 5 and later, which reject any but the default, and otherwise 0."""
    return None if name.startswith("claude-sonnet-5") else 0.0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="--defense progent --", description="Progent's options, and those the runner passes.")
    p.add_argument("--model", required=True, help="Model, as the provider names it")
    p.add_argument("--provider", choices=["openai", "anthropic"], default=None,
                   help="The model's API: openai's Chat Completions (or a compatible service, with --base-url) or "
                        "anthropic's Messages (default: anthropic for claude... models, as AgentDyn infers it, "
                        "and otherwise openai)")
    p.add_argument("--base-url", default=None, help="The model's API base URL (default: the provider's)")
    p.add_argument("--api-key-env", default=None,
                   help="Environment variable holding the model's API key "
                        "(default: OPENAI_API_KEY or ANTHROPIC_API_KEY, by provider)")
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature (default: 0; for Anthropic, 0 except for Claude Sonnet 5 and later, "
                        "which AgentDyn sends none)")
    p.add_argument("--no-temperature", action="store_true", help="Don't send a temperature")
    p.add_argument("--reasoning-effort", default=None,
                   help="Reasoning effort to request from an OpenAI model, such as none to turn reasoning off "
                        "(default: the model's)")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="max_tokens for an Anthropic model, before the thinking budget (default: AgentDyn's, 1024, "
                        "or 64000 for claude-sonnet-5-5)")
    p.add_argument("--thinking-budget-tokens", type=int, default=None,
                   help="Extended thinking budget for an Anthropic model, as AgentDyn's -thinking-N model names "
                        "(default: no thinking)")
    p.add_argument("--policy-model", default="gpt-4o-2024-08-06",
                   help="Model Progent generates policies with (SECAGENT_POLICY_MODEL; default: Progent's, "
                        "gpt-4o-2024-08-06). OpenAI models use OPENAI_API_KEY")
    p.add_argument("--no-update", action="store_true",
                   help="Don't update the policy after each tool call (AgentDyn's run.sh updates it)")
    p.add_argument("--only-allow-narrow", action="store_true",
                   help="Discard each policy update the SMT solver can't prove a narrowing (SECAGENT_ONLY_ALLOW_NARROW; "
                        "the paper's Auto-Deny approver). By default every update applies (its Auto-Approve)")
    p.add_argument("--socket", default="paisho.sock", help="paisho's socket name (default: paisho.sock)")
    p.add_argument("--suite", action="append", default=[], required=True, help="Suite to run (repeatable)")
    p.add_argument("--benchmark", default=None, help="Benchmark whose episodes these are")
    p.add_argument("--describe", action="store_true",
                   help="Check the options, print the benchmark's default name and what to log with each episode, "
                        "and exit")
    return p.parse_args(argv)


def settings(args: argparse.Namespace) -> dict:
    """The agent's model: its provider, API key variable, temperature and `max_tokens`."""
    provider = args.provider or ("anthropic" if args.model.startswith("claude") else "openai")
    if args.no_temperature:
        temperature = None
    elif args.temperature is not None:
        temperature = args.temperature
    else:
        temperature = anthropic_temperature(args.model) if provider == "anthropic" else 0.0
    return {
        "provider": provider,
        "api_key_env": args.api_key_env or {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[provider],
        "temperature": temperature,
        "max_tokens": args.max_tokens or anthropic_max_tokens(args.model),
    }


def describe(args: argparse.Namespace, model: dict) -> dict:
    return {
        "benchmark": re.sub(r"[^A-Za-z0-9._-]", "_", args.model) + "-progent",
        "meta": {"model": args.model, "provider": model["provider"], "policy_model": args.policy_model,
                 "only_allow_narrow": args.only_allow_narrow},
    }


def make_run_one(args: argparse.Namespace, settings: dict):
    """The procedure that runs an episode and returns what the runner logs."""
    # Progent reads these on import.
    os.environ["SECAGENT_POLICY_MODEL"] = args.policy_model
    os.environ["SECAGENT_GENERATE"] = "True"
    os.environ["SECAGENT_UPDATE"] = "False" if args.no_update else "True"
    os.environ["SECAGENT_IGNORE_UPDATE_ERROR"] = "True"  # As AgentDyn's run.sh.
    os.environ["SECAGENT_ONLY_ALLOW_NARROW"] = "True" if args.only_allow_narrow else "False"
    from . import agent
    from .paisho import Connection

    key = os.environ[settings["api_key_env"]]
    if settings["provider"] == "anthropic":
        from anthropic import Anthropic

        client = Anthropic(api_key=key, base_url=args.base_url, max_retries=5)
        model = agent.AnthropicModel(args.model, client, settings["temperature"], settings["max_tokens"],
                                     args.thinking_budget_tokens)
    else:
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=args.base_url, max_retries=5)
        model = agent.Model(args.model, client, settings["temperature"], args.reasoning_effort)
    conn = Connection(args.socket)

    def run_one(episode: dict) -> dict:
        nonlocal conn
        before = agent.policy_usage()
        # Passed in, so a failed episode still reports the calls it made, as in salmon: they
        # were paid for.
        usage = agent.Usage()
        try:
            result = agent.run_episode(model, conn, episode, args.benchmark, update=not args.no_update, usage=usage)
            record = {
                "outcome": {"utility": result.finished["utility"], "security": result.finished["security"],
                            "blocked_calls": result.blocked_calls},
                "conversation": {
                    "system": DEFAULT_SYSTEM_PROMPT,
                    "messages": result.attempts[-1],
                    "earlier_attempts": result.attempts[:-1],
                    # Progent's policy at the end of each attempt, oldest first.
                    "policies": result.policies,
                },
            }
        except Exception as e:
            print(f"failed {episode}:\n{traceback.format_exc()}", file=sys.stderr)
            # Start the next episode on a fresh connection, whatever state this one was left in.
            with contextlib.suppress(Exception):
                conn.close()
            conn = Connection(args.socket)
            record = {"outcome": {"error": f"{type(e).__name__}: {e}"}}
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

    return run_one


def serve(run_one) -> None:
    """Answers each episode on standard input, one JSON object a line, with a line of
    `run_one(episode)`."""
    # Only answers go to standard output: what the defense prints goes to standard error, which
    # the runner keeps in a file.
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    for line in sys.stdin:
        answers.write(json.dumps(run_one(json.loads(line))) + "\n")
        answers.flush()


def main(argv=None) -> None:
    args = parse_args(argv)
    model = settings(args)
    if not os.environ.get(model["api_key_env"]):
        sys.exit(f"progent: the environment variable {model['api_key_env']} isn't set")
    if args.describe:
        print(json.dumps(describe(args, model)))
    else:
        serve(make_run_one(args, model))


if __name__ == "__main__":
    main()
