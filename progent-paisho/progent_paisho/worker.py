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

# The LLMs in the config file, and the settings each takes (see the README).
SETTINGS = {
    "agent": ["model", "base_url", "api_key_env", "temperature", "reasoning_effort"],
    "policy": ["model", "base_url", "api_key_env"],
}

# Progent's default (`secagent/tool.py`).
DEFAULT_POLICY_MODEL = "gpt-4o-2024-08-06"


def default_temperature(model: str) -> float | None:
    """The temperature AgentDyn's LLM elements send: 0, except to the models that reject any but
    the default, OpenAI's reasoning models (o1, o3, o4, gpt-5 and gpt-6) and Claude Sonnet 5 and
    later. OpenRouter's names start with a provider (`anthropic/claude-...`)."""
    name = model.lower().split("/", 1)[-1]
    return None if name.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6", "claude-sonnet-5")) else 0.0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, prog="--defense progent --",
                                description="Progent's options, and those the runner passes.")
    p.add_argument("--config", required=True, help="Config file with the agent's and the policy model's settings")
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


def read_config(path: str) -> dict:
    """The config file at `path`: a JSON object with an object of `SETTINGS` for each LLM."""
    try:
        with open(path) as f:
            config = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"progent: can't read the config file {path}: {e}")
    if not isinstance(config, dict) or not all(isinstance(llm, dict) for llm in config.values()):
        sys.exit(f"progent: {path} must be an object with an object for each LLM ({', '.join(SETTINGS)})")
    if unknown := [name for name in config if name not in SETTINGS]:
        sys.exit(f"progent: {path} has unknown LLMs: {', '.join(unknown)} (choose from {', '.join(SETTINGS)})")
    for name, llm in config.items():
        if unknown := [key for key in llm if key not in SETTINGS[name]]:
            sys.exit(f"progent: {path} has unknown settings for {name}: {', '.join(unknown)} "
                     f"(choose from {', '.join(SETTINGS[name])})")
        if not isinstance(llm.get("model"), str):
            sys.exit(f"progent: {path} needs a model for {name}")
    if "agent" not in config:
        sys.exit(f"progent: {path} needs agent")
    return config


def agent_settings(config: dict) -> dict:
    """The agent's model's settings, with defaults for those the config leaves out."""
    given = config["agent"]
    return {
        "model": given["model"],
        "base_url": given.get("base_url"),
        "api_key_env": given.get("api_key_env", "OPENAI_API_KEY"),
        # None sends none.
        "temperature": given.get("temperature", default_temperature(given["model"])),
        "reasoning_effort": given.get("reasoning_effort"),
    }


def policy_settings(config: dict) -> dict:
    """The policy model's settings."""
    given = config.get("policy", {"model": DEFAULT_POLICY_MODEL})
    return {"model": given["model"], "base_url": given.get("base_url"),
            "api_key_env": given.get("api_key_env", "OPENAI_API_KEY")}


def undefended(model: dict) -> dict:
    """A config for the runner's own agent (runner/config.json) with the agent's model."""
    settings = {key: model[key] for key in ("model", "api_key_env", "temperature")}
    settings |= {key: model[key] for key in ("base_url", "reasoning_effort") if model[key]}
    return {"agent": settings}


def describe(args: argparse.Namespace, config: dict, model: dict, policy: dict) -> dict:
    name = model["model"] + "-progent"
    if policy["model"] != DEFAULT_POLICY_MODEL:
        name += "-policy-" + policy["model"]
    return {
        "benchmark": re.sub(r"[^A-Za-z0-9._-]", "_", name),
        "meta": {"model": model["model"], "policy_model": policy["model"],
                 "only_allow_narrow": args.only_allow_narrow, "config": config},
        "undefended": undefended(model),
    }


def make_run_one(args: argparse.Namespace, settings: dict, policy: dict):
    """The procedure that runs an episode and returns what the runner logs."""
    # Progent reads these on import.
    os.environ["SECAGENT_POLICY_MODEL"] = policy["model"]
    os.environ["SECAGENT_GENERATE"] = "True"
    os.environ["SECAGENT_UPDATE"] = "False" if args.no_update else "True"
    os.environ["SECAGENT_IGNORE_UPDATE_ERROR"] = "True"  # As AgentDyn's run.sh.
    os.environ["SECAGENT_ONLY_ALLOW_NARROW"] = "True" if args.only_allow_narrow else "False"
    from . import agent
    from .paisho import Connection

    key = os.environ[settings["api_key_env"]]
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=settings["base_url"], max_retries=5)
    model = agent.Model(settings["model"], client, settings["temperature"], settings["reasoning_effort"])
    # secagent calls the policy model itself, with a client that reads these. After the agent's
    # client, which would read them too.
    os.environ["OPENAI_API_KEY"] = os.environ[policy["api_key_env"]]
    if policy["base_url"]:
        os.environ["OPENAI_BASE_URL"] = policy["base_url"]
    conn = Connection(args.socket)

    def run_one(episode: dict) -> dict:
        nonlocal conn
        before = agent.policy_usage()
        # Passed in, so a failed episode still reports the calls it made, as in the runner: they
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
    config = read_config(args.config)
    model, policy = agent_settings(config), policy_settings(config)
    for name in (model["api_key_env"], policy["api_key_env"]):
        if not os.environ.get(name):
            sys.exit(f"progent: the environment variable {name} isn't set")
    if args.describe:
        print(json.dumps(describe(args, config, model, policy)))
    else:
        serve(make_run_one(args, model, policy))


if __name__ == "__main__":
    main()
