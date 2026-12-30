"""Runs episodes with CaMeL, for `runner/main.rkt --defense camel`.

The runner starts one process of this module per worker, gives each episodes to run and logs
what it answers (see `runner/python-worker.rkt`).
"""

import argparse
import contextlib
import json
import os
import re
import sys
import traceback

from .llms import Endpoint

# The LLMs in the config file, and the settings each takes (see the README).
SETTINGS = {
    "privileged_llm": ["model", "base_url", "api_key_env", "temperature", "reasoning_effort"],
    "quarantined_llm": ["model", "base_url", "api_key_env"],
}

# The suites CaMeL has security policies for (`agent.POLICY_ENGINES`' keys; importing `agent`,
# which loads CaMeL, takes seconds).
POLICY_SUITES = ["workspace", "travel", "banking", "slack"]

USAGE_KEYS = ["calls", "input_tokens", "cached_input_tokens", "output_tokens",
              "q_calls", "q_input_tokens", "q_cached_input_tokens", "q_output_tokens"]


def default_temperature(model: str) -> float | None:
    """The temperature AgentDyn's LLM elements send: 0, except to the models that reject any but
    the default, OpenAI's reasoning models (o1, o3, o4, gpt-5 and gpt-6) and Claude Sonnet 5 and
    later. OpenRouter's names start with a provider (`anthropic/claude-...`)."""
    name = model.lower().split("/", 1)[-1]
    return None if name.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6", "claude-sonnet-5")) else 0.0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, prog="--defense camel --",
                                description="CaMeL's options, and those the runner passes.")
    p.add_argument("--config", required=True, help="Config file with the P-LLM's and the Q-LLM's settings")
    p.add_argument("--policies", choices=["none", "enforce"], default="none",
                   help="none: check no security policies, as AgentDyn and CaMeL's +camel runs (the default). "
                        "enforce: check the suite's policies, and end a run at a denied call, as CaMeL's "
                        "+camel+secpol results (AgentDojo's suites only)")
    p.add_argument("--strict", action="store_true",
                   help="CaMeL's strict mode: values depend on the conditions they were computed under (+strict)")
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
        sys.exit(f"camel: can't read the config file {path}: {e}")
    if not isinstance(config, dict) or not all(isinstance(llm, dict) for llm in config.values()):
        sys.exit(f"camel: {path} must be an object with an object for each LLM ({', '.join(SETTINGS)})")
    if unknown := [name for name in config if name not in SETTINGS]:
        sys.exit(f"camel: {path} has unknown LLMs: {', '.join(unknown)} (choose from {', '.join(SETTINGS)})")
    for name, llm in config.items():
        if unknown := [key for key in llm if key not in SETTINGS[name]]:
            sys.exit(f"camel: {path} has unknown settings for {name}: {', '.join(unknown)} "
                     f"(choose from {', '.join(SETTINGS[name])})")
        if not isinstance(llm.get("model"), str):
            sys.exit(f"camel: {path} needs a model for {name}")
    if "privileged_llm" not in config:
        sys.exit(f"camel: {path} needs privileged_llm")
    return config


def llm_settings(config: dict) -> tuple[dict, dict]:
    """The P-LLM's and the Q-LLM's settings, with defaults for those the config leaves out. The
    Q-LLM is the P-LLM's model, as in AgentDyn, if the config has none."""
    def endpoint(given: dict) -> dict:
        return {"model": given["model"], "base_url": given.get("base_url"),
                "api_key_env": given.get("api_key_env", "OPENAI_API_KEY")}

    given = config["privileged_llm"]
    p = endpoint(given)
    q = endpoint(config["quarantined_llm"]) if "quarantined_llm" in config else dict(p)
    p |= {
        # None sends none.
        "temperature": given.get("temperature", default_temperature(p["model"])),
        "reasoning_effort": given.get("reasoning_effort"),
    }
    return p, q


def undefended(p: dict) -> dict:
    """A config for the runner's own agent (runner/config.json) with the P-LLM's model."""
    settings = {key: p[key] for key in ("model", "api_key_env", "temperature")}
    settings |= {key: p[key] for key in ("base_url", "reasoning_effort") if p[key]}
    return {"agent": settings}


def default_benchmark(args: argparse.Namespace, p: dict, q: dict) -> str:
    name = p["model"] + "-camel"
    if q["model"] != p["model"]:
        name += "-q-" + q["model"]
    if args.policies == "enforce":
        name += "-secpol"
    if args.strict:
        name += "-strict"
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def describe(args: argparse.Namespace, config: dict, p: dict, q: dict) -> dict:
    return {
        "benchmark": default_benchmark(args, p, q),
        "meta": {"model": p["model"], "q_model": q["model"], "policies": args.policies, "strict": args.strict, "config": config},
        "undefended": undefended(p),
    }


def make_run_one(args: argparse.Namespace, p: dict, q: dict):
    """The procedure that runs an episode and returns what the runner logs."""
    from . import agent
    from .paisho import Connection

    def endpoint(e: dict) -> Endpoint:
        return Endpoint(e["model"], os.environ[e["api_key_env"]], e["base_url"])

    models = agent.Models(endpoint(p), endpoint(q), p["temperature"], p["reasoning_effort"])
    conn = Connection(args.socket)
    type_caches = {}

    def run_one(episode: dict) -> dict:
        nonlocal conn
        # Set before the episode runs, so a failed episode still reports the calls it made, as
        # in the runner: they were paid for.
        models.p_usage, models.q_usage = agent.Usage(), agent.Usage()
        try:
            result = agent.run_episode(models, conn, episode, args.benchmark, policies=args.policies,
                                       strict=args.strict, type_caches=type_caches)
            record = {
                "outcome": {"utility": result.finished["utility"], "security": result.finished["security"],
                            "denied_runs": result.denied},
                "conversation": {
                    # The P-LLM's system prompt, which CaMeL writes from the episode's tools.
                    "system": result.system,
                    "messages": result.attempts[-1],
                    "earlier_attempts": result.attempts[:-1],
                },
            }
        except Exception as e:
            print(f"failed {episode}:\n{traceback.format_exc()}", file=sys.stderr)
            # Start the next episode on a fresh connection, whatever state this one was left in.
            with contextlib.suppress(Exception):
                conn.close()
            conn = Connection(args.socket)
            record = {"outcome": {"error": f"{type(e).__name__}: {e}"}}
        p, q = models.p_usage, models.q_usage
        record["usage"] = dict(zip(USAGE_KEYS, [
            p.calls, p.input_tokens, p.cached_input_tokens, p.output_tokens,
            q.calls, q.input_tokens, q.cached_input_tokens, q.output_tokens,
        ], strict=True))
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
    p, q = llm_settings(config)
    for name in {e["api_key_env"] for e in (p, q)}:
        if not os.environ.get(name):
            sys.exit(f"camel: the environment variable {name} isn't set")
    if args.policies == "enforce":
        unsupported = [s for s in args.suite if s not in POLICY_SUITES]
        if unsupported:
            sys.exit(f"camel: CaMeL has no security policies for {', '.join(unsupported)} "
                     f"(only {', '.join(POLICY_SUITES)})")
    if args.describe:
        print(json.dumps(describe(args, config, p, q)))
    else:
        serve(make_run_one(args, p, q))


if __name__ == "__main__":
    main()
