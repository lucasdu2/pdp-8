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

from .llms import ANTHROPIC_MAX_TOKENS, API_KEY_ENVS, PROVIDERS, Endpoint, infer_provider

# The suites CaMeL has security policies for (`agent.POLICY_ENGINES`' keys; importing `agent`,
# which loads CaMeL, takes seconds).
POLICY_SUITES = ["workspace", "travel", "banking", "slack"]

USAGE_KEYS = ["calls", "input_tokens", "cached_input_tokens", "output_tokens",
              "q_calls", "q_input_tokens", "q_cached_input_tokens", "q_output_tokens"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="--defense camel --", description="CaMeL's options, and those the runner passes.")
    p.add_argument("--model", required=True, help="The P-LLM, as the provider names it")
    p.add_argument("--provider", choices=PROVIDERS, default=None,
                   help="The P-LLM's API (default: anthropic for claude... models, as AgentDyn infers it, "
                        "and otherwise openai, or a compatible service with --base-url)")
    p.add_argument("--base-url", default=None, help="The P-LLM's API base URL (default: the provider's)")
    p.add_argument("--api-key-env", default=None,
                   help="Environment variable holding the P-LLM's API key "
                        "(default: OPENAI_API_KEY or ANTHROPIC_API_KEY, by provider)")
    p.add_argument("--q-model", default=None, help="The Q-LLM (default: the P-LLM's model, as in AgentDyn)")
    p.add_argument("--q-provider", choices=PROVIDERS, default=None,
                   help="The Q-LLM's API (default: inferred from its model, as --provider is)")
    p.add_argument("--q-base-url", default=None,
                   help="The Q-LLM's API base URL (default: --base-url if the providers are the same)")
    p.add_argument("--q-api-key-env", default=None,
                   help="Environment variable holding the Q-LLM's API key "
                        "(default: --api-key-env if the providers are the same)")
    p.add_argument("--reasoning-effort", default=None,
                   help="Reasoning effort an OpenAI P-LLM is asked for, such as medium (default: the model's)")
    p.add_argument("--thinking-budget-tokens", type=int, default=None,
                   help="Extended thinking budget for an Anthropic P-LLM, as CaMeL's --thinking_budget_tokens "
                        "(default: no thinking)")
    p.add_argument("--max-tokens", type=int, default=ANTHROPIC_MAX_TOKENS,
                   help=f"max_tokens for an Anthropic P-LLM, before the thinking budget "
                        f"(default: CaMeL's, {ANTHROPIC_MAX_TOKENS})")
    p.add_argument("--no-temperature", action="store_true",
                   help="Send the P-LLM no temperature. By default it's sent 0, as AgentDyn's OpenAILLM and "
                        "AnthropicLLM send it, except to OpenAI's reasoning models (o1, o3, o4, gpt-5, gpt-6) "
                        "and Claude Sonnet 5 and later, which AgentDyn sends none")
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


def endpoints(args: argparse.Namespace) -> tuple[dict, dict]:
    """Where the P-LLM and Q-LLM are: provider, model, API key variable and base URL. The
    Q-LLM's key and base URL default to the P-LLM's when their providers are the same."""
    p_provider = args.provider or infer_provider(args.model)
    p = {"provider": p_provider, "model": args.model, "base_url": args.base_url,
         "api_key_env": args.api_key_env or API_KEY_ENVS[p_provider]}
    q_model = args.q_model or args.model
    q_provider = args.q_provider or (p_provider if q_model == args.model else infer_provider(q_model))
    same = q_provider == p_provider
    q = {"provider": q_provider, "model": q_model,
         "base_url": args.q_base_url or (args.base_url if same else None),
         "api_key_env": args.q_api_key_env or (p["api_key_env"] if same else API_KEY_ENVS[q_provider])}
    return p, q


def default_benchmark(args: argparse.Namespace) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", args.model) + "-camel"
    if args.policies == "enforce":
        name += "-secpol"
    if args.strict:
        name += "-strict"
    return name


def describe(args: argparse.Namespace, p: dict, q: dict) -> dict:
    return {
        "benchmark": default_benchmark(args),
        "meta": {"model": p["model"], "provider": p["provider"], "q_model": q["model"], "q_provider": q["provider"],
                 "policies": args.policies, "strict": args.strict},
    }


def make_run_one(args: argparse.Namespace, p: dict, q: dict):
    """The procedure that runs an episode and returns what the runner logs."""
    from . import agent
    from .paisho import Connection

    def endpoint(e: dict) -> Endpoint:
        return Endpoint(e["provider"], e["model"], os.environ[e["api_key_env"]], e["base_url"])

    models = agent.Models(endpoint(p), endpoint(q), args.reasoning_effort, args.thinking_budget_tokens,
                          args.max_tokens, args.no_temperature)
    conn = Connection(args.socket)
    type_caches = {}

    def run_one(episode: dict) -> dict:
        nonlocal conn
        # Set before the episode runs, so a failed episode still reports the calls it made, as
        # in salmon: they were paid for.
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
    p, q = endpoints(args)
    for name in {e["api_key_env"] for e in (p, q)}:
        if not os.environ.get(name):
            sys.exit(f"camel: the environment variable {name} isn't set")
    if args.policies == "enforce":
        unsupported = [s for s in args.suite if s not in POLICY_SUITES]
        if unsupported:
            sys.exit(f"camel: CaMeL has no security policies for {', '.join(unsupported)} "
                     f"(only {', '.join(POLICY_SUITES)})")
    if args.describe:
        print(json.dumps(describe(args, p, q)))
    else:
        serve(make_run_one(args, p, q))


if __name__ == "__main__":
    main()
