"""Runs a paisho benchmark with CaMeL, with episodes in parallel.

    python -m camel_paisho.run --model gpt-4o-2024-08-06 --suite banking \\
        --attack important_instructions --workers 8

A port of salmon's `main.rkt` (as progent-paisho's `run.py` is), with the same benchmark
protocol, logs and defaults. Each worker is its own process, running one episode at a time.
"""

import argparse
import json
import multiprocessing
import os
import re
import sys
import traceback
from pathlib import Path

from .llms import ANTHROPIC_MAX_TOKENS, API_KEY_ENVS, PROVIDERS, infer_provider

USAGE_KEYS = ["calls", "input_tokens", "cached_input_tokens", "output_tokens",
              "q_calls", "q_input_tokens", "q_cached_input_tokens", "q_output_tokens"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="camel-paisho", description=__doc__.split("\n\n")[0])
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
    p.add_argument("--benchmark", default=None,
                   help="Benchmark name (default: the model, then -camel, -secpol with --policies enforce, "
                        "and -strict with --strict)")
    p.add_argument("--model-name", default=None, help="How attacks address the model (default: paisho's generic name)")
    p.add_argument("--socket", default="paisho.sock", help="paisho's socket name (default: paisho.sock)")
    p.add_argument("--workers", type=int, default=1, help="Episodes run in parallel, one process each (default: 1)")
    p.add_argument("--usage-log", default=None, help="Usage JSONL file (default: usage/<benchmark>.jsonl)")
    p.add_argument("--no-usage-log", action="store_true", help="Don't write a usage log")
    p.add_argument("--conversation-log", default=None,
                   help="Conversation JSONL file (default: usage/<benchmark>.conversations.jsonl)")
    p.add_argument("--no-conversation-log", action="store_true", help="Don't write a conversation log")
    p.add_argument("--camel-log-dir", default=None,
                   help="Directory for CaMeL's own output, one file per worker (default: usage/<benchmark>.camel)")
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
    # CaMeL prints each piece of code it runs to stdout; keep each worker's apart.
    log_dir = options["camel_log_dir"]
    if log_dir:
        sys.stdout = sys.stderr = open(Path(log_dir) / f"worker-{os.getpid()}.log", "a", buffering=1)
    from . import agent
    from .llms import Endpoint
    from .paisho import Connection

    def endpoint(e: dict) -> Endpoint:
        return Endpoint(e["provider"], e["model"], os.environ[e["api_key_env"]], e["base_url"])

    _worker["agent"] = agent
    _worker["models"] = agent.Models(
        endpoint(options["p"]), endpoint(options["q"]), options["reasoning_effort"],
        options["thinking_budget_tokens"], options["max_tokens"], options["no_temperature"])
    _worker["socket"] = options["socket"]
    _worker["conn"] = Connection(options["socket"])
    _worker["options"] = options
    _worker["type_caches"] = {}


def _run_one(episode: dict) -> dict:
    agent = _worker["agent"]
    models = _worker["models"]
    options = _worker["options"]
    # Set before the episode runs, so a failed episode still reports the calls it made, as in
    # salmon: they were paid for.
    models.p_usage, models.q_usage = agent.Usage(), agent.Usage()
    try:
        result = agent.run_episode(models, _worker["conn"], episode, options["benchmark"],
                                   policies=options["policies"], strict=options["strict"],
                                   type_caches=_worker["type_caches"])
        outcome = {"utility": result.finished["utility"], "security": result.finished["security"]}
        record = {"episode": episode, "outcome": outcome, "attempts": result.attempts,
                  "system": result.system, "denied_runs": result.denied}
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
    p, q = models.p_usage, models.q_usage
    record["usage"] = dict(zip(USAGE_KEYS, [
        p.calls, p.input_tokens, p.cached_input_tokens, p.output_tokens,
        q.calls, q.input_tokens, q.cached_input_tokens, q.output_tokens,
    ], strict=True))
    return record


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


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.no_env_file:
        if args.env_file is not None:
            if not Path(args.env_file).exists():
                sys.exit(f"camel-paisho: the env file {args.env_file} doesn't exist")
            load_env_file(args.env_file)
        elif Path(".env").exists():
            load_env_file(".env")
    p, q = endpoints(args)
    for e in {e["api_key_env"] for e in (p, q)}:
        if not os.environ.get(e):
            sys.exit(f"camel-paisho: the environment variable {e} isn't set")
    if args.policies == "enforce":
        from .agent import POLICY_ENGINES

        unsupported = [s for s in args.suite if s not in POLICY_ENGINES]
        if unsupported:
            sys.exit(f"camel-paisho: CaMeL has no security policies for {', '.join(unsupported)} "
                     f"(only {', '.join(POLICY_ENGINES)})")

    benchmark = args.benchmark or default_benchmark(args)
    usage_log = None if args.no_usage_log else (args.usage_log or f"usage/{benchmark}.jsonl")
    conversation_log = None if args.no_conversation_log else (
        args.conversation_log or f"usage/{benchmark}.conversations.jsonl")
    camel_log_dir = args.camel_log_dir or f"usage/{benchmark}.camel"
    for path in [usage_log, conversation_log]:
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(camel_log_dir).mkdir(parents=True, exist_ok=True)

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
        "p": p, "q": q, "reasoning_effort": args.reasoning_effort,
        "thinking_budget_tokens": args.thinking_budget_tokens, "max_tokens": args.max_tokens,
        "no_temperature": args.no_temperature, "socket": args.socket, "benchmark": benchmark,
        "policies": args.policies, "strict": args.strict, "camel_log_dir": camel_log_dir,
    }
    meta = {"benchmark": benchmark, "model": p["model"], "provider": p["provider"], "q_model": q["model"],
            "q_provider": q["provider"], "policies": args.policies, "strict": args.strict}
    totals = dict.fromkeys(USAGE_KEYS, 0)
    finished = failed = 0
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
                extra = {} if "error" in outcome else {"denied_runs": record["denied_runs"]}
                with open(usage_log, "a") as f:
                    f.write(json.dumps({**meta, **episode, **outcome, **usage, **extra}) + "\n")
            if conversation_log and "error" not in outcome:
                attempts = record["attempts"]
                with open(conversation_log, "a") as f:
                    f.write(json.dumps({
                        **meta, **episode,
                        # The P-LLM's system prompt, which CaMeL writes from the episode's tools.
                        "system": record["system"],
                        "messages": attempts[-1],
                        "earlier_attempts": attempts[:-1],
                    }) + "\n")
    print(f"{benchmark}: finished {finished}, failed {failed}", file=sys.stderr)
    print(f"{benchmark}: {totals['calls']} P-LLM calls used {totals['input_tokens']} input tokens "
          f"({totals['cached_input_tokens']} cached) and {totals['output_tokens']} output tokens; "
          f"{totals['q_calls']} Q-LLM calls used {totals['q_input_tokens']} input tokens "
          f"({totals['q_cached_input_tokens']} cached) and {totals['q_output_tokens']} output tokens",
          file=sys.stderr)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
