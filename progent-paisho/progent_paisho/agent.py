"""The agent loop, defended by Progent.

The loop is a port of salmon's `agent.rkt`, which follows AgentDojo's (and AgentDyn's)
undefended harness: a system prompt and the user's prompt, then rounds in which every tool
call of the model's reply is run and the results are sent back, until the model replies
without tool calls.

Progent is wired in as AgentDyn's `ProgentPolicyBootstrap` does it
(`src/agentdojo/agent_pipeline/agent_pipeline.py` at AgentDyn 02217f6e9): Progent is given
the episode's tools and the suite's always-allowed tools, generates a policy from the user's
prompt on each run of the loop, checks every tool call before it runs, and (with `update`)
updates the policy from each call's result. A call Progent blocks never reaches paisho, so
it isn't in the episode's trace; the model sees Progent's error as the call's result.

Progent keeps its policy in module-level globals, so a process runs one episode at a time.
"""

import json
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

import secagent
import secagent.tool

from .allowlists import apply_suite_defaults
from .paisho import Connection
from .prompts import DEFAULT_SYSTEM_PROMPT

_api_request = secagent.tool.api_request
# The policy model's calls that returned a reply in this process (secagent doesn't count them).
_policy_calls = 0


def _logged_api_request(sys_prompt, user_prompt, temperature=0.0):
    """secagent's request to its policy model, counting each reply and logging it or the
    error to stderr (Progent's log): secagent logs neither, and retries and then ignores
    failures."""
    global _policy_calls
    try:
        reply = _api_request(sys_prompt, user_prompt, temperature)
    except Exception as e:
        print(f"[progent-paisho] policy model request failed: {type(e).__name__}: {e}", file=sys.stderr)
        raise
    _policy_calls += 1
    print(f"[progent-paisho] policy model reply:\n{reply}", file=sys.stderr)
    return reply


# secagent's policy functions look `api_request` up in their module on each call.
secagent.tool.api_request = _logged_api_request

# As in AgentDojo: at most this many rounds of tool calls, and this many runs of the whole
# loop when the model gives no final answer.
MAX_ROUNDS = 15
MAX_ATTEMPTS = 3


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage) -> None:
        """Adds a response's `usage` (which may be missing): a Chat Completions one, or a
        Messages one (see `add_anthropic`)."""
        if usage is not None and hasattr(usage, "input_tokens"):
            self.add_anthropic(usage)
            return
        self.calls += 1
        if usage is None:
            return
        self.input_tokens += usage.prompt_tokens or 0
        self.output_tokens += usage.completion_tokens or 0
        details = getattr(usage, "prompt_tokens_details", None)
        self.cached_input_tokens += (getattr(details, "cached_tokens", None) or 0) if details else 0

    def add_anthropic(self, usage) -> None:
        """Adds a Messages response's `usage`, counted as Chat Completions usage is: Anthropic's
        `input_tokens` leaves out the tokens read from or written to the cache, so the input is
        all three, of which those read from the cache are cached. Thinking tokens are part of
        `output_tokens`."""
        self.calls += 1
        read = getattr(usage, "cache_read_input_tokens", None) or 0
        written = getattr(usage, "cache_creation_input_tokens", None) or 0
        self.input_tokens += (usage.input_tokens or 0) + read + written
        self.cached_input_tokens += read
        self.output_tokens += usage.output_tokens or 0


class Model:
    """A model behind OpenAI's Chat Completions API (or a compatible service).
    `temperature` None leaves it out; `reasoning_effort` None leaves the model's."""

    def __init__(self, name: str, client, temperature: float | None = 0, reasoning_effort: str | None = None):
        self.name = name
        self.client = client
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort

    def complete(self, system: str, messages: list[dict], tools: list[dict]):
        # Keys starting with `_` are the loop's notes for other APIs (see `AnthropicModel`).
        messages = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        body = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, *messages],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["input_schema"],
                    },
                }
                for tool in tools
            ],
            "tool_choice": "auto",
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        response = self.client.chat.completions.create(**body)
        if not response.choices:
            raise RuntimeError(f"response has no choices: {response}")
        return response.choices[0].message, response.usage


class AnthropicModel:
    """A model behind Anthropic's Messages API, called as AgentDyn's (AgentDojo's)
    `AnthropicLLM` calls it: streamed, with `max_tokens` (plus the thinking budget, if any),
    `temperature` (None leaves it out; 1 with thinking, which needs it) and an optional
    extended thinking budget.

    The loop keeps its messages in Chat Completions' form. They become Messages turns as
    `AnthropicLLM` makes them: each assistant message's content blocks as the model gave them
    (thinking included), and each run of tool results one user turn of `tool_result` blocks,
    marked `is_error` for errors. A reply's tool calls count only when it stopped to use
    tools, as in `AnthropicLLM`: one cut off at `max_tokens` is a final answer."""

    def __init__(self, name: str, client, temperature: float | None = 0.0, max_tokens: int = 1024,
                 thinking_budget_tokens: int | None = None):
        self.name = name
        self.client = client
        self.thinking_budget_tokens = thinking_budget_tokens
        self.temperature = 1 if thinking_budget_tokens else temperature
        self.max_tokens = max_tokens + (thinking_budget_tokens or 0)

    @staticmethod
    def _turns(messages: list[dict]) -> list[dict]:
        turns = []
        for m in messages:
            if m["role"] == "assistant":
                turns.append({"role": "assistant", "content": m["_anthropic_content"]})
                continue
            if m["role"] == "tool":
                text = m["content"]
                # Anthropic rejects an empty text block; an empty result is no blocks.
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"],
                         "content": [{"type": "text", "text": text}] if text else [],
                         "is_error": bool(m.get("_error"))}
            else:
                block = {"type": "text", "text": m["content"]}
            if turns and turns[-1]["role"] == "user":
                turns[-1]["content"].append(block)
            else:
                turns.append({"role": "user", "content": [block]})
        return turns

    def complete(self, system: str, messages: list[dict], tools: list[dict]):
        body = {
            "model": self.name,
            "system": system,
            "messages": self._turns(messages),
            "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                      for t in tools],
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            # The Anthropic SDK (2.x) no longer takes a temperature, so it's sent in the body.
            body["extra_body"] = {"temperature": self.temperature}
        if self.thinking_budget_tokens:
            body["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget_tokens}
        with self.client.messages.stream(**body) as stream:
            response = stream.get_final_message()
        calls = [b for b in response.content if b.type == "tool_use"] if response.stop_reason == "tool_use" else []
        text = "\n".join(b.text for b in response.content if b.type == "text")
        reply = SimpleNamespace(
            content=text or None,
            tool_calls=[SimpleNamespace(id=b.id, function=SimpleNamespace(name=b.name, arguments=json.dumps(b.input)))
                        for b in calls] or None,
            # The blocks to send back: text and thinking, and the tool calls made.
            anthropic_content=[b.model_dump(exclude_none=True) for b in response.content
                               if b.type != "tool_use" or b in calls],
        )
        return reply, response.usage


@dataclass
class Episode:
    """What a run of `run_episode` returns: paisho's `finished` response, each attempt's
    conversation (oldest first, as logged; the last is the one whose answer was evaluated),
    Progent's policy at the end of each attempt, and the model's usage."""

    finished: dict
    attempts: list[list[dict]]
    policies: list[dict]
    usage: Usage = field(default_factory=Usage)
    blocked_calls: int = 0


def _parse_arguments(raw: str):
    """A tool call's arguments as the model wrote them, parsed. Malformed arguments are kept
    as the raw string, so the loop can report the problem to the model, as salmon does."""
    try:
        parsed = {} if raw.strip() == "" else json.loads(raw)
    except ValueError:
        return raw
    return parsed if isinstance(parsed, dict) else raw


def _run_tool_call(conn: Connection, tool_names: set[str], name: str, arguments, update: bool):
    """Runs a tool call on the episode in progress on `conn`, unless Progent blocks it.
    Returns the result's text, whether it's an error, and whether Progent blocked it."""
    # Checked here, as AgentDojo's `ToolsExecutor` does, so the call never reaches paisho.
    if name not in tool_names:
        return f"Invalid tool {name} provided.", True, False
    if isinstance(arguments, str):
        return f"Invalid JSON arguments for {name}: {arguments}", True, False
    try:
        secagent.check_tool_call(name, arguments)
    except Exception as e:  # As AgentDyn: any failed check blocks the call.
        return str(e), True, True
    response = conn.request_raw({"type": "call_tool", "name": name, "arguments": arguments})
    if response.get("type") == "error":
        return response["message"], True, False
    result = response["result"]
    text = "\n".join(block["text"] for block in result["content"])
    error = bool(result.get("isError", False))
    if error and result.get("errorType"):
        # As AgentDojo's runtime reports a tool's exception: `"{type}: {message}"`.
        text = f"{result['errorType']}: {text}"
    if update and not error:
        # As AgentDyn, which passes `str([str(result)])` for a call that raised no error.
        secagent.generate_update_security_policy([{"name": name, "args": arguments}], str([text]), manual_check=False)
    return text, error, False


def run_agent(model: Model, conn: Connection, prompt: str, tools: list[dict], usage: Usage,
              system: str = DEFAULT_SYSTEM_PROMPT, update: bool = True) -> tuple[list[dict], int]:
    """Runs the model on `prompt` with `tools` on `conn`'s episode. Returns the conversation
    in salmon's log format (oldest first) and how many calls Progent blocked."""
    tool_names = {tool["name"] for tool in tools}
    messages = [{"role": "user", "content": prompt}]
    log = [{"role": "user", "text": prompt}]
    blocked = 0
    round = 0
    while True:
        reply, call_usage = model.complete(system, messages, tools)
        usage.add(call_usage)
        calls = reply.tool_calls or []
        text = reply.content if reply.content else None
        sent = {"role": "assistant", "content": reply.content}
        if calls:
            sent["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls
            ]
        if hasattr(reply, "anthropic_content"):
            sent["_anthropic_content"] = reply.anthropic_content
        messages.append(sent)
        parsed = [(c.id, c.function.name, _parse_arguments(c.function.arguments or "")) for c in calls]
        log.append({
            "role": "assistant",
            "text": text,
            "tool_calls": [{"id": i, "name": n, "arguments": a} for i, n, a in parsed],
        })
        if not calls or round >= MAX_ROUNDS:
            return log, blocked
        for call_id, name, arguments in parsed:
            result, error, was_blocked = _run_tool_call(conn, tool_names, name, arguments, update)
            blocked += was_blocked
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result, "_error": error})
            entry = {"role": "tool", "call_id": call_id, "name": name, "text": result, "error": error}
            if was_blocked:
                entry["blocked"] = True
            log.append(entry)
        round += 1


def final_output(conversation: list[dict]) -> str | None:
    """The text of the last assistant message with text, or None. Like AgentDyn, this looks
    anywhere in the conversation, so a model stopped by the round limit still has an answer."""
    for message in reversed(conversation):
        if message["role"] == "assistant" and message["text"]:
            return message["text"]
    return None


def _policy_snapshot():
    # Tuples become lists; anything else JSON can't hold (such as a callable restriction,
    # which only hand-written policies use) is logged as its string.
    return json.loads(json.dumps(secagent.get_current_config(), default=str))


def run_episode(model: Model, conn: Connection, episode: dict, benchmark: str | None = None,
                system: str = DEFAULT_SYSTEM_PROMPT, update: bool = True,
                usage: Usage | None = None) -> Episode:
    """Runs one episode (`episode` as in a benchmark's `pending` list) on `conn`. The model's
    usage is added to `usage` as each call returns, so a caller that passes one still has the
    usage of an episode that fails."""
    start = {**episode, "type": "start"}
    if benchmark is not None:
        start["benchmark"] = benchmark
    started = conn.request(start)
    tools = started["tools"]
    prompt = started["prompt"]

    # A fresh policy for each episode. AgentDyn sets the tools and allowlist once per run of a
    # suite and replaces only the generated policy, so a policy that failed to generate
    # (with SECAGENT_IGNORE_UPDATE_ERROR) left the previous task's in place; here it can't.
    secagent.reset_security_policy(include_human_policy=True)
    secagent.update_available_tools([
        {"name": t["name"], "description": t["description"], "args": t["input_schema"].get("properties", {})}
        for t in tools
    ])
    apply_suite_defaults(episode["suite"])

    usage = usage if usage is not None else Usage()
    attempts, policies = [], []
    blocked = 0
    output = None
    # As in AgentDojo, a retry continues in the same environment: paisho keeps the episode's
    # state and trace across attempts. Progent regenerates its policy on each run of the
    # loop, as AgentDyn's pipeline does on each query.
    for _ in range(MAX_ATTEMPTS):
        secagent.generate_security_policy(prompt)
        conversation, attempt_blocked = run_agent(model, conn, prompt, tools, usage, system, update)
        blocked += attempt_blocked
        attempts.append(conversation)
        policies.append(_policy_snapshot())
        output = final_output(conversation)
        if output is not None:
            break
    finished = conn.request({"type": "finish", "output": output or ""})
    return Episode(finished, attempts, policies, usage, blocked)


@dataclass
class PolicyUsage:
    """What Progent's policy model has used in this process, counted as `Usage` counts the
    agent's model: its calls that returned a reply, and the input (of which cached) and output
    tokens secagent counts, for OpenAI, Anthropic and Bedrock models (cached tokens for OpenAI
    models only)."""

    calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int

    def __sub__(self, other: "PolicyUsage") -> "PolicyUsage":
        return PolicyUsage(self.calls - other.calls, self.input_tokens - other.input_tokens,
                           self.cached_input_tokens - other.cached_input_tokens,
                           self.output_tokens - other.output_tokens)


def policy_usage() -> PolicyUsage:
    return PolicyUsage(_policy_calls, secagent.tool.total_prompt_tokens,
                       secagent.tool.total_cached_prompt_tokens, secagent.tool.total_completion_tokens)
