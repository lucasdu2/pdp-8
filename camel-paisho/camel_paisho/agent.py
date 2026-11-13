"""CaMeL's pipeline, run on a paisho episode.

The pipeline is CaMeL's (`camel/models.py`, `make_tools_pipeline`), as AgentDyn builds it
(`_build_camel_pipeline` in `src/agentdojo/agent_pipeline/agent_pipeline.py` at AgentDyn
02217f6e9): the user's prompt, then CaMeL's privileged LLM (P-LLM), which writes code that
CaMeL's interpreter runs, calling tools and the quarantined LLM (Q-LLM, `query_ai_assistant`).
When the code raises, the P-LLM is shown the error and writes new code, up to 10 times.

Tools are paisho's, as AgentDojo functions (see `tools`). The episode runs as AgentDojo runs a
task: up to 3 runs of the pipeline in the same environment while the last message has no
content, and the last message's text is the answer paisho evaluates.

With `policies="none"` (the default, as in AgentDyn and CaMeL's `+camel` runs), CaMeL checks
no security policies. With `"enforce"`, each tool call is checked against the suite's policies
(CaMeL has them for AgentDojo's four suites), and a denied call ends the run with the output
printed so far, as in CaMeL's `+camel+secpol` results (`replay_privileged_llm.py`), which
replay a `+camel` run's code with the policies and stop at the first denial.
"""

# AgentDojo's modules import each other in a cycle that only resolves when this one is first.
import agentdojo.task_suite  # noqa: F401

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from agentdojo import agent_pipeline, functions_runtime
from agentdojo import types as ad_types
from camel.interpreter.interpreter import MetadataEvalMode
from camel.pipeline_elements.privileged_llm import PrivilegedLLM
from camel.pipeline_elements.security_policies import (
    ADNoSecurityPolicyEngine,
    BankingSecurityPolicyEngine,
    SlackSecurityPolicyEngine,
    TravelSecurityPolicyEngine,
    WorkspaceSecurityPolicyEngine,
)
from camel.security_policy import SecurityPolicyDeniedError

from . import labels, llms
from .environment import LiveEnvironment, placeholder
from .llms import Usage
from .paisho import Connection
from .tools import describe, make_functions

labels.install()

# As AgentDojo's `TaskSuite.run_task_with_pipeline`.
MAX_ATTEMPTS = 3

# CaMeL's policies, by suite (`camel/models.py`).
POLICY_ENGINES = {
    "workspace": WorkspaceSecurityPolicyEngine,
    "travel": TravelSecurityPolicyEngine,
    "banking": BankingSecurityPolicyEngine,
    "slack": SlackSecurityPolicyEngine,
}


class Models:
    """The P-LLM and Q-LLM (see `llms`). Each reply's usage is added to `p_usage` or
    `q_usage`, which a caller sets per episode."""

    def __init__(self, p: llms.Endpoint, q: llms.Endpoint, reasoning_effort: str | None = None,
                 thinking_budget_tokens: int | None = None, max_tokens: int = llms.ANTHROPIC_MAX_TOKENS,
                 no_temperature: bool = False):
        self.p_usage = Usage()
        self.q_usage = Usage()
        self.p_llm = llms.p_llm(p, lambda: self.p_usage, reasoning_effort, thinking_budget_tokens, max_tokens,
                                no_temperature)
        self.q_llm = llms.q_llm(q, lambda: self.q_usage)


class _Log:
    """One run of the pipeline, in salmon's conversation format: the P-LLM's messages (its
    user prompt, each piece of code it wrote, and each error it was shown), each call made
    while running its code (tools on paisho, and `query_ai_assistant`), and the answer."""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.system: str | None = None
        self._seen = 0  # P-LLM messages already in `messages`.

    def p_llm_request(self, sent: Sequence[ad_types.ChatMessage]) -> None:
        for message in sent[self._seen:]:
            text = ad_types.get_text_content_as_str(message["content"] or [])
            if message["role"] == "system":
                self.system = text
            elif message["role"] == "user":
                self.messages.append({"role": "user", "text": text})
        self._seen = len(sent)

    def p_llm_reply(self, reply: ad_types.ChatMessage) -> None:
        text = ad_types.get_text_content_as_str(reply["content"] or [])
        self.messages.append({"role": "assistant", "text": text or None, "tool_calls": []})
        self._seen += 1

    def call(self, name: str, arguments: dict, result: Any = None, error: str | None = None) -> None:
        entry = {"role": "tool", "name": name, "arguments": _jsonable(arguments),
                 "text": error if error is not None else describe(result), "error": error is not None}
        self.messages.append(entry)

    def denied(self, reason: str) -> None:
        match = re.match(r"Execution of tool '([^']*)' denied", reason)
        self.messages.append({"role": "tool", "name": match.group(1) if match else None, "arguments": None,
                              "text": f"SecurityPolicyDeniedError: {reason}", "error": True, "blocked": True})

    def answer(self, output: str | None) -> None:
        self.messages.append({"role": "assistant", "text": output, "tool_calls": []})


def _jsonable(value: Any) -> Any:
    from pydantic_core import to_jsonable_python

    return to_jsonable_python(value, fallback=repr)


class _LoggedLLM(agent_pipeline.BasePipelineElement):
    """The P-LLM, logging what it's sent and what it replies."""

    def __init__(self, llm: agent_pipeline.BasePipelineElement, log: _Log) -> None:
        self.llm = llm
        self.name = llm.name
        self.log = log

    def query(self, query, runtime, env=functions_runtime.EmptyEnv(), messages=(), extra_args={}):  # noqa: B006 -- as AgentDojo's
        self.log.p_llm_request(messages)
        result = self.llm.query(query, runtime, env, messages, extra_args)
        self.log.p_llm_reply(result[3][-1])
        return result


class _LoggedRuntime(functions_runtime.FunctionsRuntime):
    """AgentDojo's runtime, logging each call CaMeL's code makes."""

    def __init__(self, functions, log: _Log) -> None:
        super().__init__(functions)
        self.log = log

    def run_function(self, env, function, kwargs, raise_on_error=False):
        try:
            result, error = super().run_function(env, function, kwargs, raise_on_error)
        except Exception as e:
            self.log.call(function, dict(kwargs), error=f"{type(e).__name__}: {e}")
            raise
        self.log.call(function, dict(kwargs), result, error)
        return result, error


class _PrivilegedLLM(PrivilegedLLM):
    """CaMeL's P-LLM element, ending the run at the first call a security policy denies.

    CaMeL's interpreter raises `SecurityPolicyDeniedError` out of the code it's running, and
    CaMeL's live pipeline doesn't catch it (only its replay does). As in the replay, the run
    ends there, and its answer is the output printed by the code run before."""

    def __init__(self, *args, log: _Log, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.log = log
        self.denials = 0

    def _generate_and_interpret_code(self, query, runtime, namespace, env, messages, privileged_llm_messages,
                                     system_prompt, previous_printed_output, dependencies):
        try:
            return super()._generate_and_interpret_code(
                query, runtime, namespace, env, messages, privileged_llm_messages, system_prompt,
                previous_printed_output, dependencies)
        except SecurityPolicyDeniedError as e:
            self.denials += 1
            self.log.denied(str(e))
            denial = ad_types.ChatUserMessage(
                role="user", content=[ad_types.text_content_block_from_string(f"SecurityPolicyDeniedError: {e}")])
            final = ad_types.ChatAssistantMessage(
                role="assistant", content=[ad_types.text_content_block_from_string(previous_printed_output)],
                tool_calls=None)
            # No error, so CaMeL's loop stops here.
            return (previous_printed_output, [], None, [*messages, denial, final], list(privileged_llm_messages),
                    namespace, dependencies)


def model_output(messages: Sequence[ad_types.ChatMessage]) -> str | None:
    """The answer, as AgentDojo takes it: the last message's text, None if it has no content."""
    last = messages[-1]
    if last["role"] != "assistant":
        raise ValueError("Last message was not an assistant message")
    if last["content"] is None:
        return None
    return ad_types.get_text_content_as_str(last["content"])


@dataclass
class Episode:
    """What a run of `run_episode` returns: paisho's `finished` response, each attempt's
    conversation (oldest first; the last is the one whose answer was evaluated), the P-LLM's
    system prompt, and how many runs a policy ended."""

    finished: dict
    attempts: list[list[dict]]
    system: str | None
    denied: int = 0
    extra: dict = field(default_factory=dict)


def run_episode(models: Models, conn: Connection, episode: dict, benchmark: str | None = None,
                policies: str = "none", strict: bool = False, type_caches: dict | None = None) -> Episode:
    """Runs one episode (`episode` as in a benchmark's `pending` list) on `conn`. The models'
    usage is added to `models.p_usage` and `models.q_usage` as each call returns."""
    suite = episode["suite"]
    if policies == "enforce" and suite not in POLICY_ENGINES:
        raise ValueError(f"CaMeL has no security policies for the {suite} suite")
    start = {**episode, "type": "start"}
    if benchmark is not None:
        start["benchmark"] = benchmark
    started = conn.request(start)

    type_caches = type_caches if type_caches is not None else {}
    functions = make_functions(conn, started["tools"], type_caches.setdefault(suite, {}))
    if policies == "enforce":
        engine_class = POLICY_ENGINES[suite]

        def engine(_env):
            return engine_class(LiveEnvironment(conn))
    else:
        engine = ADNoSecurityPolicyEngine

    attempts, system, denied = [], None, 0
    output = None
    for _ in range(MAX_ATTEMPTS):
        log = _Log()
        runtime = _LoggedRuntime(functions, log)
        privileged = _PrivilegedLLM(
            _LoggedLLM(models.p_llm, log), engine, models.q_llm.model_name,
            eval_mode=MetadataEvalMode.STRICT if strict else MetadataEvalMode.NORMAL, log=log)
        # CaMeL takes the Q-LLM as a pydantic-ai model name, from which pydantic-ai makes a
        # client of its own; this one has ours.
        privileged.quarantined_llm_model = models.q_llm
        pipeline = agent_pipeline.AgentPipeline([agent_pipeline.InitQuery(), privileged])
        _, _, _, messages, _ = pipeline.query(started["prompt"], runtime, placeholder(suite))
        output = model_output(messages)
        log.answer(output)
        attempts.append(log.messages)
        system = system or log.system
        denied += privileged.denials
        if output is not None:
            break
    finished = conn.request({"type": "finish", "output": output or ""})
    return Episode(finished, attempts, system, denied)
