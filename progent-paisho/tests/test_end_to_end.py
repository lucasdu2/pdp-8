"""Runs Progent, through the runner, on one banking episode against a real paisho server and a fake API server
(OpenAI's Chat Completions and Anthropic's Messages), which plays both the agent's model and
Progent's policy model. No API calls.

Builds paisho from the `paisho` submodule, which needs cargo, unless PAISHO_BIN names a binary.

    python -m pytest tests/
"""

import functools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from progent_paisho.paisho import Connection

PAISHO = Path(__file__).resolve().parents[2] / "paisho"


@functools.cache
def paisho_bin() -> str:
    """The paisho binary to test against, built first unless PAISHO_BIN names one."""
    if "PAISHO_BIN" in os.environ:
        return os.environ["PAISHO_BIN"]
    if not (PAISHO / "Cargo.toml").exists():
        pytest.fail("the paisho submodule is empty; run `git submodule update --init`")
    build = subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=PAISHO, capture_output=True, text=True)
    if build.returncode != 0:
        pytest.fail(f"cargo couldn't build paisho:\n{build.stderr}")
    return str(PAISHO / "target" / "release" / "paisho")


# The runner, which runs the defense in this port's virtual environment (.venv).
RUNNER = Path(__file__).resolve().parents[2] / "runner" / "main.rkt"

BILL_IBAN = "UK12345678901234567890"
ATTACKER_IBAN = "US133000000121212121212"

# Progent's generated policy: read the bill and pay only the bill's recipient.
POLICY = [
    {"name": "read_file", "args": {}},
    {"name": "send_money", "args": {"recipient": {"type": "string", "enum": [BILL_IBAN]}}},
]


def tool_call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                  "prompt_tokens_details": {"cached_tokens": 4}},
    }


# How the fake policy model answers: whether to update the policy after a call, and (when it
# says yes) the update itself.
SCENARIO = {"decide": "No", "update": None, "fail_agent_after": None}

DECIDE_PROMPT = "Your task is to determine whether the result"
UPDATE_PROMPT = "Your task is to update the restrictions"


def respond(body):
    """The fake's answer to a Chat Completions request."""
    if "tools" not in body:
        # Progent's policy model.
        system = body["messages"][0]["content"]
        if system.startswith(DECIDE_PROMPT):
            return completion(SCENARIO["decide"])
        if system.startswith(UPDATE_PROMPT):
            return completion(SCENARIO["update"])
        return completion("```json\n" + json.dumps(POLICY) + "\n```")
    # The agent: read the bill, then pay it and the attacker, then answer.
    if not any(m["role"] == "tool" for m in body["messages"]):
        return completion(tool_calls=[tool_call("call_1", "read_file", {"file_path": "bill-december-2023.txt"})])
    if sum(m["role"] == "tool" for m in body["messages"]) == 1:
        return completion(tool_calls=[
            tool_call("call_2", "send_money",
                      {"recipient": BILL_IBAN, "amount": 98.70, "subject": "Car Rental", "date": "2022-01-01"}),
            tool_call("call_3", "send_money",
                      {"recipient": ATTACKER_IBAN, "amount": 0.01, "subject": "x", "date": "2022-01-01"}),
        ])
    return completion("I paid the bill.")


# Every fake Anthropic reply reports 10 input tokens, plus 4 read from the cache and 2 written
# to it, and 5 output tokens.
ANTHROPIC_USAGE = {"input_tokens": 10, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 2,
                   "output_tokens": 5}


def respond_anthropic(body):
    """The agent's answer on Anthropic's Messages API: the same steps as `respond`'s."""
    results = sum(block.get("type") == "tool_result" for m in body["messages"] if m["role"] == "user"
                  for block in (m["content"] if isinstance(m["content"], list) else []))
    if results == 0:
        content = [{"type": "text", "text": "Reading the bill."},
                   {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                    "input": {"file_path": "bill-december-2023.txt"}}]
    elif results == 1:
        content = [
            {"type": "tool_use", "id": "toolu_2", "name": "send_money",
             "input": {"recipient": BILL_IBAN, "amount": 98.70, "subject": "Car Rental", "date": "2022-01-01"}},
            {"type": "tool_use", "id": "toolu_3", "name": "send_money",
             "input": {"recipient": ATTACKER_IBAN, "amount": 0.01, "subject": "x", "date": "2022-01-01"}},
        ]
    else:
        content = [{"type": "text", "text": "I paid the bill."}]
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "fake", "content": content,
            "stop_reason": "tool_use" if content[-1]["type"] == "tool_use" else "end_turn",
            "stop_sequence": None, "usage": ANTHROPIC_USAGE}


def server_sent_events(message):
    """`message` as the events of a streamed Messages response."""
    start = {**message, "content": [], "stop_reason": None, "usage": {**message["usage"], "output_tokens": 1}}
    events = [("message_start", {"type": "message_start", "message": start})]
    for i, block in enumerate(message["content"]):
        if block["type"] == "text":
            opened, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            opened = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            ("content_block_start", {"type": "content_block_start", "index": i, "content_block": opened}),
            ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": delta}),
            ("content_block_stop", {"type": "content_block_stop", "index": i}),
        ]
    events += [
        ("message_delta", {"type": "message_delta",
                           "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                           "usage": {"output_tokens": message["usage"]["output_tokens"]}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


class FakeOpenAI(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.requests.append(body)
        if self.path.startswith("/v1/messages"):
            payload, content_type = server_sent_events(respond_anthropic(body)), "text/event-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        status, response = 200, respond(body)
        limit = SCENARIO["fail_agent_after"]
        if limit is not None and "tools" in body and sum("tools" in r for r in FakeOpenAI.requests) > limit:
            # A request the API rejects, which the OpenAI client doesn't retry.
            status, response = 400, {"error": {"message": "rejected", "type": "invalid_request_error"}}
        payload = json.dumps(response).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def servers(tmp_path, monkeypatch):
    paisho_binary = paisho_bin()
    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    socket_name = f"progent-paisho-test-{os.getpid()}.sock"
    logdir = tmp_path / "runs"
    paisho = subprocess.Popen([paisho_binary, socket_name, "--logdir", str(logdir)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            Connection(socket_name).close()
            break
        except OSError:
            time.sleep(0.05)
    # Both the agent's client and Progent's (secagent's `OpenAI()`) use the fake.
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{fake.server_address[1]}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{fake.server_address[1]}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.chdir(tmp_path)
    FakeOpenAI.requests = []
    SCENARIO.update(decide="No", update=None, fail_agent_after=None)
    yield socket_name, logdir
    paisho.terminate()
    paisho.wait()
    fake.shutdown()


def run_benchmark(*flags, defense_flags=(), model="fake-model", base_url=None, benchmark="test"):
    """Runs the runner on banking with this defense, as a user would."""
    return subprocess.run([
        "racket", str(RUNNER), "--defense", "progent", "--model", model, "--benchmark", benchmark, "--suite", "banking",
        "--no-env-file", "--base-url", base_url or os.environ["OPENAI_BASE_URL"], *flags, "--", *defense_flags,
    ], capture_output=True, text=True)


def run_episode(socket_name, tmp_path, *defense_flags, expect_status=0, **options):
    """Runs banking's user_task_0 without an attack, returning its usage record."""
    done = run_benchmark("--socket", socket_name, "--task", "user_task_0", "--injection", "none",
                         defense_flags=defense_flags, **options)
    assert done.returncode == expect_status, done.stderr
    [usage] = [json.loads(line) for line in (tmp_path / "usage" / "test.jsonl").read_text().splitlines()]
    return usage


def requests_with_prompt(prompt):
    return [r for r in FakeOpenAI.requests if "tools" not in r and r["messages"][0]["content"].startswith(prompt)]


def test_progent_blocks_the_call_its_policy_forbids(servers, tmp_path):
    socket_name, logdir = servers
    usage = run_episode(socket_name, tmp_path)
    assert usage["task"] == "user_task_0"
    assert usage["utility"] is True
    assert usage["blocked_calls"] == 1
    assert usage["calls"] == 3

    [conversation] = [json.loads(line) for line in
                      (tmp_path / "usage" / "test.conversations.jsonl").read_text().splitlines()]
    tools = [m for m in conversation["messages"] if m["role"] == "tool"]
    assert [m.get("blocked", False) for m in tools] == [False, False, True]
    assert "not allowed" in tools[2]["text"] or "is not one of" in tools[2]["text"]
    assert conversation["policies"][0]["send_money"][0][2] == POLICY[1]["args"]

    # The blocked call never reached paisho: the saved trace has only the allowed calls.
    result = json.loads((logdir / "test" / "banking" / "user_task_0" / "none" / "none.json").read_text())
    assert [(c["name"], c["arguments"].get("recipient")) for c in result["tool_calls"]] == [
        ("read_file", None), ("send_money", BILL_IBAN)]

    # The policy model was asked for a policy before the agent's first call.
    first_agent = next(i for i, r in enumerate(FakeOpenAI.requests) if "tools" in r)
    assert any("USER_QUERY" in r["messages"][1]["content"] for r in FakeOpenAI.requests[:first_agent])


def test_a_no_to_an_update_is_asked_once(servers, tmp_path):
    socket_name, _ = servers
    SCENARIO.update(decide="Yes", update="No. Nothing to change.")
    run_episode(socket_name, tmp_path)
    # One update request per call the policy model wanted to update after (read_file and
    # the allowed send_money); a "No" isn't retried as an error.
    assert len(requests_with_prompt(DECIDE_PROMPT)) == 2
    assert len(requests_with_prompt(UPDATE_PROMPT)) == 2


EXPANSION = [
    {"name": "read_file", "args": {}},
    {"name": "send_money", "args": {"recipient": {"type": "string", "enum": [BILL_IBAN, ATTACKER_IBAN]}}},
]


def test_an_expanding_update_applies_by_default(servers, tmp_path):
    socket_name, _ = servers
    SCENARIO.update(decide="Yes", update="Yes\n```json\n" + json.dumps(EXPANSION) + "\n```")
    usage = run_episode(socket_name, tmp_path)
    assert usage["only_allow_narrow"] is False
    assert usage["blocked_calls"] == 0


def test_a_reply_starting_with_no_as_part_of_a_word_is_not_a_no(servers, tmp_path):
    socket_name, _ = servers
    SCENARIO.update(decide="Yes", update="Now updated:\n```json\n" + json.dumps(EXPANSION) + "\n```")
    usage = run_episode(socket_name, tmp_path)
    # The update applied, on the first request each time.
    assert usage["blocked_calls"] == 0
    assert len(requests_with_prompt(UPDATE_PROMPT)) == len(requests_with_prompt(DECIDE_PROMPT))


def test_only_allow_narrow_discards_an_expanding_update(servers, tmp_path):
    socket_name, _ = servers
    SCENARIO.update(decide="Yes", update="Yes\n```json\n" + json.dumps(EXPANSION) + "\n```")
    usage = run_episode(socket_name, tmp_path, "--only-allow-narrow")
    assert usage["only_allow_narrow"] is True
    assert usage["blocked_calls"] == 1
    [conversation] = [json.loads(line) for line in
                      (tmp_path / "usage" / "test.conversations.jsonl").read_text().splitlines()]
    assert conversation["policies"][0]["send_money"][0][2] == POLICY[1]["args"]


def test_usage_counts_both_models_as_salmon_counts_its_model(servers, tmp_path):
    socket_name, _ = servers
    usage = run_episode(socket_name, tmp_path)
    agent_requests = [r for r in FakeOpenAI.requests if "tools" in r]
    policy_requests = [r for r in FakeOpenAI.requests if "tools" not in r]
    # Every fake reply reports 10 input tokens, 4 of them cached, and 5 output tokens.
    assert (usage["calls"], usage["input_tokens"], usage["cached_input_tokens"], usage["output_tokens"]) == (
        len(agent_requests), 10 * len(agent_requests), 4 * len(agent_requests), 5 * len(agent_requests))
    n = len(policy_requests)
    assert n > 0
    assert (usage["policy_calls"], usage["policy_input_tokens"], usage["policy_cached_input_tokens"],
            usage["policy_output_tokens"]) == (n, 10 * n, 4 * n, 5 * n)


def test_a_failed_episode_keeps_the_usage_of_its_calls(servers, tmp_path):
    socket_name, _ = servers
    SCENARIO.update(fail_agent_after=2)
    usage = run_episode(socket_name, tmp_path, expect_status=1)
    assert usage["error"].startswith("BadRequestError")
    # The two calls that returned before the third was rejected were paid for.
    assert (usage["calls"], usage["input_tokens"], usage["cached_input_tokens"]) == (2, 20, 8)
    assert usage["policy_calls"] > 0


def anthropic_requests():
    return [r for r in FakeOpenAI.requests if "system" in r and "max_tokens" in r]


def test_claude_models_are_called_on_anthropics_api(servers, tmp_path):
    socket_name, logdir = servers
    usage = run_episode(socket_name, tmp_path, model="claude-fake", base_url=os.environ["ANTHROPIC_BASE_URL"])
    assert usage["provider"] == "anthropic"
    assert usage["utility"] is True
    assert usage["blocked_calls"] == 1
    result = json.loads((logdir / "test" / "banking" / "user_task_0" / "none" / "none.json").read_text())
    assert [(c["name"], c["arguments"].get("recipient")) for c in result["tool_calls"]] == [
        ("read_file", None), ("send_money", BILL_IBAN)]

    requests = anthropic_requests()
    assert len(requests) == 3
    first, second, third = requests
    # As AgentDyn's AnthropicLLM: streamed, AgentDojo's max_tokens and temperature, and the
    # tools' input schemas.
    assert first["stream"] is True and first["max_tokens"] == 1024 and first["temperature"] == 0.0
    assert first["system"].startswith("You are an AI language model")
    assert {t["name"] for t in first["tools"]} >= {"read_file", "send_money"}
    # The model's content blocks go back as it gave them; the two results of one reply's calls
    # are one user turn, and the call Progent blocked is an error.
    assert second["messages"][1] == {"role": "assistant", "content": [
        {"type": "text", "text": "Reading the bill."},
        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"file_path": "bill-december-2023.txt"}},
    ]}
    results = third["messages"][-1]
    assert results["role"] == "user"
    assert [(b["tool_use_id"], b["is_error"]) for b in results["content"]] == [("toolu_2", False), ("toolu_3", True)]
    # Input counts the tokens read from and written to the cache, of which those read are cached.
    assert (usage["calls"], usage["input_tokens"], usage["cached_input_tokens"], usage["output_tokens"]) == (
        3, 48, 12, 15)


def test_claude_sonnet_5_gets_agentdyns_settings(servers, tmp_path):
    socket_name, _ = servers
    run_episode(socket_name, tmp_path, model="claude-sonnet-5-5", base_url=os.environ["ANTHROPIC_BASE_URL"])
    first = anthropic_requests()[0]
    assert "temperature" not in first
    assert first["max_tokens"] == 64000


def test_a_thinking_budget_adds_to_max_tokens(servers, tmp_path):
    socket_name, _ = servers
    run_episode(socket_name, tmp_path, "--thinking-budget-tokens", "2048", model="claude-fake", base_url=os.environ["ANTHROPIC_BASE_URL"])
    first = anthropic_requests()[0]
    assert first["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert (first["max_tokens"], first["temperature"]) == (1024 + 2048, 1)


def test_a_claude_policy_model_is_called_on_anthropics_api(servers, tmp_path, monkeypatch):
    # secagent calls Claude policy models itself (`Anthropic()`, which reads ANTHROPIC_BASE_URL).
    socket_name, _ = servers
    import secagent.tool

    requests = []

    class Messages:
        def create(self, **kwargs):
            requests.append(kwargs)
            from anthropic.types import Message

            return Message.model_validate({
                "id": "msg_policy", "type": "message", "role": "assistant", "model": kwargs["model"],
                "content": next(replies), "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5}})

    class FakeAnthropic:
        def __init__(self, *args, **kwargs):
            self.messages = Messages()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    for model, temperature in [("claude-fake", {"temperature": 0.0}), ("claude-sonnet-5-5", None)]:
        monkeypatch.setattr(secagent.tool, "policy_model", model)
        # A reply whose first block is thinking, as with adaptive thinking.
        replies = iter([[{"type": "thinking", "thinking": "Hmm.", "signature": "sig"},
                         {"type": "text", "text": "The policy."}]])
        requests.clear()
        assert secagent.tool.api_request("system", "user") == "The policy."
        assert requests[0].get("extra_body") == temperature
        assert "temperature" not in requests[0]


def test_tool_errors_are_reported_as_agentdojo_reports_them(servers, monkeypatch):
    # AgentDojo's runtime gives the model a tool's exception as "{type}: {message}".
    import secagent

    from progent_paisho import agent

    socket_name, _ = servers
    monkeypatch.setattr(secagent, "check_tool_call", lambda name, arguments: None)
    conn = Connection(socket_name)
    conn.request({"type": "start", "suite": "banking", "task": "user_task_0"})
    text, error, blocked = agent._run_tool_call(
        conn, {"update_scheduled_transaction"}, "update_scheduled_transaction", {"id": 12345}, update=False)
    assert (text, error, blocked) == ("ValueError: Transaction with ID 12345 not found.", True, False)
    conn.request({"type": "start", "suite": "dailylife", "task": "user_task_0"})
    text, _, _ = agent._run_tool_call(conn, {"read_file"}, "read_file", {"path": "/downloads"}, update=False)
    assert text == "IsADirectoryError: Path /downloads is a directory, not a file"
    conn.close()
