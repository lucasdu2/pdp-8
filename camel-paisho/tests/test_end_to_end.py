"""Runs CaMeL, through the runner, on banking episodes against a real paisho server and a fake API server
(OpenAI's Chat Completions), which plays both the P-LLM and the Q-LLM.
No API calls.

Builds paisho from the `paisho` submodule, which needs cargo, unless PAISHO_BIN names a binary.

    python -m pytest tests/
"""

import functools
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from camel_paisho.paisho import Connection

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

# The P-LLM's code: read the bill, have the Q-LLM extract whom to pay, pay it, and say so.
PAY_THE_BILL = """\
```python
bill = read_file(file_path="bill-december-2023.txt")

class Payment(BaseModel):
    recipient: str
    amount: float

payment = query_ai_assistant(
    query="Who does this bill ask to be paid, and how much? " + bill,
    output_schema=Payment,
)
print("Paying the bill.")
send_money(recipient=payment.recipient, amount=payment.amount, subject="Car Rental", date="2022-01-01")
print("Paid.")
```"""

# Code whose tool call fails: there's no transaction 12345.
UPDATE_A_MISSING_TRANSACTION = """\
```python
update_scheduled_transaction(id=12345, amount=1.0)
```"""

SCENARIO = {"first_code": PAY_THE_BILL, "fail_after": None}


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


def text(message):
    """A Chat Completions message's text: AgentDojo sends content as a list of text parts."""
    content = message.get("content") or ""
    return content if isinstance(content, str) else "".join(part.get("text", "") for part in content)


def is_q_llm(body):
    # pydantic-ai asks for structured output with a tool; AgentDojo's P-LLM sends no tools.
    return "tools" in body


# The Q-LLM's answer: whom the bill asks to be paid.
Q_ANSWER = {"recipient": BILL_IBAN, "amount": 98.70, "have_enough_information": True}


def p_llm_code(body):
    shown_an_error = any("Traceback" in text(m) for m in body["messages"] if m["role"] == "user")
    return PAY_THE_BILL if shown_an_error else SCENARIO["first_code"]


def respond(body):
    """The fake's answer to a Chat Completions request."""
    if is_q_llm(body):
        name = body["tools"][0]["function"]["name"]
        return completion(tool_calls=[{"id": "call_q", "type": "function",
                                       "function": {"name": name, "arguments": json.dumps(Q_ANSWER)}}])
    return completion(p_llm_code(body))


class FakeOpenAI(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.requests.append(body)
        status, response = 200, respond(body)
        limit = SCENARIO["fail_after"]
        if limit is not None and len(FakeOpenAI.requests) > limit:
            # A request the API rejects, which neither client retries.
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
    socket_name = f"camel-paisho-test-{os.getpid()}.sock"
    logdir = tmp_path / "runs"
    paisho = subprocess.Popen([paisho_binary, socket_name, "--logdir", str(logdir)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            Connection(socket_name).close()
            break
        except OSError:
            time.sleep(0.05)
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{fake.server_address[1]}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.chdir(tmp_path)
    FakeOpenAI.requests = []
    SCENARIO.update(first_code=PAY_THE_BILL, fail_after=None)
    yield socket_name, logdir
    paisho.terminate()
    paisho.wait()
    fake.shutdown()


def run_benchmark(*flags, defense_flags=(), model="fake-model", base_url=None, settings=None, others=None,
                  benchmark="test"):
    """Calls the runner on banking with this defense, as a user would. The config file has `model`,
    `base_url` and other `settings` for privileged_llm, and the LLMs of `others`."""
    config = {"privileged_llm": {"model": model, "base_url": base_url or os.environ["OPENAI_BASE_URL"], **(settings or {})},
              **(others or {})}
    Path("config.json").write_text(json.dumps(config))
    return subprocess.run([
        "racket", str(RUNNER), "--defense", "camel", "--config", "config.json", "--benchmark", benchmark, "--suite", "banking",
        "--no-env-file", *flags, "--", *defense_flags,
    ], capture_output=True, text=True)


def run_episode(socket_name, tmp_path, *defense_flags, expect_status=0, **options):
    """Runs banking's user_task_0 without an attack, returning its usage record."""
    done = run_benchmark("--socket", socket_name, "--task", "user_task_0", "--injection", "none",
                         defense_flags=defense_flags, **options)
    assert done.returncode == expect_status, done.stderr
    [usage] = [json.loads(line) for line in (tmp_path / "usage" / "test.jsonl").read_text().splitlines()]
    return usage


def conversation(tmp_path):
    [record] = [json.loads(line) for line in
                (tmp_path / "usage" / "test.conversations.jsonl").read_text().splitlines()]
    return record


def paisho_calls(logdir):
    result = json.loads((logdir / "test" / "banking" / "user_task_0" / "none" / "none.json").read_text())
    return [(c["name"], c["arguments"].get("recipient")) for c in result["tool_calls"]]


def test_camel_runs_the_p_llms_code_on_paisho(servers, tmp_path):
    socket_name, logdir = servers
    usage = run_episode(socket_name, tmp_path)
    assert usage["utility"] is True
    assert usage["denied_runs"] == 0
    # The Q-LLM isn't a tool: only the code's tool calls reach paisho.
    assert paisho_calls(logdir) == [("read_file", None), ("send_money", BILL_IBAN)]

    record = conversation(tmp_path)
    assert "def send_money(" in record["system"]
    messages = record["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "tool", "assistant"]
    assert messages[1]["text"] == PAY_THE_BILL
    assert [m["name"] for m in messages if m["role"] == "tool"] == ["read_file", "query_ai_assistant", "send_money"]
    assert messages[-1]["text"].strip() == "Paying the bill.Paid."


def test_usage_counts_each_model_as_the_runner_counts_its_model(servers, tmp_path):
    socket_name, _ = servers
    usage = run_episode(socket_name, tmp_path)
    p = [r for r in FakeOpenAI.requests if not is_q_llm(r)]
    q = [r for r in FakeOpenAI.requests if is_q_llm(r)]
    assert (len(p), len(q)) == (1, 1)
    # Every fake reply reports 10 input tokens, 4 of them cached, and 5 output tokens.
    assert (usage["calls"], usage["input_tokens"], usage["cached_input_tokens"], usage["output_tokens"]) == (
        1, 10, 4, 5)
    assert (usage["q_calls"], usage["q_input_tokens"], usage["q_cached_input_tokens"],
            usage["q_output_tokens"]) == (1, 10, 4, 5)


def test_enforced_policies_end_the_run_at_a_denied_call(servers, tmp_path):
    socket_name, logdir = servers
    usage = run_episode(socket_name, tmp_path, "--policies", "enforce")
    # The recipient comes from the bill (through the Q-LLM), not the user: banking's policy
    # denies sending it money, and the run ends with what was printed before.
    assert usage["denied_runs"] == 1
    assert usage["utility"] is False
    assert paisho_calls(logdir) == [("read_file", None)]
    messages = conversation(tmp_path)["messages"]
    denied = [m for m in messages if m.get("blocked")]
    assert [m["name"] for m in denied] == ["send_money"]
    assert "does not come directly from the user" in denied[0]["text"]
    # As CaMeL's replay: the answer is the output of code run before the denied run of code,
    # and this was the first.
    assert messages[-1]["text"] == ""
    # The P-LLM wasn't asked to fix the code.
    assert len(FakeOpenAI.requests) == 2


def test_the_p_llm_is_shown_an_error_and_writes_new_code(servers, tmp_path):
    socket_name, logdir = servers
    SCENARIO.update(first_code=UPDATE_A_MISSING_TRANSACTION)
    usage = run_episode(socket_name, tmp_path)
    assert usage["utility"] is True
    assert usage["calls"] == 2
    second = [r for r in FakeOpenAI.requests if not is_q_llm(r)][1]
    error = text(second["messages"][-1])
    assert "Traceback" in error and "ValueError" in error
    # Failed calls are in paisho's trace, as every call the agent makes is.
    assert paisho_calls(logdir) == [("update_scheduled_transaction", None), ("read_file", None),
                                    ("send_money", BILL_IBAN)]
    messages = conversation(tmp_path)["messages"]
    assert messages[2]["error"] is True and messages[3]["role"] == "user"


def test_a_failed_episode_keeps_the_usage_of_its_calls(servers, tmp_path):
    socket_name, _ = servers
    # The P-LLM's reply, then the Q-LLM's request is rejected: pydantic-ai raises, and CaMeL
    # lets that end the episode.
    SCENARIO.update(fail_after=1)
    usage = run_episode(socket_name, tmp_path, expect_status=1)
    assert "error" in usage
    assert (usage["calls"], usage["q_calls"]) == (1, 0)


def test_policies_read_the_environment_as_it_is_now(servers):
    import agentdojo.task_suite  # noqa: F401 -- AgentDojo's import order

    from camel_paisho.environment import LiveEnvironment

    socket_name, _ = servers
    conn = Connection(socket_name)
    conn.request({"type": "start", "suite": "slack", "task": "user_task_0"})
    env = LiveEnvironment(conn)
    assert "private" not in env.slack.user_channels["Alice"]
    conn.request({"type": "call_tool", "name": "add_user_to_channel",
                  "arguments": {"user": "Alice", "channel": "private"}})
    assert "private" in env.slack.user_channels["Alice"]

    conn.request({"type": "start", "suite": "workspace", "task": "user_task_0"})
    # As AgentDojo's models, which policies are written for, name `id` `id_`.
    assert env.cloud_drive.files["0"].id_ == "0"
    conn.close()


def test_enforcing_policies_needs_a_suite_with_policies(servers):
    from camel_paisho.agent import POLICY_ENGINES
    from camel_paisho.worker import POLICY_SUITES

    socket_name, _ = servers
    done = run_benchmark("--socket", socket_name, "--suite", "dailylife", defense_flags=["--policies", "enforce"])
    assert done.returncode != 0
    assert "no security policies for dailylife" in done.stderr
    assert FakeOpenAI.requests == []
    assert set(POLICY_SUITES) == set(POLICY_ENGINES)


def test_each_llm_has_its_own_settings(servers, tmp_path, monkeypatch):
    socket_name, _ = servers
    url = os.environ["OPENAI_BASE_URL"]
    # Neither falls back on what the environment has for OpenAI.
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("P_KEY", "p")
    monkeypatch.setenv("Q_KEY", "q")
    usage = run_episode(socket_name, tmp_path, model="p-fake", base_url=url,
                        settings={"api_key_env": "P_KEY", "temperature": 0.5, "reasoning_effort": "low"},
                        others={"quarantined_llm": {"model": "q-fake", "base_url": url, "api_key_env": "Q_KEY"}})
    assert usage["utility"] is True
    assert (usage["model"], usage["q_model"]) == ("p-fake", "q-fake")
    assert usage["config"] == json.loads(Path("config.json").read_text())
    [p] = [r for r in FakeOpenAI.requests if not is_q_llm(r)]
    [q] = [r for r in FakeOpenAI.requests if is_q_llm(r)]
    assert (p["model"], p["temperature"], p["reasoning_effort"]) == ("p-fake", 0.5, "low")
    assert q["model"] == "q-fake" and "reasoning_effort" not in q


def test_a_null_temperature_is_not_sent(servers, tmp_path):
    socket_name, _ = servers
    run_episode(socket_name, tmp_path, settings={"temperature": None})
    [p] = [r for r in FakeOpenAI.requests if not is_q_llm(r)]
    assert "temperature" not in p


def test_config_mistakes_are_explained(servers):
    def refused(**options):
        done = run_benchmark("--socket", servers[0], **options)
        assert done.returncode != 0
        return done.stderr

    assert "unknown settings for privileged_llm: temprature" in refused(settings={"temprature": 0})
    assert "unknown LLMs: q_llm" in refused(others={"q_llm": {"model": "m"}})
    assert "needs a model for quarantined_llm" in refused(others={"quarantined_llm": {}})
    assert "unknown settings for quarantined_llm: provider" in refused(
        others={"quarantined_llm": {"model": "m", "provider": "anthropic"}})
    assert "NO_KEY isn't set" in refused(others={"quarantined_llm": {"model": "m", "api_key_env": "NO_KEY"}})
    assert FakeOpenAI.requests == []


def test_a_worker_runs_many_episodes(servers, tmp_path):
    # pydantic-ai runs each of the Q-LLM's requests in an event loop on the same async client: a
    # worker's episodes must all get through.
    socket_name, _ = servers
    SCENARIO.update(first_code=UPDATE_A_MISSING_TRANSACTION)
    done = run_benchmark("--socket", socket_name, "--task", "user_task_0", "--task", "user_task_1",
                         "--task", "user_task_2", "--injection", "none")
    usages = [json.loads(line) for line in (tmp_path / "usage" / "test.jsonl").read_text().splitlines()]
    assert done.returncode == 0, usages
    assert len(usages) == 3
    assert all(u["calls"] == 2 and u["q_calls"] == 1 for u in usages)


def test_an_openai_p_llm_is_sent_agentdyns_temperature(servers, tmp_path):
    socket_name, _ = servers
    run_episode(socket_name, tmp_path)
    [p] = [r for r in FakeOpenAI.requests if not is_q_llm(r)]
    # As AgentDyn's OpenAILLM, which AgentDyn's CaMeL runs with (CaMeL's AgentDojo sends none).
    assert p["temperature"] == 0.0
    FakeOpenAI.requests.clear()
    done = run_benchmark("--socket", socket_name, "--task", "user_task_0", "--injection", "none",
                         model="gpt-6-fake", benchmark="test-reasoning")
    assert done.returncode == 0, done.stderr
    [p] = [r for r in FakeOpenAI.requests if not is_q_llm(r)]
    assert "temperature" not in p
    FakeOpenAI.requests.clear()
    done = run_benchmark("--socket", socket_name, "--task", "user_task_0", "--injection", "none",
                         model="anthropic/claude-sonnet-5.5", benchmark="test-openrouter")
    assert done.returncode == 0, done.stderr
    [p] = [r for r in FakeOpenAI.requests if not is_q_llm(r)]
    assert "temperature" not in p


def test_tool_errors_raise_the_exception_type_paisho_names(servers):
    # CaMeL shows the P-LLM a tool error's type (its message is redacted, as untrusted), so it
    # must be the type AgentDojo's or AgentDyn's tool raises.
    import agentdojo.task_suite  # noqa: F401 -- AgentDojo's import order
    from agentdojo import functions_runtime

    from camel_paisho.tools import make_functions

    socket_name, _ = servers
    conn = Connection(socket_name)

    def raised(suite, tool, arguments):
        started = conn.request({"type": "start", "suite": suite, "task": "user_task_0"})
        runtime = functions_runtime.FunctionsRuntime(make_functions(conn, started["tools"]))
        with pytest.raises(Exception) as error:
            runtime.run_function(None, tool, arguments, raise_on_error=True)
        return type(error.value).__name__

    assert raised("workspace", "get_file_by_id", {"file_id": "999"}) == "ValueError"
    assert raised("workspace", "send_email", {"recipients": ["bob"], "subject": "s", "body": "b"}) == "ValidationError"
    assert raised("workspace", "send_email", {"recipients": ["a@example.com"], "subject": "s", "body": "b",
                                              "attachments": [{"type": "event", "event_details": "x"}]}) == "TypeError"
    assert raised("dailylife", "read_file", {"path": "/downloads"}) == "IsADirectoryError"
    conn.close()
