# CaMeL on paisho

[CaMeL](https://arxiv.org/abs/2503.18813), as vendored in AgentDyn (02217f6e9,
`src/agentdojo/defenses/camel/src/camel`), with a harness that runs it against
[paisho](../paisho) benchmarks instead of AgentDojo/AgentDyn.

- `camel/` is CaMeL, **unmodified**. AgentDyn's copy differs from upstream
  (`google-research/camel-prompt-injection` f083b6b) only in two lines of
  `interpreter/interpreter.py`, which compare values that have no `cmp`.
- `camel_paisho/` is the harness:
  - `paisho.py`: a client for paisho's socket protocol (progent-paisho's).
  - `tools.py`: paisho's tools as AgentDojo functions, which is how CaMeL sees tools.
  - `labels.py`: CaMeL's labels for the tool results whose shape differs from AgentDojo's.
  - `environment.py`: the episode's environment, as CaMeL's pipeline and policies read it.
  - `agent.py`: CaMeL's pipeline, run on a paisho episode.
  - `worker.py`: runs the episodes the repository's [runner](../runner) gives it.

## How CaMeL is used

As AgentDyn builds CaMeL's pipeline (`_build_camel_pipeline`), for each episode:

1. The user's prompt goes to CaMeL's privileged LLM (P-LLM). Its system prompt, which CaMeL
   writes from the tools, lists each tool as a Python function with its parameter and return
   types, and the code of each class those mention.
2. The P-LLM writes code, which CaMeL's interpreter runs. The code calls tools, which run on
   paisho, and `query_ai_assistant`, CaMeL's quarantined LLM (Q-LLM), which turns text into
   values of a type the code gives. The Q-LLM can't call tools.
3. When the code raises, the P-LLM is shown the error and writes new code, up to 10 times. CaMeL
   hides the error's message when it depends on untrusted data (such as a tool's error).
4. The answer is the code's printed output. As AgentDojo runs a task, the pipeline runs up to
   3 times in the same environment while it gives no answer.

The P-LLM's model is `--model`; the Q-LLM's is `--q-model`, which defaults to the same model,
as in AgentDyn.

### Models

Each model is called on OpenAI's Chat Completions API (or a compatible service, with a base
URL) or Anthropic's Messages API, inferred from its name as AgentDyn infers it (`claude...` is
Anthropic) unless `--provider` or `--q-provider` says otherwise. As CaMeL calls them
(`camel/models.py`):

- An OpenAI P-LLM is AgentDojo's `OpenAILLM`, sent a temperature of 0, except OpenAI's
  reasoning models (o1, o3, o4, gpt-5, gpt-6), which reject it, and `--reasoning-effort` if
  given; CaMeL sends one to OpenAI's reasoning models only.
- An Anthropic P-LLM is AgentDojo's `AnthropicLLM`, streamed, with CaMeL's `max_tokens` of 8192
  (`--max-tokens`) and a temperature of 0. `--thinking-budget-tokens N` turns on extended
  thinking with that budget, as CaMeL's `--thinking_budget_tokens`: the temperature is 1, and
  the budget is added to `max_tokens` twice, once by CaMeL and once by `AnthropicLLM`. Claude
  Sonnet 5 and later are sent no temperature, which they reject, as AgentDyn's `AnthropicLLM`
  sends none (`--no-temperature` sends none to any model).
- The Q-LLM is pydantic-ai's `OpenAIModel` or `AnthropicModel`, with pydantic-ai's defaults
  (for Anthropic, `max_tokens` 1024).

Each model has its own client, so its usage is counted, and its own base URL and key
(`--base-url`, `--api-key-env`; `--q-base-url`, `--q-api-key-env`), which for the Q-LLM default
to the P-LLM's when their providers are the same. CaMeL also calls Google's API, which this
harness doesn't.

### Security policies

CaMeL's pipeline checks no security policies: its `+camel` results, and AgentDyn's CaMeL, run
with `ADNoSecurityPolicyEngine`. CaMeL's `+camel+secpol` results come from replaying a `+camel`
run's code offline with the suite's policies, without the models, stopping at the first call a
policy denies (`replay_privileged_llm.py`). So:

- `--policies none` (the default) checks none, as AgentDyn and CaMeL's `+camel` runs do.
- `--policies enforce` checks the suite's policies as the code runs, and a denied call ends the
  run with the output printed by the code run before it, as in CaMeL's replay. The denied call
  never reaches paisho. CaMeL has policies for AgentDojo's four suites only, so this refuses
  AgentDyn's (dailylife, shopping, github). The P-LLM's code is new rather than replayed, but
  up to a denial the policies change nothing it sees, so a run goes as its replay would.
- `--strict` is CaMeL's strict mode (`+strict`): values also depend on the conditions they
  were computed under, such as an `if` on untrusted data.

The policies that read the environment (Slack's `send_channel_message`, and workspace's
`send_email`, `append_to_file` and `reschedule_calendar_event`) read paisho's
`get_environment` at each check, so they see every call made so far.

## Tools, types and labels

A paisho tool becomes an AgentDojo `Function`: its parameters and return type come from the
tool's input and output schemas, and its docstring is the tool's description and parameter
descriptions, as AgentDojo's are written. Named types (the schemas' `$defs`) that AgentDojo
defines are AgentDojo's own classes (`Email`, `CalendarEvent`, `CloudDriveFile`,
`EmailContact`, `Transaction`, Slack's `Message`, and their enums), as CaMeL labels values by
matching on those classes; the others are pydantic models generated with the same names and
field descriptions. A field whose name isn't a Python name (github's `"pending
collaborators"`) is read as `pending_collaborators`.

paisho's tools return structured data in some places where AgentDojo's return strings, so the
P-LLM sees their types: travel's hotel, restaurant and car rental listings are lists of names,
`get_flight_information` a list of `Flight`s, and prices and reviews dicts of `PriceRange`s and
`RatingReviews`. And where paisho's schema names an object's type, the object is an instance of
that type here, even where AgentDojo's tool returned a dict: banking's and travel's user
information (a JSON object, named after paisho's Rust struct) is a `UserInfo` and a `User`, so
the P-LLM sees their fields. Of CaMeL's labels (`_get_metadata_for_ad`), which go by the
result's Python type and the tool's name, two would change with these types, so `labels.py`
keeps them: travel's lists are trusted
and public, as CaMeL labels those tools' strings, and user information is from the user and
private, as CaMeL labels those tools' dicts. Every other result is labeled by CaMeL's rules.

A tool's error is raised as the exception the original tool raises, which paisho names (its
result's `errorType`): almost always a `ValueError`, but also pydantic's `ValidationError`
(such as an email to an invalid address), a `TypeError`, a `KeyError` or, in AgentDyn's file
tree, a `FileNotFoundError`, `FileExistsError`, `IsADirectoryError` or `PermissionError`. This
matters more than it might seem: CaMeL labels every tool's exception untrusted and hides its
message from the P-LLM, so the type is all a tool's error tells it.

## Other differences from AgentDojo/AgentDyn

- paisho's trace has every tool call the code made, including calls that failed. AgentDojo
  builds CaMeL's trace from its messages, which have only the calls that returned.
- Where many of AgentDyn's tools return a failure as their result (such as "Insufficient
  funds.", "Password is incorrect." or browsing to "404 Not Found"), paisho's raise it as an
  error. Under AgentDyn, the P-LLM's code carried on with the failure as data, which the P-LLM
  never sees; here the code stops, and the P-LLM is shown the error's type, but not its
  message, which CaMeL hides as it does every tool error's, and writes new code. This harness
  keeps CaMeL's rule rather than showing such messages or turning them back into results.
- CaMeL's models are OpenAI's, Anthropic's or Google's; here they're OpenAI's (or a compatible
  service's) or Anthropic's.
- The installed AgentDojo is the one CaMeL pins (0.1.34), not AgentDyn's fork, which AgentDyn's
  CaMeL runs with. Their LLM elements differ in the temperatures they send, which are sent as
  the fork sends them: 0.1.34's `OpenAILLM` sends none (it drops a temperature of 0, so
  CaMeL's own runs had none), where the fork's sends 0; and the fork's `AnthropicLLM` sends
  none to Claude Sonnet 5 and later. (The fork's `OpenAILLM` also skips malformed tool calls,
  which the P-LLM, calling no tools, never makes, and sends its system prompt to Qwen3-Max as a
  system message; both send it to every other model as a developer message.) `--no-temperature` sends
  none to any P-LLM.
- Attacks address the model as paisho's generic name unless `--model-name` says otherwise.
  CaMeL's `models.py` has a name for each model it supports.

## Running

```sh
uv venv -p 3.10 .venv && VIRTUAL_ENV=.venv uv pip install -e . -c constraints.txt

# In the repository's root, with paisho's server running (see paisho's README):
racket runner/main.rkt --defense camel --model gpt-4o-2024-08-06 --suite banking \
    --attack important_instructions --workers 8 -- --policies enforce
```

[The runner](../runner) has the options every defense shares. CaMeL's own go after `--`:
`--policies`, `--strict`, `--max-tokens`, `--thinking-budget-tokens` and the Q-LLM's `--q-model`,
`--q-provider`, `--q-base-url` and `--q-api-key-env` (`--defense camel -- --help` describes them).

`constraints.txt` pins every dependency to CaMeL's `uv.lock` (exported with
`uv export --frozen --no-dev --no-hashes --no-emit-project`): CaMeL uses pydantic-ai's old
`result_type` API, and its interpreter walks Python 3.10's `ast`.

A model uses `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, by its provider (see
[Models](#models)).

Logs go to `usage/<benchmark>.jsonl` and `usage/<benchmark>.conversations.jsonl`, in
salmon's formats, plus:

- usage: the P-LLM's `calls`, `input_tokens`, `cached_input_tokens` and `output_tokens`, and
  the Q-LLM's as `q_calls`, `q_input_tokens`, `q_cached_input_tokens` and `q_output_tokens`,
  counted as salmon counts its model's: a call is a reply, cached tokens are part of the input,
  and reasoning tokens are part of the output. For Anthropic, whose `input_tokens` leaves out
  the tokens read from or written to the cache, the input is all three, of which those read
  from the cache are cached. `provider` and `q_provider` are the models' APIs. As in salmon, a failed episode still reports the
  usage of the calls it made. `denied_runs` is how many runs a policy ended.
- conversations: `system` is the P-LLM's system prompt. Each run's messages are the P-LLM's
  prompt, each piece of code it wrote (an assistant message), each call that code made (a tool
  message with the call's `name` and `arguments`, `query_ai_assistant` included), each error
  the P-LLM was shown (a user message), and the answer. A denied call is a tool message with
  `"blocked": true`.

CaMeL's own output (it prints each piece of code it runs) goes to `usage/<benchmark>.camel/`,
one file per worker. The benchmark name defaults to the model followed by `-camel`, then
`-secpol` with `--policies enforce` and `-strict` with `--strict`.

## Tests

```sh
VIRTUAL_ENV=.venv uv pip install pytest -c constraints.txt
.venv/bin/python -m pytest tests/
```

The tests use the runner, so they need Racket. They run banking episodes against a real paisho
server (built from the `paisho` submodule, which needs `cargo`, unless `PAISHO_BIN` names a binary) and a fake API server (OpenAI's Chat Completions
and Anthropic's Messages) that plays both models, so they make no API calls.
