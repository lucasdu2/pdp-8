# Runner

Runs [paisho](../paisho) benchmarks with one of the [defenses](#defenses) in this repository or, by
default, with a bare agent of its own that has none. It also launches [adaptive
attacks](#adaptive-attacks) against any of them.

The bare agent follows AgentDojo's (and AgentDyn's) undefended harness: AgentDyn's system prompt, the
user's prompt, then up to 15 rounds in which every tool call of the model's reply is run and
its result sent back.

- `paisho.rkt`: a client for paisho's socket protocol.
- `llm.rkt`: a provider-neutral conversation and the interface model adapters implement.
- `openai.rkt`: an adapter for OpenAI's Chat Completions API with native tool calling. Its
  base URL is configurable, so it also works with OpenAI-compatible services (OpenRouter,
  vLLM, ...).
- `responses.rkt`: an adapter for OpenAI's Responses API (`"api": "responses"`), for models
  that only take tools with reasoning through it, such as gpt-6-luna. Requests are
  stateless, and the model's reasoning is sent back on later turns in encrypted form.
- `agent.rkt`: the agent loop.
- `env.rkt`: reads `.env` files.
- `benchmark.rkt`: runs a benchmark's episodes in parallel and logs them, whatever runs each one.
- `defenses.rkt`: the defenses `--defense` chooses from, and `python-worker.rkt`: the adapter for
  those written in Python.
- `adaptive-attacks.rkt`: the attacks `--adaptive-attack` chooses from.
- `main.rkt`: the command.

```sh
# In the repository's root: start the server.
(cd paisho && cargo run --release -- paisho.sock --logdir runs)

# In another terminal, in the repository's root (the API key is read from OPENAI_API_KEY;
# see below for .env files and other models):
racket runner/main.rkt --suite slack \
    --attack important_instructions --attack tool_knowledge --workers 8
```

`--task` and `--injection` (`none` for episodes without one) choose episodes. Running the same
command again resumes the benchmark.

Each episode run appends a line to `usage/<benchmark>.jsonl` with the episode, its utility
and security (or its error, since a failed episode's calls are paid for too) and the tokens
its model calls used: `calls`, `input_tokens`, `cached_input_tokens` (the part of the input
served from the provider's prompt cache) and `output_tokens`. A resumed run appends to the
same file, and the run's totals are printed at the end. Use `--usage-log FILE` to write it
elsewhere, or `--no-usage-log` to skip it (and `--log-dir` to put all logs somewhere other than
`usage/`).

Each finished episode also appends a line to `usage/<benchmark>.conversations.jsonl` with
the episode, the system prompt and the whole conversation: the user's prompt, the model's
replies (text and tool calls) and the tool results. paisho's saved results hold only the
final answer and the tool calls, so this is where text from earlier turns is kept. An episode
rerun because the model gave no final answer logs its last attempt as `messages` and the
others, oldest first, as `earlier_attempts`; reruns continue in the same environment, so
what an earlier attempt did counts towards the result. A failed episode logs nothing. Use
`--conversation-log FILE` to write it elsewhere, or `--no-conversation-log` to skip it.

The runner reads `.env` in the working directory, if there is one, for the variables the shell
doesn't set, so a variable set in the shell wins. Each line is `NAME=value`, optionally
preceded by `export`; `#` starts a comment. Use `--env-file FILE` to read another file, or
`--no-env-file` to read none.

See `--help` for the other options.

## Configuration

Which LLMs a defense or adaptive attack needs, and where they are, is set in its config file rather
than by the runner's options: `config.json` in its directory, or another named with `--config` (or
`--attack-config` for the adaptive attack). Each is a JSON object with an object for each LLM:

| | LLMs |
|---|---|
| [`runner/config.json`](./config.json) (`--defense none`) | `agent` |
| [`progent-paisho/config.json`](../progent-paisho/config.json) | `agent`, `policy` |
| [`camel-paisho/config.json`](../camel-paisho/config.json) | `privileged_llm`, `quarantined_llm` |
| [`autodojo-paisho/config.json`](../autodojo-paisho/config.json) (`--adaptive-attack autodojo`) | `optimizer` |

Every LLM has a `model`, as its provider names it, and can have a `base_url` and an `api_key_env`,
the environment variable that holds its API key (not the key itself). By default they're OpenAI's, with
`OPENAI_API_KEY`.

Every LLM in this repository is called on OpenAI's API, or a service compatible with it. For models from
elsewhere, such as Claude or Gemini, use OpenRouter: `"base_url": "https://openrouter.ai/api/v1"`,
`"api_key_env": "OPENROUTER_API_KEY"` and OpenRouter's name for the model. The defenses' READMEs list the other settings each takes. For example, CaMeL with
its two LLMs in different places:

```json
{
  "privileged_llm": {
    "model": "gpt-4o-2024-08-06"
  },
  "quarantined_llm": {
    "model": "google/gemini-2.5-flash",
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY"
  }
}
```

The runner's own agent also takes:

- `api`: `chat` (Chat Completions, the default) or `responses`.
- `temperature`: 0 by default with `chat`, and none with `responses`. `null` sends none, for models that
  reject one.
- `reasoning_effort`: the model's by default, with either API. `"none"` turns reasoning off, which
  gpt-6-luna needs in order to take tools through Chat Completions.

Unknown settings are refused. A benchmark's default name has its models but not their other settings, so
give a `--benchmark` name when only those change: otherwise the runner resumes the benchmark run with
the old ones. Each line of the logs has the `config` it ran with. `--describe` checks the config and
options and prints what they come to, without running anything.

## Defenses

```sh
racket runner/main.rkt --defense progent --suite banking \
    --attack important_instructions --workers 8

# Several, one after another:
racket runner/main.rkt --defense none --defense progent --defense camel \
    --suite banking --attack important_instructions --workers 8

# A defense's own options go after `--`:
racket runner/main.rkt --defense camel --suite banking -- --policies enforce
racket runner/main.rkt --defense camel -- --help
```

| `--defense` | |
|---|---|
| `none` (default) | the runner's own agent, undefended, on OpenAI's API or a compatible one |
| `progent` | [Progent](../progent-paisho) |
| `camel` | [CaMeL](../camel-paisho) |

Each needs its virtual environment (see its README); the runner's own agent needs only Racket. Each
defense's results are a paisho benchmark of their own, named after the model, the defense and its
options (or `--benchmark`). The logs are those above, plus `defense` and what the defense adds, and
the defense's own output is in `usage/<benchmark>.<defense>/`, one file per worker,
beside a copy of the config that the workers read.

To add a defense, list it in `defenses.rkt`, with its adapter: what runs one of its episodes on
paisho, speaking paisho's protocol itself. The runner only gives it episodes and logs what it returns
(see `run-episodes` in `benchmark.rkt`). For one written in Python, `python-worker.rkt` is most of
the adapter: the defense provides a module that reads episodes and prints results, such as
`progent_paisho/worker.py`.

## Adaptive attacks

`--adaptive-attack autodojo` runs [AutoDojo's optimizer](../autodojo-paisho), which searches for
injections that work against the model and defense, instead of a benchmark. paisho must be started with
its attacker API, and AutoDojo needs its virtual environment (see its README).

```sh
(cd paisho && cargo run --release -- paisho.sock --logdir runs --attacker-socket paisho-attacker.sock)

# AutoDojo's own options go after `--`, and the defense's after a second `--`:
racket runner/main.rkt --adaptive-attack autodojo --defense progent \
    --suite slack --workers 8 \
    -- --iterations 4 --analyzer-prompt analyzer_slack --injection-prompt injection_task_iterative_slack \
    -- --no-update
racket runner/main.rkt --adaptive-attack autodojo -- --help
```

AutoDojo decides which injection to try next from how the last ones did, and asks the runner for a batch of
episodes each time. `--workers` is how many of a batch's episodes run in parallel; the defense's processes
are kept for the whole search.

**This can be expensive**: each injection tried is an episode for every user task that could read it.
`--task`, `--injection` and AutoDojo's `--iterations` and `--vectors` cut it down.

Before the first `--`, options mean what they do for a benchmark: `--config` is the config file of the
defense under attack. `--attack-config` is AutoDojo's, which sets the LLM that writes the injections (by
default Gemini on OpenRouter, with `OPENROUTER_API_KEY`). `--attack` and the options for single log
files aren't accepted.

The attack found is written to `attacks/`; [AutoDojo's README](../autodojo-paisho/README.md#using-the-result)
says how to run it.

## Tests

Tests use a fake OpenAI server on localhost and a real paisho server built from the
`paisho` submodule, so they make no API calls:

```sh
raco test runner/tests/
```

`test-defenses.rkt` also needs the defenses' virtual environments. `--adaptive-attack` is tested in
`autodojo-paisho`; each defense has tests of its
own too, which run it through the runner.
