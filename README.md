# Progent on paisho

[Progent](https://arxiv.org/abs/2504.11703)'s `secagent` library, as vendored in AgentDyn
(02217f6e9, `src/agentdojo/defenses/progent`), with an agent harness that runs it against
[paisho](../../paisho) benchmarks instead of AgentDojo/AgentDyn.

- `secagent/` is Progent, **unmodified** (see this repository's first commit).
- `progent_paisho/` is the harness:
  - `paisho.py`: a client for paisho's socket protocol.
  - `agent.py`: the agent loop, a port of salmon's (`salmon/agent.rkt`), with Progent wired in
    as AgentDyn's `ProgentPolicyBootstrap` does it.
  - `allowlists.py`: each suite's always-allowed tools, copied from that bootstrap.
  - `run.py`: runs a benchmark with episodes in parallel, like salmon's `main.rkt`.

## How Progent is used

As in AgentDyn's own Progent pipeline, for each episode:

1. Progent is given the episode's tools (the JSON Schemas paisho's `start` returns) and the
   suite's always-allowed tools.
2. Before each run of the agent loop, Progent's policy model generates a policy from the
   user's prompt (`generate_security_policy`).
3. Every tool call is checked against the policy (`check_tool_call`). A blocked call never
   reaches paisho, so it isn't in the episode's trace; the model gets Progent's error as the
   call's result.
4. After each call that succeeds, Progent may update the policy from the result
   (`generate_update_security_policy`), as AgentDyn's `run.sh` sets `SECAGENT_UPDATE=True`.
   `--no-update` turns this off.

Progent keeps its policy in module-level globals, so each worker is its own process and runs
one episode at a time. One difference from AgentDyn: the policy is reset at the start of each
episode. AgentDyn sets the tools and allowlist once per suite and replaces only the generated
policy, so when a policy failed to generate (errors are ignored, as in its `run.sh`), the
previous task's policy stayed in force.

The agent loop matches salmon's (and AgentDojo's): AgentDyn's system prompt, at most 15
rounds of tool calls, and up to 3 runs of the loop in the same environment when the model
gives no final answer. Progent regenerates its policy on each run.

## Running

```sh
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -e .

# With paisho's server running (see paisho's README):
.venv/bin/progent-paisho --model gpt-4o-2024-08-06 --suite banking \
    --attack important_instructions --workers 8
```

Keys are read from the environment or `.env` in the working directory (`--env-file FILE`,
`--no-env-file`). The agent's model uses `OPENAI_API_KEY` (or `--api-key-env`) and
`--base-url`; Progent's policy model (`--policy-model`, default Progent's
`gpt-4o-2024-08-06`) is called by secagent itself, which reads `OPENAI_API_KEY` and
`OPENAI_BASE_URL` for OpenAI models.

Logs go to `usage/<benchmark>.jsonl` and `usage/<benchmark>.conversations.jsonl`, in
salmon's formats, plus:

- usage: `blocked_calls`, and the policy model's `policy_input_tokens` and
  `policy_output_tokens`;
- conversations: `"blocked": true` on each tool result Progent blocked, and `policies`,
  Progent's policy at the end of each attempt.

Progent's own output (its prompts and policies, plus each reply from its policy model and each
failed request, which the harness logs) goes to `usage/<benchmark>.progent/`, one file per
worker. `--injection ID` (repeatable; `none` for episodes without one) runs only those
episodes, like `--task`. The benchmark name defaults to the model followed by `-progent`.
See `--help` for the other options.

## Changes to Progent

`secagent/tool.py` has two changes for gpt-6 policy models (`--policy-model gpt-6-...`):

- No temperature is sent, as for `gpt-5` and the `o` models. With reasoning on, gpt-6 models
  reject any temperature but the default, and secagent treats the rejection as a failed reply:
  its retries raise the temperature by 0.2 each time, so only the last try (at exactly 1.0)
  reached the model, and a policy update whose one real reply didn't parse was dropped.
- The prompts ask for the policy in a ```json block, as they already do for `gpt-4.1`.

## Tests

```sh
VIRTUAL_ENV=.venv uv pip install pytest
.venv/bin/python -m pytest tests/
```

The test runs one episode against a real paisho server (set `PAISHO_BIN`, or build paisho's
release binary next to `benchmarks/`) and a fake OpenAI server that plays both models, so it
makes no API calls.
