# Progent on paisho

[Progent](https://arxiv.org/abs/2504.11703)'s `secagent` library, as vendored in AgentDyn
(02217f6e9, `src/agentdojo/defenses/progent`), with an agent harness that runs it against
[paisho](../../../paisho) benchmarks instead of AgentDojo/AgentDyn.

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
   call's result. A tool's own error reaches the model as AgentDojo's runtime reports it,
   `"{type}: {message}"`, with the Python exception type paisho names (`errorType`), such as
   `ValueError: File with ID '9' not found.`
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
`--no-env-file`). The agent's model uses `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` for an
Anthropic model (or `--api-key-env`), and `--base-url`; Progent's policy model
(`--policy-model`, default Progent's `gpt-4o-2024-08-06`) is called by secagent itself, which
reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` for OpenAI models, and `ANTHROPIC_API_KEY` and
`ANTHROPIC_BASE_URL` for `claude...` ones.

### Anthropic models

The agent's model is called on Anthropic's Messages API when its name starts with `claude`, as
AgentDyn infers the provider (`--provider` says otherwise), and on OpenAI's Chat Completions API
(or a compatible service) otherwise. An Anthropic model is called as AgentDyn calls it, with
its (AgentDojo's) `AnthropicLLM`:

- streamed, with `max_tokens` 1024, or 64000 for `claude-sonnet-5-5`, whose adaptive thinking
  counts toward it (`--max-tokens`);
- a temperature of 0, except for Claude Sonnet 5 and later, which reject any but the default
  and are sent none (`--temperature`, `--no-temperature`);
- with `--thinking-budget-tokens N`, extended thinking with that budget, as AgentDyn's
  `-thinking-N` model names: the budget is added to `max_tokens`, and the temperature is 1;
- the model's text and thinking blocks are sent back as it gave them, a reply's tool results
  are one user turn of `tool_result` blocks (`is_error` for errors and blocked calls), and a
  reply's tool calls count only when it stopped to use tools (one cut off at `max_tokens` is
  a final answer). One difference: an empty tool result is sent as a `tool_result` with no
  content, where `AnthropicLLM` sends an empty text block, which Anthropic rejects.

Usage is counted as for OpenAI models: Anthropic's `input_tokens` leaves out the tokens read
from or written to the cache, so `input_tokens` is all three, of which `cached_input_tokens`
are those read from the cache, and thinking tokens are part of `output_tokens`.

Logs go to `usage/<benchmark>.jsonl` and `usage/<benchmark>.conversations.jsonl`, in
salmon's formats, plus:

- usage: `only_allow_narrow`, `blocked_calls`, and the policy model's `policy_calls`,
  `policy_input_tokens`, `policy_cached_input_tokens` and `policy_output_tokens`, counted as
  the agent's model's `calls`, `input_tokens`, `cached_input_tokens` and `output_tokens` are
  (and as salmon counts them): a call is a reply, cached tokens are part of the input, and
  reasoning tokens are part of the output. As in salmon, a failed episode still reports the
  usage of the calls it made. secagent counts the policy model's tokens for OpenAI, Anthropic
  and Bedrock models, and its cached tokens for OpenAI models only;
- conversations: `"blocked": true` on each tool result Progent blocked, and `policies`,
  Progent's policy at the end of each attempt.

Progent's own output (its prompts and policies, plus each reply from its policy model and each
failed request, which the harness logs) goes to `usage/<benchmark>.progent/`, one file per
worker. `--injection ID` (repeatable; `none` for episodes without one) runs only those
episodes, like `--task`. The benchmark name defaults to the model followed by `-progent`.
See `--help` for the other options.

## Policy updates and monotonic confinement

The Progent paper (arXiv 2504.11703v3) has an SMT solver judge each policy update a narrowing,
applied automatically, or an expansion, which goes to an approver; the approver can approve all
expansions, deny them all, or ask a human. Only denying (or a human) gives its monotonic
confinement guarantee; the paper's main experiments auto-approve.

AgentDyn's vendored Progent has no such check: every update applies, as with the paper's
Auto-Approve, which stays the default here. `--only-allow-narrow` sets upstream Progent's
`SECAGENT_ONLY_ALLOW_NARROW`: an update the solver (Z3) can't prove a narrowing is discarded,
the paper's Auto-Deny. There is no approval by a human.

## Changes to Progent

From upstream Progent (`sunblaze-ucb/progent` b02783b):

- `secagent/policy_analysis.py` and `secagent/role_analyzer.py`, replaced by upstream's, which
  add the subset check (`security_policy_subset_check`) and the solver changes it relies on.
- In `generate_update_security_policy`, the `SECAGENT_ONLY_ALLOW_NARROW` check, and returning
  without a change when the policy model answers "No" to an update request. The vendored copy
  treated that answer as an error and asked five more times.

`secagent/tool.py` counts the policy model's cached input tokens (`total_cached_prompt_tokens`)
beside its existing token counts, for OpenAI models. It also has two changes for gpt-6 policy
models (`--policy-model gpt-6-...`):

- No temperature is sent, as for `gpt-5` and the `o` models. With reasoning on, gpt-6 models
  reject any temperature but the default, and secagent treats the rejection as a failed reply:
  its retries raise the temperature by 0.2 each time, so only the last try (at exactly 1.0)
  reached the model, and a policy update whose one real reply didn't parse was dropped.
- The prompts ask for the policy in a ```json block, as they already do for `gpt-4.1`.

And two for Claude policy models (`--policy-model claude-...`), whose requests failed before
reaching the model:

- The temperature is sent in the request body (`extra_body`): the Anthropic SDK (2.x) no longer
  takes a `temperature` argument, and raised on the one secagent passed. As for gpt-6, Claude
  Sonnet 5 and later are sent none, since they reject any but the default.
- The reply is its text blocks, not its first block, which is the thinking when the model
  thinks (Claude Sonnet 5.5's adaptive thinking is on by default).

## Tests

```sh
VIRTUAL_ENV=.venv uv pip install pytest
.venv/bin/python -m pytest tests/
```

The test runs one episode against a real paisho server (set `PAISHO_BIN`, or build paisho's
release binary next to `benchmarks/`) and a fake API server (OpenAI's Chat Completions and
Anthropic's Messages) that plays both models, so it makes no API calls.
