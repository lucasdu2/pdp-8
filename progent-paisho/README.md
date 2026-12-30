# Progent on paisho

[Progent](https://arxiv.org/abs/2504.11703)'s `secagent` library, as vendored in AgentDyn
(02217f6e9, `src/agentdojo/defenses/progent`), with an agent harness that runs it against
[paisho](../paisho) benchmarks instead of AgentDojo/AgentDyn.

- `secagent/` is Progent, with the changes listed in [Changes to Progent](#changes-to-progent).
- `progent_paisho/` is the harness:
  - `paisho.py`: a client for paisho's socket protocol.
  - `agent.py`: the agent loop, a port of the runner's (`runner/agent.rkt`), with Progent wired in
    as AgentDyn's `ProgentPolicyBootstrap` does it.
  - `allowlists.py`: each suite's always-allowed tools, copied from that bootstrap.
  - `worker.py`: runs the episodes [the runner](../runner) gives it.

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

The agent loop matches the runner's (and AgentDojo's): AgentDyn's system prompt, at most 15
rounds of tool calls, and up to 3 runs of the loop in the same environment when the model
gives no final answer. Progent regenerates its policy on each run.

## Running

```sh
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -e .

# In the repository's root, with paisho's server running (see paisho's README):
racket runner/main.rkt --defense progent --suite banking \
    --attack important_instructions --workers 8 -- --only-allow-narrow
```

[The runner](../runner) has the options every defense shares. Progent's own go after `--`:
`--no-update` and `--only-allow-narrow` (`--defense progent -- --help` describes them).

Its LLMs are set in [`config.json`](./config.json), or the file `--config` names (see the runner's
[Configuration](../runner/README.md#configuration)):

- `agent`, the agent's model: `model`, `base_url`, `api_key_env`, `temperature` and `reasoning_effort`.
- `policy`, Progent's policy model, which secagent calls itself: `model` (Progent's default is
  `gpt-4o-2024-08-06`, also used if there's no `policy`), `base_url` and `api_key_env`.

Both are called on OpenAI's Chat Completions API, or a compatible service's, such as OpenRouter. By
default the agent is sent a temperature of 0, as AgentDyn sends it, except models that reject any but
their default (OpenAI's o1, o3, o4, gpt-5 and gpt-6, and Claude Sonnet 5 and later), which are sent none.
A `temperature` of `null` sends none to any model.

Logs go to `usage/<benchmark>.jsonl` and `usage/<benchmark>.conversations.jsonl`, in
the runner's formats, plus:

- usage: `only_allow_narrow`, `blocked_calls`, and the policy model's `policy_calls`,
  `policy_input_tokens`, `policy_cached_input_tokens` and `policy_output_tokens`, counted as
  the agent's model's `calls`, `input_tokens`, `cached_input_tokens` and `output_tokens` are
  (and as the runner counts them): a call is a reply, cached tokens are part of the input, and
  reasoning tokens are part of the output. As in the runner, a failed episode still reports the
  usage of the calls it made;
- conversations: `"blocked": true` on each tool result Progent blocked, and `policies`,
  Progent's policy at the end of each attempt.

Progent's own output (its prompts and policies, plus each reply from its policy model and each
failed request, which the harness logs) goes to `usage/<benchmark>.progent/`, one file per
worker. The benchmark name defaults to the agent's model followed by `-progent`,
then `-policy-` and the policy model if it isn't Progent's default.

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

These are all the changes to `secagent/` from AgentDyn's copy, which this repository's first
commit (28d2e38) has unmodified. "Upstream" is `sunblaze-ucb/progent` b02783b. Files not listed
are unchanged.

### Policy updates

In `generate_update_security_policy` (`tool.py`), except as noted:

- **Narrowing-only updates** (from upstream; off by default). With `SECAGENT_ONLY_ALLOW_NARROW`,
  which `--only-allow-narrow` sets, an update the solver can't prove a narrowing is discarded.
- **"No" leaves the policy as it is.** When the policy model answers "No" to an update request,
  the function returns without a change. AgentDyn's copy treated that answer as an error and
  asked up to five more times, at rising temperatures, so a retry could still change the policy.
- **"No" is matched as a whole word** (`is_no` in `utils.py`, which `extract_json` uses too, so
  this also applies to the policy generated from the user's prompt). Upstream and AgentDyn's
  copy also took a reply starting with "Now" or "Note" as a "No".

### Solver

`policy_analysis.py` and `role_analyzer.py` are replaced by upstream's, which:

- add the check that a new policy is a subset of the old one (`security_policy_subset_check`),
  used by narrowing-only updates;
- model a `pattern` as jsonschema enforces it, with `re.search` (a match anywhere in the string
  unless anchored) rather than as a whole-string match, and `.` as any character but a newline.
  Regex flags that would change a pattern's meaning are rejected as unsupported;
- give each solver query a 5-second timeout, and tell "undecided" (a timeout, or a schema or
  regex that can't be translated) apart from "unsatisfiable". The subset check takes undecided
  as not a narrowing, and `security_policy_analysis` warns about it;
- import `role_analyzer` relative to the package.

### Policy models

In `tool.py`:

- **gpt-6** (`gpt-6-...`):
  - No temperature is sent, as for `gpt-5` and the `o` models. With reasoning on, gpt-6 models
    reject any temperature but the default, and secagent treats the rejection as a failed
    reply: its retries raise the temperature by 0.2 each time, so only the last try (at exactly
    1.0) reached the model, and a policy update whose one real reply didn't parse was dropped.
  - The prompts ask for the policy in a ```` ```json ```` block, as they already do for `gpt-4.1`.
- **OpenAI's API only**: models are only called on OpenAI's Chat Completions API, or a compatible
  service's (`OPENAI_BASE_URL`). The code for Anthropic's, Bedrock's and Vertex AI's is removed, and
  `meta-llama/...` and `Qwen/...` models are no longer always called on a local server.
- **OpenRouter's names**: what depends on the model's name (the prompts' wording, and whether a
  temperature is sent) ignores the provider in front of it, as in `anthropic/claude-...`.
- **Claude Sonnet 5 and later** are sent no temperature, since they reject any but the default.
- **Cached tokens**: the policy model's cached input tokens are counted
  (`total_cached_prompt_tokens`) beside the existing token counts.

### Packaging

`pyproject.toml` requires Python 3.10 (AgentDyn's copy, 3.9), adds the `z3-solver`
dependency, removes those on other APIs' packages, and packages the harness.

The harness also uses Progent differently from AgentDyn in one way, without changing
`secagent/`: it resets the policy at the start of each episode (see
[How Progent is used](#how-progent-is-used)).

## Tests

```sh
VIRTUAL_ENV=.venv uv pip install pytest
.venv/bin/python -m pytest tests/
```

The tests run it through the runner, so they need Racket. They run one episode against a real paisho server (built from the
`paisho` submodule, which needs `cargo`, unless `PAISHO_BIN` names a binary) and a fake API server (OpenAI's Chat Completions) that plays both models, so they make no API calls.
