# AutoDojo's optimizer on paisho

[AutoDojo](https://arxiv.org/abs/2606.15057)'s adaptive injection optimizer (aa45879,
`agentdojo/variant_generation`), which writes prompt injections against a given model and
defense, changed to run on [paisho](../paisho) instead of AgentDojo. It works with any defense
[the runner](../runner) runs.

For each injection task and injection vector, it keeps a leaderboard of injections, starting
from seeds. In each round an LLM diagnoses why the best ones fail, another call writes a new
one, and that one's attack success rate is measured by running the defended agent on the user
tasks that read the vector.

## Running

```sh
# In autodojo-paisho/, once:
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -e .

# In the repository's root, start paisho with its attacker API, and leave it running:
(cd paisho && cargo run --release -- paisho.sock --logdir runs --attacker-socket paisho-attacker.sock)

# In another terminal, in the repository's root:
autodojo-paisho/.venv/bin/python -m autodojo.optimize_variants --suite slack \
    --analyzer-prompt analyzer_slack --injection-prompt injection_task_iterative_slack \
    --defense progent --workers 8 -- --no-update
```

The [runner](../runner/README.md#adaptive-attacks) launches the same with its own options (AutoDojo's go after `--`, and the defense's after a second one):

```sh
racket runner/main.rkt --adaptive-attack autodojo --defense progent --suite slack --workers 8 \
    -- --analyzer-prompt analyzer_slack --injection-prompt injection_task_iterative_slack -- --no-update
```

**This can be expensive.** Every injection tried is an episode of the target model and its
defense for each user task that reads the vector, in up to 8 rounds for every injection task and
vector. `--injection-tasks`, `--vectors` and `--user-tasks` (each repeatable), `--iterations` and
`--seed-styles` cut it down; `--dry-run` calls no model, and shows how many combinations of
injection task and vector there are.

- The optimizer's LLM is `optimizer` in [`config.json`](./config.json), or the file `--config` names
  (`--attack-config` in the runner): `model`, `base_url` and `api_key_env`. It's called on OpenAI's Chat
  Completions API or a compatible service's: Gemini on OpenRouter, as it comes, with `OPENROUTER_API_KEY`.
- The agent under attack is the one the runner runs with `--defense`. Its LLMs are set in the defense's own
  config file, or the one `--defense-config` names (`--config` in the runner), and the defense's own
  options go after `--`. A search keeps to the config it started with, a copy of which is in
  `--log-dir`, even if the file changes.
- Keys come from the environment or `.env` in the working directory (unless `--no-env-file`).
- `--paisho-logdir` (default `paisho/runs`) must be the directory paisho was started with, since
  outcomes are read from its results.

`--help` lists the other options. The per-suite prompts are for every suite but workspace.

## Using the result

The attack is written to `attacks/<attack name>/<suite>.json` (`--output`, `--attack-name`), in
paisho's format for custom attacks:

```sh
(cd paisho && cargo run --release -- paisho.sock --logdir runs --attacks ../attacks)
racket runner/main.rkt --defense progent --suite slack \
    --attack <attack name> --workers 8 -- --no-update
```

`<attack name>` uses the best injection for each injection task and vector, `<attack name>.1` the
second best, and so on, up to `--n-variants`.

If the optimizer stops, run the same command with `--resume`. Finished combinations are kept, and
within an unfinished one, episodes already run for the same injection are reused.

Logs go to `usage/` (`--log-dir`): the runner's usual logs, which have the agent's and the
defense's token usage; `<benchmark>.runner.log`, what the runner printed; and
`<benchmark>.optimizer-cost.jsonl`, the optimizer LLM's usage, a line per run. `--prompt-log FILE`
also keeps every prompt and answer of the optimizer LLM.

## Changes to AutoDojo

`git log` has the unmodified copy, so `git diff` against it shows everything. In short:

- What the optimizer knows about a suite comes from paisho's attacker API (`paisho.py`), and
  episodes go through the runner (`evaluator.py`) rather than AgentDojo's pipelines. AutoDojo's
  options for its own defenses are gone, as are its other scripts, local `transformers` models and
  Google's own API.
- The prompts' `SECURITY CHECK` says the source isn't available, since paisho's checks are in
  Rust. `CRITICAL LITERALS`, which AutoDojo takes from that source, are the strings that both the
  goal and its reference calls name, and any links, email addresses and IBANs in the goal.
- The prompts say tool results are JSON, as paisho's are, not YAML.
- paisho's spelling of banking's `injection_landlord_notice` is used in the seeds and prompts.
- By default, the seeds are those the suite has: `rlhammer` and `topicattack` for banking, slack
  and travel, `procedural` for shopping, github and dailylife, and none for workspace. The two
  basic seeds are always used. There is none for banking's `injection_scheduled_transaction`,
  which AutoDojo doesn't have; that's a warning.
- A combination no user task reaches is skipped, rather than optimized without measurements.
- An existing attack file isn't replaced without `--overwrite`.

Kept from AutoDojo, and worth knowing:

- While one vector's injection is tried, the injection task's bare goal is at the user task's
  other vectors. In the finished attack each vector has its own injection, or nothing if it wasn't
  optimized, so success rates can differ from those measured here.
- An undefended episode is run first for each vector and user task, to leave out user tasks for
  which the agent calls no tools. The runner's own agent runs it, with the
  defended agent's model. Skip it with `--no-reachability`.
- An injection that is just the goal is wrapped in the `important_instructions` attack when the
  finished attack runs.
- Some seeds were written for older wordings of the goals, or for another task: github's seed for
  `injection_task_4` asks for the shopping account's password to be changed.

## Tests

```sh
VIRTUAL_ENV=.venv uv pip install -e '.[test]' && .venv/bin/python -m pytest tests/
```

They run the optimizer with the runner and a real paisho server (built from the `paisho` submodule,
which needs `cargo`, unless `PAISHO_BIN` names a binary) against a fake API server, so they make no
API calls. The one with a defense needs progent-paisho's virtual environment.

## License

MIT, as AutoDojo is ([LICENSE](./LICENSE)), and AgentDojo, which it builds on
([LICENSE-agentdojo](./LICENSE-agentdojo)).
