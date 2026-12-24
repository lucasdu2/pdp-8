# Runner

Runs paisho benchmarks with the defenses in this repository, chosen with `--defense` as in
AgentDyn. It's built on [salmon](../salmon)'s harness: salmon's `benchmark.rkt` runs the episodes in parallel and writes
the logs. It needs Racket, and each defense's virtual environment (see the defense's README).

```sh
# In the repository's root, with paisho's server running (see the root README):
racket runner/main.rkt --defense progent --model gpt-4o-2024-08-06 --suite banking \
    --attack important_instructions --workers 8

# Several defenses, one after another:
racket runner/main.rkt --defense none --defense progent --defense camel \
    --model gpt-4o-2024-08-06 --suite banking --attack important_instructions --workers 8

# A defense's own options go after `--`:
racket runner/main.rkt --defense camel --model gpt-4o-2024-08-06 --suite banking -- --policies enforce
racket runner/main.rkt --defense camel -- --help
```

| `--defense` | |
|---|---|
| `none` (default) | salmon's undefended agent, on OpenAI's API or a compatible one |
| `progent` | [Progent](../progent-paisho) |
| `camel` | [CaMeL](../camel-paisho) |

`--task` and `--injection` (`none` for episodes without one) choose episodes. API keys come from
the environment or `.env` in the working directory (`--env-file FILE`, `--no-env-file`). Running
the same command again resumes the benchmark. See `--help` for the other options.

Each defense's results are a paisho benchmark of their own, named after the model, the defense
and its options (or `--benchmark`). In `usage/` (or `--log-dir`):

- `<benchmark>.jsonl` has each episode's outcome and token usage, and
  `<benchmark>.conversations.jsonl` its conversation, in salmon's formats, plus `defense` and what
  the defense adds (see its README);
- `<benchmark>.<defense>/` has the defense's own output, one file per worker.

## Adding a defense

`defenses.rkt` lists the defenses. Each has its own adapter, which runs its episodes on paisho,
speaking paisho's protocol itself; the runner only gives it episodes and logs what it returns (see
`run-episodes` in salmon's `benchmark.rkt`). `python-worker.rkt` is for those written in Python:
the defense provides a module that reads episodes and prints results, such as
`progent_paisho/worker.py`.

## Tests

```sh
raco test runner/tests/
```

They use a real paisho server (built from the `paisho` submodule, which needs `cargo`, unless
`PAISHO_BIN` names a binary) and a fake API server, so they make no API
calls. Each defense's own tests run it through the runner too.
