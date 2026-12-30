# Prompt injection defenses, on [paisho](https://github.com/lucasdu2/paisho)
We vibe-port a few (8) pre-existing prompt injection defenses to use the paisho benchmark and interface instead of AgentDojo's. The point of this exercise is to simultaneously set a baseline for evaluation against existing defenses and demonstrate that it is relatively easy to plug defenses (even ones written in Haskell or Scala) into paisho.

The defenses we port are as follows:
- Progent
- CaMeL
- DRIFT
- ROPE
- TypeGuard/elba
- TACIT
- MELON
- ContrAgent

## Running
[The runner](./runner) runs paisho benchmarks with its own agent, or with any of the defenses ported so far. paisho is a [submodule](./paisho), at the commit the defenses were tested with:

```sh
git submodule update --init

# Start paisho's server, and leave it running:
(cd paisho && cargo run --release -- paisho.sock --logdir runs)

# In another terminal:
racket runner/main.rkt --defense progent --suite banking \
    --attack important_instructions --workers 8
```

`--defense` is `progent`, `camel` or, by default, `none`: the runner's own agent, undefended. Each has a `config.json` in its directory that sets its LLMs (`--config` names another). See [its README](./runner/README.md).

## Adaptive attacks
[`autodojo-paisho/`](./autodojo-paisho) is [AutoDojo](https://arxiv.org/abs/2606.15057)'s optimizer, which searches for injections that work against a given model and defense. The runner launches it with `--adaptive-attack autodojo`, and it writes attacks that paisho runs like any other. See [its README](./autodojo-paisho/README.md).
