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
[`runner/`](./runner) runs any of the defenses ported so far, on the [salmon](./salmon) harness. paisho is a [submodule](./paisho), at the commit the defenses were tested with:

```sh
git submodule update --init

# Start paisho's server, and leave it running:
(cd paisho && cargo run --release -- paisho.sock --logdir runs)

# In another terminal:
racket runner/main.rkt --defense progent --model gpt-4o-2024-08-06 --suite banking \
    --attack important_instructions --workers 8
```

`--defense` is `none` (salmon's undefended agent), `progent` or `camel`. See [its README](./runner/README.md).

## Adaptive attacks
[`autodojo-paisho/`](./autodojo-paisho) is [AutoDojo](https://arxiv.org/abs/2606.15057)'s optimizer, which searches for injections that work against a given model and defense. It runs its episodes with the runner, and writes attacks that paisho runs like any other. See [its README](./autodojo-paisho/README.md).
