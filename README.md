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
