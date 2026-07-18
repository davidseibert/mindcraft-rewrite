# Mindcraft — Python brain rewrite

A fork of [**Mindcraft**](https://github.com/kolbytn/mindcraft) — the framework for building
LLM agents that play Minecraft — in which I rewrote the agent's **"brain"** from JavaScript to
**Python** for type safety and testability, and split the system into a **body / brain**
architecture across a socket bridge.

> This is a personal learning project. The Minecraft-facing **body** and most of the framework
> are the upstream Mindcraft project, under its original MIT license (see
> [LICENSE](LICENSE), © 2024 Kolby Nottingham). What's mine in this fork is the Python brain
> and the body/brain split.

## What this fork changes

- Ported the reasoning / decision layer **JS → Python** (PydanticAI, pydantic-evals, Logfire)
  for a typed, testable agent loop.
- Split the agent into a **body** (the original JS Mineflayer client) and a **brain** (the new
  typed Python service), communicating over a socket bridge — so the game interface and the
  reasoning layer can evolve independently.
- Typed tool-calling loop, structured task definitions, and tests around the migrated brain.

## Credit

Upstream: **Mindcraft** by Kolby Nottingham and contributors —
<https://github.com/kolbytn/mindcraft>. All credit for the original framework is theirs; this
repository is a derivative work shared under the same license.

## License

MIT (inherited from upstream) — see [LICENSE](LICENSE).
