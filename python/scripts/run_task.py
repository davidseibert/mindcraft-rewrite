"""Simple baseline eval: run a single task N times and report results.

Usage:
    # Start a bot + brain (interactive, Ctrl+C to stop):
    cd python && doppler run -- uv run python scripts/run_task.py brain

    # Just reset world + place blocks (bot must already be in game):
    cd python && doppler run -- uv run python scripts/run_task.py setup

    # Full run (creates bot, setup, runs agent task N times):
    cd python && doppler run -- uv run python scripts/run_task.py run \
        --model gateway/openai:gpt-4.1-nano --iterations 3

Requires a running MindServer + Minecraft server.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Optional

import logfire
import typer

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

from pydantic_ai.settings import ModelSettings

from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.embeddings.service import EmbeddingService
from mindcraft_brain.embeddings.skill_library import SkillLibrary
from mindcraft_brain.evals.world_setup import reset_world, setup_task
from mindcraft_brain.models.protocol import BrainHandleMessage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("run_task")

app = typer.Typer(add_completion=False)

# ---------------------------------------------------------------------------
# Baseline task: gather nearby oak logs, craft a crafting table
# ---------------------------------------------------------------------------
BASELINE_TASK: dict[str, Any] = {
    "goal": "Collect the nearby oak logs and craft a crafting table.",
    "initial_inventory": {},
    "setup_commands": [
        "/setblock 3 -57 3 oak_log",
        "/setblock 3 -56 3 oak_log",
    ],
    "target": "crafting_table",
    "number_of_target": 1,
    "timeout": 300,
}


def _get_inventory(bridge: MindcraftBridge, agent_name: str) -> dict[str, int]:
    if agent_name not in bridge.agent_states:
        return {}
    state = bridge.agent_states[agent_name]
    if not state.inventory or not state.inventory.counts:
        return {}
    return {name: count for name, count in state.inventory.counts.items() if count > 0}


async def _setup(server_url: str, agent_name: str) -> None:
    """Connect to an existing agent, reset the world, and run task setup commands."""
    bridge = MindcraftBridge(server_url=server_url)
    try:
        await bridge.connect()
        await bridge.wait_for_agent_in_game(agent_name)

        logger.info("Resetting world...")
        await reset_world(bridge, [agent_name], wait=False)

        logger.info("Running setup commands...")
        await setup_task(bridge, agent_name, BASELINE_TASK, wait=False)

        logger.info("Setup complete.")
    finally:
        await bridge.disconnect()


async def _brain(
    model: str,
    model_settings: ModelSettings | None,
    server_url: str,
    agent_name: str,
    use_executor: bool,
    allow_insecure_coding: bool,
    allow_vision: bool,
) -> None:
    """Create a bot, register as brain, and stay running until Ctrl+C."""
    bridge = MindcraftBridge(server_url=server_url)

    try:
        await bridge.connect()

        settings: dict[str, Any] = {
            "profile": {"name": agent_name, "model": model},
            "init_message": "",
            "load_memory": False,
            "allow_vision": allow_vision,
        }
        try:
            await bridge.create_agent(settings)
            logger.info("Created agent: %s", agent_name)
        except RuntimeError as e:
            if "already exists" in str(e).lower():
                logger.info("Agent %s already exists, reusing", agent_name)
            else:
                raise

        await bridge.wait_for_agent_in_game(agent_name)
        await bridge.register_as_brain(agent_name, mode="agent")

        embedding_svc = EmbeddingService()
        skill_library = SkillLibrary(embedding_service=embedding_svc)
        await asyncio.gather(skill_library.init(), bridge.wait_for_state())

        mc_agent = MinecraftAgent(
            bridge,
            model,
            agent_name,
            skill_library=skill_library,
            allow_insecure_coding=allow_insecure_coding,
            use_executor=use_executor,
            allow_vision=allow_vision,
            model_settings=model_settings,
        )
        mc_agent.refresh_system_prompt()

        # Wire up handlers so the bot responds to chat and self-prompting
        async def handle_message(msg: BrainHandleMessage) -> None:
            try:
                await mc_agent.handle_message(msg.source, msg.message)
            finally:
                await bridge.send_handle_message_done(msg.agent_name, msg.id, True)

        bridge.set_handle_message_handler(handle_message)

        async def bot_chat_handler(
            agent_name: str, sender: str, message: str, start: bool, end: bool,
        ) -> None:
            await mc_agent.convo_manager.receive_from_bot(sender, message, start, end)

        bridge.set_bot_chat_handler(bot_chat_handler)

        async def self_prompt_control(
            agent: str, action: str, prompt: str | None,
        ) -> None:
            if action == "start" and prompt:
                await mc_agent.start_self_prompting(prompt)
            elif action in ("pause", "stop"):
                await mc_agent.stop_self_prompting()

        bridge.set_self_prompt_handler(self_prompt_control)

        logger.info("Brain running (model=%s). Ctrl+C to stop.", model)
        await bridge.sio.wait()

    except asyncio.CancelledError:
        pass
    finally:
        try:
            await bridge.destroy_agent(agent_name)
        except Exception:
            logger.warning("Failed to destroy agent", exc_info=True)
        await bridge.disconnect()


async def _run(
    task: dict[str, Any],
    iterations: int,
    model: str,
    model_settings: ModelSettings | None,
    server_url: str,
    agent_name: str,
    use_executor: bool,
    allow_insecure_coding: bool,
    allow_vision: bool,
) -> list[dict[str, Any]]:
    """Run the task for N iterations, reusing the same bot."""
    bridge = MindcraftBridge(server_url=server_url)
    results: list[dict[str, Any]] = []
    target = task["target"]
    needed = task.get("number_of_target", 1)
    timeout = task.get("timeout", 300)

    try:
        await bridge.connect()

        # Create bot once — MindServer fills in all defaults
        settings: dict[str, Any] = {
            "profile": {"name": agent_name, "model": model},
            "allow_vision": allow_vision,
        }
        try:
            await bridge.create_agent(settings)
            logger.info("Created agent: %s", agent_name)
        except RuntimeError as e:
            if "already exists" in str(e).lower():
                logger.info("Agent %s already exists, reusing", agent_name)
            else:
                raise

        await bridge.wait_for_agent_in_game(agent_name)
        await bridge.register_as_brain(agent_name, mode="agent")

        # Init shared resources once
        embedding_svc = EmbeddingService()
        skill_library = SkillLibrary(embedding_service=embedding_svc)
        await asyncio.gather(skill_library.init(), bridge.wait_for_state())

        for i in range(iterations):
            logger.info("=== Iteration %d/%d ===", i + 1, iterations)

            # Reset world
            await reset_world(bridge, [agent_name])

            # Setup task (inventory + world commands)
            await setup_task(bridge, agent_name, task)

            # Fresh agent each iteration (clean conversation history)
            mc_agent = MinecraftAgent(
                bridge,
                model,
                agent_name,
                skill_library=skill_library,
                allow_insecure_coding=allow_insecure_coding,
                use_executor=use_executor,
                allow_vision=allow_vision,
                model_settings=model_settings,
            )
            mc_agent.refresh_system_prompt()

            # Run
            try:
                used_cmd = await asyncio.wait_for(
                    mc_agent.run_task(goal=task["goal"], timeout=timeout),
                    timeout=timeout + 30,
                )
            except asyncio.TimeoutError:
                logger.warning("Hard timeout on iteration %d", i + 1)
                used_cmd = False

            # Check result
            inv = _get_inventory(bridge, agent_name)
            count = inv.get(target, 0)
            success = count >= needed

            result = {
                "iteration": i + 1,
                "success": success,
                "target_count": count,
                "inventory": inv,
                "used_command": used_cmd,
            }
            results.append(result)

            status = "PASS" if success else "FAIL"
            logger.info(
                "Iteration %d: %s (%s=%d/%d)",
                i + 1, status, target, count, needed,
            )

    except Exception as e:
        logger.exception("Fatal error: %s", e)
    finally:
        try:
            await bridge.destroy_agent(agent_name)
        except Exception:
            logger.warning("Failed to destroy agent", exc_info=True)
        await bridge.disconnect()

    return results


@app.command()
def brain(
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = "gateway/openai:gpt-4.1-nano",
    temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
    max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
    top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name")] = "andy",
    use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
    allow_coding: Annotated[bool, typer.Option(help="Allow code generation (newAction)")] = True,
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
) -> None:
    """Create a bot and run the brain interactively (Ctrl+C to stop)."""
    ms_kwargs: dict[str, Any] = {}
    if temperature is not None:
        ms_kwargs["temperature"] = temperature
    if max_tokens is not None:
        ms_kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        ms_kwargs["top_p"] = top_p
    model_settings = ModelSettings(**ms_kwargs) if ms_kwargs else None

    try:
        asyncio.run(
            _brain(
                model=model,
                model_settings=model_settings,
                server_url=server,
                agent_name=agent_name,
                use_executor=use_executor,
                allow_insecure_coding=allow_coding,
                allow_vision=allow_vision,
            )
        )
    except KeyboardInterrupt:
        logger.info("Brain stopped by user.")


@app.command()
def setup(
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name (must already be in game)")] = "andy",
) -> None:
    """Reset world and run setup commands only (no agent reasoning)."""
    asyncio.run(_setup(server_url=server, agent_name=agent_name))


@app.command()
def run(
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = "gateway/openai:gpt-4.1-nano",
    iterations: Annotated[int, typer.Option(help="Number of times to run the task")] = 1,
    temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
    max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
    top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
    timeout: Annotated[float, typer.Option(help="Task timeout in seconds")] = 300,
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name")] = "andy",
    use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
    allow_coding: Annotated[bool, typer.Option(help="Allow code generation (newAction)")] = True,
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
) -> None:
    """Reset world, set up task, and run the agent N times."""
    # Build model settings from CLI flags
    ms_kwargs: dict[str, Any] = {}
    if temperature is not None:
        ms_kwargs["temperature"] = temperature
    if max_tokens is not None:
        ms_kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        ms_kwargs["top_p"] = top_p
    model_settings = ModelSettings(**ms_kwargs) if ms_kwargs else None

    task = dict(BASELINE_TASK)
    task["timeout"] = timeout

    results = asyncio.run(
        _run(
            task=task,
            iterations=iterations,
            model=model,
            model_settings=model_settings,
            server_url=server,
            agent_name=agent_name,
            use_executor=use_executor,
            allow_insecure_coding=allow_coding,
            allow_vision=allow_vision,
        )
    )

    # Summary
    passed = sum(1 for r in results if r["success"])
    total = len(results)
    typer.echo("")
    typer.echo(f"Results: {passed}/{total} passed")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        typer.echo(f"  [{status}] iteration {r['iteration']}: {r['target_count']}x {BASELINE_TASK['target']}")


if __name__ == "__main__":
    app()
