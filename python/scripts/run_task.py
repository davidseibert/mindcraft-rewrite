"""Simple baseline eval: run a single task N times and report results.

Usage:
    cd python && doppler run -- uv run python scripts/run_task.py \
        --model gateway/openai:gpt-4.1-nano --iterations 3

Requires a running MindServer + Minecraft server.
"""

from __future__ import annotations

import asyncio
import json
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


def _load_profile(path: str) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _build_settings(
    base_profile: dict[str, Any], agent_name: str, allow_vision: bool = False,
) -> dict[str, Any]:
    profile = dict(base_profile)
    profile["name"] = agent_name
    settings: dict[str, Any] = {"profile": profile}
    if allow_vision:
        settings["allow_vision"] = True
    return settings


def _get_inventory(bridge: MindcraftBridge, agent_name: str) -> dict[str, int]:
    if agent_name not in bridge.agent_states:
        return {}
    state = bridge.agent_states[agent_name]
    if not state.inventory or not state.inventory.counts:
        return {}
    return {name: count for name, count in state.inventory.counts.items() if count > 0}


async def _run(
    task: dict[str, Any],
    iterations: int,
    model: str,
    model_settings: ModelSettings | None,
    profile_path: str,
    server_url: str,
    agent_name: str,
    use_executor: bool,
    allow_insecure_coding: bool,
    allow_vision: bool,
) -> list[dict[str, Any]]:
    """Run the task for N iterations, reusing the same bot."""
    base_profile = _load_profile(profile_path)
    bridge = MindcraftBridge(server_url=server_url)
    results: list[dict[str, Any]] = []
    target = task["target"]
    needed = task.get("number_of_target", 1)
    timeout = task.get("timeout", 300)

    try:
        await bridge.connect()

        # Create bot once
        settings = _build_settings(base_profile, agent_name, allow_vision)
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
def main(
    model: Annotated[str, typer.Option(help="PydanticAI model string")] = "gateway/openai:gpt-4.1-nano",
    iterations: Annotated[int, typer.Option(help="Number of times to run the task")] = 1,
    temperature: Annotated[Optional[float], typer.Option(help="Model temperature")] = None,
    max_tokens: Annotated[Optional[int], typer.Option(help="Max tokens per response")] = None,
    top_p: Annotated[Optional[float], typer.Option(help="Top-p (nucleus sampling)")] = None,
    timeout: Annotated[float, typer.Option(help="Task timeout in seconds")] = 300,
    profile: Annotated[str, typer.Option(help="Path to base profile JSON")] = "andy.json",
    server: Annotated[str, typer.Option(help="MindServer URL")] = "http://localhost:8080",
    agent_name: Annotated[str, typer.Option(help="Bot name")] = "andy",
    use_executor: Annotated[bool, typer.Option(help="Use deterministic task executor")] = True,
    allow_coding: Annotated[bool, typer.Option(help="Allow code generation (newAction)")] = True,
    allow_vision: Annotated[bool, typer.Option(help="Enable vision tools")] = False,
) -> None:
    """Run a baseline eval task (gather wood + craft a crafting table) N times."""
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
            profile_path=profile,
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
