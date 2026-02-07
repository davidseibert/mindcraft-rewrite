"""Run Mindcraft task evals using pydantic_evals.

Usage:
    cd python && doppler run -- uv run python scripts/run_eval.py \
        --task_path ../tasks/example_tasks.json \
        --model openai:gpt-4.1-nano

This requires a running MindServer + Minecraft server.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

import logfire

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

from pydantic_evals import set_eval_attribute

from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.evals.task_eval import (
    TaskInputs,
    TaskOutput,
    load_task_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("run_eval")


async def run_single_task(
    inputs: TaskInputs,
    model: str,
    agent_name: str,
    server_url: str,
) -> TaskOutput:
    """Run a single task and return the output."""
    set_eval_attribute("agent_name", agent_name)
    set_eval_attribute("model", model)

    bridge = MindcraftBridge(server_url=server_url)
    try:
        await bridge.connect()
        await bridge.register_as_brain(agent_name, mode="agent")

        # Set up initial inventory if specified
        if inputs.initial_inventory:
            logger.info("Setting up initial inventory for %s", agent_name)
            await bridge.send_server_command(agent_name, f"/clear {agent_name}")
            await asyncio.sleep(0.5)
            for item, count in inputs.initial_inventory.items():
                await bridge.send_server_command(agent_name, f"/give {agent_name} {item} {count}")
                await asyncio.sleep(0.1)

        agent = MinecraftAgent(
            bridge, model, agent_name,
            blocked_commands=inputs.blocked_actions,
        )

        # Build system prompt
        await agent.refresh_system_prompt()

        # Run the task (hard outer timeout as safety net)
        try:
            used_command = await asyncio.wait_for(
                agent.run_task(goal=inputs.goal, timeout=inputs.timeout),
                timeout=inputs.timeout + 30,
            )
        except asyncio.TimeoutError:
            logger.warning("Hard timeout reached for task (%.0fs + 30s buffer)", inputs.timeout)
            used_command = False

        # Get final state
        states = bridge.agent_states
        inventory: dict[str, int] = {}
        if agent_name in states:
            state = states[agent_name]
            if state.inventory and state.inventory.counts:
                inventory = {
                    name: count
                    for name, count in state.inventory.counts.items()
                    if count > 0
                }

        return TaskOutput(
            success=False,  # Will be evaluated by TaskSuccessEvaluator
            inventory=inventory,
            used_command=used_command,
        )

    except Exception as e:
        logger.exception("Task failed: %s", e)
        return TaskOutput(error=str(e))
    finally:
        await bridge.disconnect()


async def main(task_path: str, model: str, agent_name: str, server_url: str) -> None:
    dataset = load_task_dataset(task_path)
    logger.info("Loaded %d tasks from %s", len(dataset.cases), task_path)

    async def task(inputs: TaskInputs) -> TaskOutput:
        return await run_single_task(inputs, model, agent_name, server_url)

    report = await dataset.evaluate(
        task=task,
        name="mindcraft-eval",
        max_concurrency=1,
    )
    report.print(include_output=True, include_expected_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mindcraft task evals")
    parser.add_argument("--task_path", required=True, help="Path to task JSON file")
    parser.add_argument("--model", default="openai:gpt-4.1-nano", help="PydanticAI model string")
    parser.add_argument("--agent", default="andy", help="Agent name (default: andy)")
    parser.add_argument("--server", default="http://localhost:8080", help="MindServer URL")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.task_path, args.model, args.agent, args.server))
    except KeyboardInterrupt:
        logger.info("Eval stopped by user.")
