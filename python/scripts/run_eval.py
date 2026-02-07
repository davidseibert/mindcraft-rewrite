"""Run Mindcraft task evals using pydantic_evals.

Usage:
    cd python && doppler run -- uv run python scripts/run_eval.py \\
        --task_path ../tasks/example_tasks.json \\
        --model openai:gpt-4.1-nano

This requires a running MindServer + Minecraft server.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.evals.task_eval import (
    TaskExpected,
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
    bridge = MindcraftBridge(server_url=server_url)
    try:
        await bridge.connect()
        await bridge.register_as_brain(agent_name, mode="agent")

        agent = MinecraftAgent(
            bridge, model, agent_name,
            blocked_commands=inputs.blocked_actions,
        )

        # Build system prompt
        await agent.refresh_system_prompt()

        # Run the task
        used_command = await agent.run_task(
            goal=inputs.goal,
            timeout=inputs.timeout,
        )

        # Get final state
        states = bridge.agent_states
        inventory: dict[str, int] = {}
        if agent_name in states:
            state = states[agent_name]
            if hasattr(state, "inventory") and state.inventory:
                inventory = {
                    item.name: item.count
                    for item in state.inventory
                    if item.count > 0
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

    for case in dataset.cases:
        logger.info("=" * 60)
        logger.info("Running task: %s", case.name)
        logger.info("Goal: %s", case.inputs.goal)
        logger.info("=" * 60)

        output = await run_single_task(
            case.inputs, model, agent_name, server_url,
        )

        logger.info("Task %s result: success=%s, used_command=%s, error=%s",
                     case.name, output.success, output.used_command, output.error)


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
