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
import json
import logging
from typing import Any

import logfire

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

from pydantic_evals import set_eval_attribute

from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.embeddings.service import EmbeddingService
from mindcraft_brain.embeddings.skill_library import SkillLibrary
from mindcraft_brain.evals.task_eval import (
    TaskInputs,
    TaskOutput,
    load_task_dataset,
)
from mindcraft_brain.evals.world_setup import reset_world, setup_task

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("run_eval")


def _load_profile(profile_path: str) -> dict[str, Any]:
    """Load a base profile JSON file."""
    with open(profile_path) as f:
        return json.load(f)


def _build_settings(
    base_profile: dict[str, Any], agent_name: str, model_name: str | None = None,
    allow_vision: bool = False,
) -> dict[str, Any]:
    """Build create-agent settings from a base profile, overriding name and optionally model."""
    profile = dict(base_profile)
    profile["name"] = agent_name
    if model_name:
        profile["model"] = model_name
    settings: dict[str, Any] = {"profile": profile}
    if allow_vision:
        settings["allow_vision"] = True
    return settings


def _get_inventory_from_state(
    bridge: MindcraftBridge, agent_name: str
) -> dict[str, int]:
    """Extract non-zero inventory counts from bridge agent state."""
    if agent_name not in bridge.agent_states:
        return {}
    state = bridge.agent_states[agent_name]
    if not state.inventory or not state.inventory.counts:
        return {}
    return {name: count for name, count in state.inventory.counts.items() if count > 0}


async def run_single_task(
    inputs: TaskInputs,
    model: str,
    profile_path: str,
    server_url: str,
    allow_vision: bool = False,
) -> TaskOutput:
    """Run a single task (single or multi-agent) and return the output."""
    set_eval_attribute("model", model)
    set_eval_attribute("agent_count", inputs.agent_count)

    base_profile = _load_profile(profile_path)
    bridge = MindcraftBridge(server_url=server_url)
    created_agents: list[str] = []  # Track agents we created (for cleanup)

    try:
        await bridge.connect()

        # --- Agent creation phase ---
        for agent_data in inputs.agents:
            agent_name = agent_data.name
            settings = _build_settings(base_profile, agent_name, allow_vision=allow_vision)
            try:
                await bridge.create_agent(settings)
                created_agents.append(agent_name)
                logger.info("Created agent: %s", agent_name)
            except RuntimeError as e:
                if "already exists" in str(e).lower():
                    logger.info("Agent %s already exists, reusing", agent_name)
                else:
                    raise

        # Wait for all agents to be in game
        await asyncio.gather(*(
            bridge.wait_for_agent_in_game(agent_data.name)
            for agent_data in inputs.agents
        ))

        # Register as brain for each agent
        for agent_data in inputs.agents:
            await bridge.register_as_brain(agent_data.name, mode="agent")

        # --- World reset + task setup phase ---
        agent_names = [ad.name for ad in inputs.agents]
        logger.info("Resetting world for agents: %s", agent_names)
        await reset_world(bridge, agent_names)

        for agent_data in inputs.agents:
            logger.info("Setting up task for %s", agent_data.name)
            await setup_task(bridge, agent_data.name, {
                "initial_inventory": agent_data.initial_inventory,
                "setup_commands": agent_data.setup_commands,
            })

        # --- Execution phase ---
        # Set up embedding service + skill library
        embedding_svc = EmbeddingService()
        skill_library = SkillLibrary(embedding_service=embedding_svc)

        # Init skill library (embeddings) in parallel with waiting for state
        await asyncio.gather(
            skill_library.init(),
            bridge.wait_for_state(),
        )

        minecraft_agents: list[MinecraftAgent] = []
        agents_by_name: dict[str, MinecraftAgent] = {}
        for agent_data in inputs.agents:
            agent = MinecraftAgent(
                bridge, model, agent_data.name,
                blocked_commands=agent_data.blocked_actions,
                skill_library=skill_library,
                allow_insecure_coding=True,
                use_executor=True,
                allow_vision=allow_vision,
            )
            agent.refresh_system_prompt()
            minecraft_agents.append(agent)
            agents_by_name[agent_data.name] = agent

        # Wire up bot-to-bot chat handler (routes to correct agent's ConversationManager)
        async def bot_chat_handler(
            agent_name: str, sender: str, message: str, start: bool, end: bool
        ) -> None:
            mc = agents_by_name.get(agent_name)
            if mc:
                await mc.convo_manager.receive_from_bot(sender, message, start, end)
            else:
                logger.warning("bot-chat for unknown agent: %s", agent_name)

        bridge.set_bot_chat_handler(bot_chat_handler)

        # Build goals: if there's a conversation, prepend it to agent 0's goal
        goals: list[str] = []
        for i, agent_data in enumerate(inputs.agents):
            goal = agent_data.goal
            if i == 0 and inputs.conversation:
                goal = f"{inputs.conversation}\n\n{goal}"
            goals.append(goal)

        # Run all agents concurrently
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*(
                    mc_agent.run_task(goal=goal, timeout=inputs.timeout)
                    for mc_agent, goal in zip(minecraft_agents, goals)
                )),
                timeout=inputs.timeout + 30,
            )
            any_used_command = any(results)
        except asyncio.TimeoutError:
            logger.warning(
                "Hard timeout reached for task (%.0fs + 30s buffer)", inputs.timeout
            )
            any_used_command = False

        # --- Result collection ---
        combined_inventory: dict[str, int] = {}
        per_agent_inventory: dict[str, dict[str, int]] = {}
        for agent_data in inputs.agents:
            inv = _get_inventory_from_state(bridge, agent_data.name)
            per_agent_inventory[agent_data.name] = inv
            for item, count in inv.items():
                combined_inventory[item] = combined_inventory.get(item, 0) + count

        return TaskOutput(
            success=False,  # Will be evaluated by TaskSuccessEvaluator
            inventory=combined_inventory,
            used_command=any_used_command,
            per_agent_inventory=per_agent_inventory,
        )

    except Exception as e:
        logger.exception("Task failed: %s", e)
        return TaskOutput(error=str(e))
    finally:
        # Destroy only agents we created
        for agent_name in created_agents:
            try:
                await bridge.destroy_agent(agent_name)
            except Exception:
                logger.warning("Failed to destroy agent %s", agent_name, exc_info=True)
        await bridge.disconnect()


async def main(task_path: str, model: str, profile_path: str, server_url: str) -> None:
    dataset = load_task_dataset(task_path)
    logger.info("Loaded %d tasks from %s", len(dataset.cases), task_path)

    async def task(inputs: TaskInputs) -> TaskOutput:
        return await run_single_task(inputs, model, profile_path, server_url)

    report = await dataset.evaluate(
        task=task,
        name="mindcraft-eval",
        max_concurrency=1,
    )
    report.print(include_output=True, include_expected_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mindcraft task evals")
    parser.add_argument("--task_path", required=True, help="Path to task JSON file")
    parser.add_argument("--model", default="gateway/openai:gpt-4.1-nano", help="PydanticAI model string")
    parser.add_argument(
        "--profile", default="andy.json",
        help="Path to base profile JSON (default: andy.json in project root)",
    )
    parser.add_argument("--server", default="http://localhost:8080", help="MindServer URL")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.task_path, args.model, args.profile, args.server))
    except KeyboardInterrupt:
        logger.info("Eval stopped by user.")
