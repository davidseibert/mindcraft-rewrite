"""Run a single Mindcraft eval task (single or multi-agent).

Extracted from the run_eval script so it can be imported by both
``main.py eval`` and standalone eval scripts.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import logfire

from pydantic_ai import Embedder
from pydantic_evals import set_eval_attribute

from brain.agent.minecraft_agent import MinecraftAgent
from brain.bridge.client import MindcraftBridge
from brain.embeddings.skill_library import SkillLibrary
from brain.evals.task_eval import TaskInputs, TaskOutput
from brain.evals.world_setup import (
    reset_world,
    setup_construction_world,
    setup_cooking_world,
    setup_task,
)

log = logfire.with_tags("evals")


def get_inventory(bridge: MindcraftBridge, agent_name: str) -> dict[str, int]:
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
    agent_name: str,
    server_url: str,
    allow_vision: bool = False,
    embedding_model: str = "ollama:embeddinggemma",
) -> TaskOutput:
    """Run a single task (single or multi-agent) and return the output."""
    set_eval_attribute("model", model)
    set_eval_attribute("agent_count", inputs.agent_count)

    base_profile: dict[str, Any] = {"name": agent_name}
    bridge = MindcraftBridge(server_url=server_url)
    created_agents: list[str] = []

    try:
        await bridge.connect()

        # --- Agent creation phase ---
        for agent_data in inputs.agents:
            agent_name = agent_data.name
            profile = dict(base_profile)
            profile["name"] = agent_name
            agent_settings: dict[str, Any] = {
                "profile": profile,
                "brain_controlled": True,
            }
            if allow_vision:
                agent_settings["allow_vision"] = True
            # Pass task data so JS stores blueprint for query access
            if inputs.task_type == "construction" and inputs.blueprint:
                agent_settings["task"] = {
                    "type": "construction",
                    "blueprint": inputs.blueprint,
                }
            try:
                await bridge.create_agent(agent_settings)
                created_agents.append(agent_name)
                log.info("Created agent: {agent_name}", agent_name=agent_name)
            except RuntimeError as e:
                if "already exists" in str(e).lower():
                    log.info("Agent {agent_name} already exists, reusing", agent_name=agent_name)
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
        log.info("Resetting world for agents: {agent_names}", agent_names=agent_names)
        await reset_world(bridge, agent_names)

        # Task-type-specific world setup
        if inputs.task_type == "cooking":
            log.info("Setting up cooking world")
            await setup_cooking_world(bridge, agent_names[0])
        elif inputs.task_type == "construction" and inputs.blueprint:
            log.info("Setting up construction world")
            await setup_construction_world(bridge, agent_names, inputs.blueprint)

        # Compute effective blocked actions per agent
        effective_blocked: dict[str, list[str]] = {}
        for agent_data in inputs.agents:
            log.info("Setting up task for {agent_name}", agent_name=agent_data.name)
            blocked = list(agent_data.blocked_actions)
            if agent_data.goal and "!endGoal" not in blocked:
                blocked.append("!endGoal")
            if inputs.conversation and "!endConversation" not in blocked:
                blocked.append("!endConversation")
            effective_blocked[agent_data.name] = blocked
            await setup_task(bridge, agent_data.name, {
                "initial_inventory": agent_data.initial_inventory,
                "setup_commands": agent_data.setup_commands,
            })

        # --- Execution phase ---
        embedder = Embedder(embedding_model)
        skill_library = SkillLibrary(embedder=embedder)

        await asyncio.gather(
            skill_library.init(),
            bridge.wait_for_state(),
        )

        minecraft_agents: list[MinecraftAgent] = []
        agents_by_name: dict[str, MinecraftAgent] = {}
        for agent_data in inputs.agents:
            agent = MinecraftAgent(
                bridge, model, agent_data.name,
                blocked_commands=effective_blocked[agent_data.name],
                skill_library=skill_library,
                allow_insecure_coding=True,
                use_executor=True,
                allow_vision=allow_vision,
            )
            agent.refresh_system_prompt()
            minecraft_agents.append(agent)
            agents_by_name[agent_data.name] = agent

        # Wire up bot-to-bot chat handler
        async def bot_chat_handler(
            agent_name: str, sender: str, message: str, start: bool, end: bool
        ) -> None:
            mc = agents_by_name.get(agent_name)
            if mc:
                await mc.convo_manager.receive_from_bot(sender, message, start, end)
            else:
                log.warn("bot-chat for unknown agent: {agent_name}", agent_name=agent_name)

        bridge.set_bot_chat_handler(bot_chat_handler)

        # Build goals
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
                    mc_agent.run_task(goal=goal, timeout=inputs.timeout, request_limit=inputs.request_limit)
                    for mc_agent, goal in zip(minecraft_agents, goals)
                )),
                timeout=inputs.timeout + 30,
            )
            any_used_command = any(results)
        except asyncio.TimeoutError:
            log.warn(
                "Hard timeout reached for task ({timeout}s + 30s buffer)", timeout=inputs.timeout
            )
            any_used_command = False

        # --- Result collection ---
        combined_inventory: dict[str, int] = {}
        per_agent_inventory: dict[str, dict[str, int]] = {}
        for agent_data in inputs.agents:
            inv = get_inventory(bridge, agent_data.name)
            per_agent_inventory[agent_data.name] = inv
            for item, count in inv.items():
                combined_inventory[item] = combined_inventory.get(item, 0) + count

        # Construction validation via bridge query
        construction_score = 0.0
        if inputs.task_type == "construction" and inputs.blueprint and minecraft_agents:
            try:
                result = await minecraft_agents[0]._execute_command(
                    "checkBlueprint", {},
                )
                if result and "correct" in result.lower():
                    construction_score = 100.0
                elif result:
                    # Try to extract percentage from result like "Task score: 75%"
                    match = re.search(r"(\d+(?:\.\d+)?)%", result)
                    if match:
                        construction_score = float(match.group(1))
            except Exception:
                log.warn("Failed to check blueprint", _exc_info=True)

        return TaskOutput(
            success=False,  # Will be evaluated by TaskSuccessEvaluator
            inventory=combined_inventory,
            used_command=any_used_command,
            per_agent_inventory=per_agent_inventory,
            construction_score=construction_score,
        )

    except Exception as e:
        log.exception("Task failed: {err}", err=e)
        return TaskOutput(error=str(e))
    finally:
        for agent_name in created_agents:
            try:
                await bridge.destroy_agent(agent_name)
            except Exception:
                log.warn("Failed to destroy agent {agent_name}", agent_name=agent_name, _exc_info=True)
        await bridge.disconnect()
