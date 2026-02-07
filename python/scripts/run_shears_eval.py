"""Simple eval: can the agent craft shears?

Usage:
    cd python ; doppler run -- uv run python scripts/run_shears_eval.py

Assumes:
    - Minecraft server + MindServer running (doppler run -- node main.js)
    - Iron ore, coal, cobblestone, and logs placed near spawn
"""

from __future__ import annotations

import argparse
import asyncio

import logfire

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
from mindcraft_brain.bridge.client import MindcraftBridge

AGENT_NAME = "andy"
DEFAULT_MODEL = "openai:gpt-4.1-nano"
SERVER_URL = "http://localhost:8080"
TIMEOUT = 300  # 5 minutes


async def main(model: str) -> None:
    bridge = MindcraftBridge(server_url=SERVER_URL)

    logfire.info("Connecting to MindServer...")
    await bridge.connect()
    await bridge.register_as_brain(AGENT_NAME, mode="agent")

    agent = MinecraftAgent(bridge, model, AGENT_NAME)

    logfire.info("Building system prompt...")
    await agent.refresh_system_prompt()
    logfire.info("System prompt loaded ({length} chars)", length=len(agent._system_prompt))

    # Give the agent its goal
    goal = "Craft a pair of shears. Look around for resources you need — there should be iron ore, coal, cobblestone, and logs nearby."

    logfire.info("=" * 60)
    logfire.info("GOAL: {goal}", goal=goal)
    logfire.info("TIMEOUT: {timeout}", timeout=TIMEOUT)
    logfire.info("=" * 60)

    used_command = await agent.run_task(goal, timeout=TIMEOUT)

    logfire.info("=" * 60)
    logfire.info("RESULT: used_command={used_command}", used_comman=used_command)

    # Check inventory via bridge state
    if AGENT_NAME in bridge.agent_states:
        state = bridge.agent_states[AGENT_NAME]
        if hasattr(state, "inventory") and state.inventory:
            inv = {item.name: item.count for item in state.inventory if item.count > 0}
            logfire.info("INVENTORY: {inv}", inv=inv)
            if "shears" in inv:
                logfire.info("SUCCESS — shears crafted!")
            else:
                logfire.info("FAILED — no shears in inventory")
        else:
            logfire.info("Could not read inventory from state")
    else:
        logfire.info("No agent state available")

    logfire.info("=" * 60)
    await bridge.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple shears crafting eval")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"PydanticAI model string (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.model))
    except KeyboardInterrupt:
        logfire.info("Eval stopped by user.")
