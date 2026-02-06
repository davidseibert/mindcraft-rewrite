"""E2E test: connect to MindServer, receive state, send a message.

Usage:
    cd python && uv run python scripts/run_bridge_test.py

Requires MindServer running (doppler run -- node main.js) with an agent in game.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from mindcraft_brain.bridge.client import MindcraftBridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("bridge_test")

AGENT_NAME = "andy"
SERVER_URL = "http://localhost:8080"


async def main() -> None:
    bridge = MindcraftBridge(server_url=SERVER_URL)

    logger.info("Connecting to MindServer at %s ...", SERVER_URL)
    await bridge.connect()

    # Wait for initial agent status
    await asyncio.sleep(1)
    logger.info("Agent statuses: %s", [(s.name, s.in_game) for s in bridge.agent_statuses])

    in_game_agents = [s for s in bridge.agent_statuses if s.in_game]
    if not in_game_agents:
        logger.error("No agents are in-game. Start an agent first.")
        await bridge.disconnect()
        sys.exit(1)

    agent_name = in_game_agents[0].name
    logger.info("Using agent: %s", agent_name)

    # Register as brain for this agent
    await bridge.register_as_brain(agent_name)

    # Wait for a state update
    logger.info("Waiting for state update...")
    try:
        states = await bridge.wait_for_state(timeout=15.0)
        if agent_name in states:
            state = states[agent_name]
            logger.info("Got state for %s:", agent_name)
            logger.info("  Position: (%.1f, %.1f, %.1f)", state.gameplay.position.x, state.gameplay.position.y, state.gameplay.position.z)
            logger.info("  Health: %d, Hunger: %d", state.gameplay.health, state.gameplay.hunger)
            logger.info("  Biome: %s, Weather: %s", state.gameplay.biome, state.gameplay.weather)
            logger.info("  Action: %s (idle=%s)", state.action.current, state.action.isIdle)
            logger.info("  Inventory: %d stacks used", state.inventory.stacksUsed)
            logger.info("  Nearby players: %s", state.nearby.humanPlayers)
        else:
            logger.warning("No state for %s, available: %s", agent_name, list(states.keys()))
    except asyncio.TimeoutError:
        logger.error("Timed out waiting for state update")
        await bridge.disconnect()
        sys.exit(1)

    # Send a chat message via the bridge
    logger.info("Sending test message to %s...", agent_name)
    await bridge.send_command(agent_name, "Hello from the Python brain!")

    # Give it a moment to process
    await asyncio.sleep(3)

    logger.info("E2E bridge test complete!")
    await bridge.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
