"""Run the PydanticAI brain and connect it to MindServer.

Usage:
    cd python && doppler run -- uv run python scripts/run_brain.py
    cd python && doppler run -- uv run python scripts/run_brain.py --agent andy --model openai:gpt-4.1-nano
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from mindcraft_brain.brain.pydantic_brain import PydanticAIBrain
from mindcraft_brain.bridge.client import MindcraftBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("run_brain")


async def main(agent_name: str, model: str, server_url: str) -> None:
    brain = PydanticAIBrain(model=model)
    bridge = MindcraftBridge(server_url=server_url)

    bridge.set_prompt_handler(brain.generate_response)

    logger.info("Connecting to MindServer at %s ...", server_url)
    await bridge.connect()

    logger.info("Registering as brain for agent: %s", agent_name)
    await bridge.register_as_brain(agent_name)

    logger.info("Brain running (model=%s). Press Ctrl+C to stop.", model)

    try:
        await bridge.sio.wait()
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("Shutting down brain...")
        await bridge.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PydanticAI brain for Mindcraft")
    parser.add_argument("--agent", default="andy", help="Agent name (default: andy)")
    parser.add_argument("--model", default="openai:gpt-4.1-nano", help="PydanticAI model string")
    parser.add_argument("--server", default="http://localhost:8080", help="MindServer URL")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.agent, args.model, args.server))
    except KeyboardInterrupt:
        logger.info("Brain stopped by user.")
