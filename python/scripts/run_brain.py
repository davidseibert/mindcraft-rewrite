"""Run the PydanticAI brain and connect it to MindServer.

Usage:
    cd python && doppler run -- uv run python scripts/run_brain.py
    cd python && doppler run -- uv run python scripts/run_brain.py --agent andy --model openai:gpt-4.1-nano
    cd python && doppler run -- uv run python scripts/run_brain.py --agent andy --mode prompt  # Phase 1 only
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from mindcraft_brain.brain.pydantic_brain import PydanticAIBrain
from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.loop.agentic_loop import AgenticLoop
from mindcraft_brain.loop.self_prompter import SelfPrompter
from mindcraft_brain.models.protocol import BrainHandleMessage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("run_brain")


async def main(agent_name: str, model: str, server_url: str, mode: str) -> None:
    brain = PydanticAIBrain(model=model)
    bridge = MindcraftBridge(server_url=server_url)

    # Phase 1 handler (still used for backward compat in "prompt" mode)
    bridge.set_prompt_handler(brain.generate_response)

    if mode == "agentic":
        # Phase 2: wire up agentic loop + self-prompter
        agentic_loop = AgenticLoop(bridge, brain, agent_name)
        self_prompter = SelfPrompter(bridge, agentic_loop, agent_name)

        async def handle_message(msg: BrainHandleMessage) -> None:
            # Update self-prompter context for future self-prompt iterations
            self_prompter.update_context(msg.history, msg.settings, msg.command_list)

            used_command = await agentic_loop.handle_message(
                source=msg.source,
                message=msg.message,
                max_responses=msg.max_responses,
                history=msg.history,
                behavior_log=msg.behavior_log,
                settings=msg.settings,
                command_list=msg.command_list,
            )
            await bridge.send_handle_message_done(msg.agent_name, msg.id, used_command)

        bridge.set_handle_message_handler(handle_message)

        async def self_prompt_control(agent: str, action: str, prompt: str | None) -> None:
            if action == "start" and prompt:
                await self_prompter.start(prompt)
            elif action == "pause":
                await self_prompter.pause()
            elif action == "stop":
                await self_prompter.stop()

        bridge.set_self_prompt_handler(self_prompt_control)

    logger.info("Connecting to MindServer at %s ...", server_url)
    await bridge.connect()

    logger.info("Registering as brain for agent: %s (mode=%s)", agent_name, mode)
    await bridge.register_as_brain(agent_name, mode=mode)

    logger.info("Brain running (model=%s, mode=%s). Press Ctrl+C to stop.", model, mode)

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
    parser.add_argument("--mode", default="agentic", choices=["prompt", "agentic"],
                        help="Brain mode: 'prompt' (Phase 1) or 'agentic' (Phase 2, default)")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.agent, args.model, args.server, args.mode))
    except KeyboardInterrupt:
        logger.info("Brain stopped by user.")
