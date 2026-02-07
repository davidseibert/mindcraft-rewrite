"""Run the PydanticAI brain and connect it to MindServer.

Usage:
    cd python && doppler run -- uv run python scripts/run_brain.py
    cd python && doppler run -- uv run python scripts/run_brain.py --profile ../andy.json --model openai:gpt-4.1-nano
    cd python && doppler run -- uv run python scripts/run_brain.py --agent andy --mode prompt  # Phase 1 only
    cd python && doppler run -- uv run python scripts/run_brain.py --agent andy --mode agent   # Phase 3 (legacy, pre-Phase 8)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

import logfire

logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai(include_binary_content=True)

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


async def main(
    agent_name: str,
    model: str,
    server_url: str,
    mode: str,
    bots_dir: str = "./bots",
    load_mem: bool = False,
    initial_focus: str = "gather",
    embedding_model: str = "text-embedding-3-small",
    allow_coding: bool = False,
    code_timeout: float = -1,
    relevant_docs: int = 5,
    profile_path: str | None = None,
    use_executor: bool = False,
    allow_vision: bool = False,
) -> None:
    bridge = MindcraftBridge(server_url=server_url)

    if mode == "agent":
        # Phase 3+: Python-driven agent with native PydanticAI tools
        from mindcraft_brain.agent.minecraft_agent import MinecraftAgent
        from mindcraft_brain.embeddings.service import EmbeddingService
        from mindcraft_brain.embeddings.skill_library import SkillLibrary

        # Phase 8: Python owns the agent lifecycle
        # Load profile JSON and derive agent name
        if profile_path:
            with open(profile_path) as f:
                profile = json.load(f)
            agent_name = profile["name"]
            logger.info("Loaded profile from %s (agent=%s)", profile_path, agent_name)
        else:
            profile = None
            logger.info(
                "No --profile specified, expecting agent '%s' to already exist",
                agent_name,
            )

        logger.info("Connecting to MindServer at %s ...", server_url)
        await bridge.connect()

        # If we have a profile, create the agent (Python owns lifecycle)
        if profile:
            logger.info("Creating agent %s via MindServer...", agent_name)
            create_settings: dict = {"profile": profile, "init_message": "", "load_memory": False}
            if allow_vision:
                create_settings["allow_vision"] = True
            await bridge.create_agent(create_settings)
            logger.info("Waiting for agent %s to be in game...", agent_name)
            await bridge.wait_for_agent_in_game(agent_name)

        logger.info("Registering as brain for agent: %s (mode=%s)", agent_name, mode)
        await bridge.register_as_brain(agent_name, mode=mode)

        # Set up embedding service + skill library
        embedding_svc = EmbeddingService(model=embedding_model)
        skill_library = SkillLibrary(embedding_service=embedding_svc)

        mc_agent = MinecraftAgent(
            bridge,
            model,
            agent_name,
            bots_dir=bots_dir,
            initial_focus=initial_focus,
            skill_library=skill_library,
            allow_insecure_coding=allow_coding,
            code_timeout_mins=code_timeout,
            relevant_docs_count=relevant_docs,
            use_executor=use_executor,
            allow_vision=allow_vision,
        )

        if load_mem:
            data = mc_agent.conversation.load()
            if data:
                logger.info(
                    "Loaded memory (%d chars, %d turns)",
                    len(data.memory),
                    len(data.turns),
                )
            else:
                logger.info("No existing memory file found.")

        # Init skill library (embeddings) in parallel with waiting for state
        logger.info("Waiting for initial state from JS...")
        await asyncio.gather(
            mc_agent.init(),
            bridge.wait_for_state(),
        )
        mc_agent.refresh_system_prompt()
        logger.info("System prompt loaded (%d chars)", len(mc_agent._system_prompt))

        # Register event handler: when JS forwards a chat, Python handles it
        async def handle_message(msg: BrainHandleMessage) -> None:
            try:
                await mc_agent.handle_message(msg.source, msg.message)
            finally:
                await bridge.send_handle_message_done(msg.agent_name, msg.id, True)

        bridge.set_handle_message_handler(handle_message)

        # Bot-to-bot chat handler: Python ConversationManager handles scheduling
        async def bot_chat_handler(
            agent_name: str, sender: str, message: str, start: bool, end: bool
        ) -> None:
            await mc_agent.convo_manager.receive_from_bot(sender, message, start, end)

        bridge.set_bot_chat_handler(bot_chat_handler)

        # Self-prompter control
        async def self_prompt_control(
            agent: str, action: str, prompt: str | None
        ) -> None:
            if action == "start" and prompt:
                await mc_agent.start_self_prompting(prompt)
            elif action == "pause" or action == "stop":
                await mc_agent.stop_self_prompting()

        bridge.set_self_prompt_handler(self_prompt_control)

        logger.info(
            "Brain running (model=%s, mode=%s). Press Ctrl+C to stop.", model, mode
        )

        try:
            await bridge.sio.wait()
        except asyncio.CancelledError:
            pass
        finally:
            logger.info("Shutting down brain...")
            if profile:
                # Python created the agent, so destroy it on shutdown
                try:
                    await bridge.destroy_agent(agent_name)
                except Exception:
                    logger.warning(
                        "Failed to destroy agent %s", agent_name, exc_info=True
                    )
            await bridge.disconnect()

    else:
        # Phase 1/2: JS-driven modes (prompt, agentic)
        brain = PydanticAIBrain(model=model)

        # Phase 1 handler (still used for backward compat in "prompt" mode)
        bridge.set_prompt_handler(brain.generate_response)

        if mode == "agentic":
            # Phase 2: wire up agentic loop + self-prompter
            agentic_loop = AgenticLoop(bridge, brain, agent_name)
            self_prompter = SelfPrompter(bridge, agentic_loop, agent_name)

            async def handle_message_agentic(msg: BrainHandleMessage) -> None:
                # Update self-prompter context for future self-prompt iterations
                self_prompter.update_context(
                    msg.history, msg.settings, msg.command_list
                )

                used_command = await agentic_loop.handle_message(
                    source=msg.source,
                    message=msg.message,
                    max_responses=msg.max_responses,
                    history=msg.history,
                    behavior_log=msg.behavior_log,
                    settings=msg.settings,
                    command_list=msg.command_list,
                )
                await bridge.send_handle_message_done(
                    msg.agent_name, msg.id, used_command
                )

            bridge.set_handle_message_handler(handle_message_agentic)

            async def self_prompt_control_agentic(
                agent: str, action: str, prompt: str | None
            ) -> None:
                if action == "start" and prompt:
                    await self_prompter.start(prompt)
                elif action == "pause":
                    await self_prompter.pause()
                elif action == "stop":
                    await self_prompter.stop()

            bridge.set_self_prompt_handler(self_prompt_control_agentic)

        logger.info("Connecting to MindServer at %s ...", server_url)
        await bridge.connect()

        logger.info("Registering as brain for agent: %s (mode=%s)", agent_name, mode)
        await bridge.register_as_brain(agent_name, mode=mode)

        logger.info(
            "Brain running (model=%s, mode=%s). Press Ctrl+C to stop.", model, mode
        )

        try:
            await bridge.sio.wait()
        except asyncio.CancelledError:
            pass
        finally:
            logger.info("Shutting down brain...")
            await bridge.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PydanticAI brain for Mindcraft")
    parser.add_argument(
        "--agent",
        default="andy",
        help="Agent name (default: andy, overridden by --profile)",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Path to profile JSON (agent mode: creates/destroys agent automatically)",
    )
    parser.add_argument(
        "--model", default="gateway/openai:gpt-4.1-nano", help="PydanticAI model string"
    )
    parser.add_argument(
        "--server", default="http://localhost:8080", help="MindServer URL"
    )
    parser.add_argument(
        "--mode",
        default="agent",
        choices=["prompt", "agentic", "agent"],
        help="Brain mode: 'prompt' (Phase 1), 'agentic' (Phase 2), 'agent' (Phase 3, default)",
    )
    parser.add_argument(
        "--bots-dir", default="./bots", help="Path to bots directory (default: ./bots)"
    )
    parser.add_argument(
        "--load-mem",
        action="store_true",
        help="Load memory from bots/<name>/memory.json on start",
    )
    parser.add_argument(
        "--focus",
        default="gather",
        choices=["gather", "craft", "build", "combat", "manage", "converse", "control"],
        help="Initial focus area (default: gather)",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-3-small",
        help="Embedding model for skill library (default: text-embedding-3-small)",
    )
    parser.add_argument(
        "--allow-coding",
        action="store_true",
        help="Enable newAction code generation (insecure: runs LLM-generated JS)",
    )
    parser.add_argument(
        "--code-timeout",
        type=float,
        default=-1,
        help="Code execution timeout in minutes (-1 for default 5min)",
    )
    parser.add_argument(
        "--relevant-docs",
        type=int,
        default=5,
        help="Number of relevant skill docs for coding prompt (default: 5)",
    )
    parser.add_argument(
        "--use-executor",
        action="store_true",
        help="Enable executor sub-agent system for structured task execution",
    )
    parser.add_argument(
        "--allow-vision",
        action="store_true",
        help="Enable vision analysis (lookAtPlayer/lookAtPosition use Python LLM)",
    )
    args = parser.parse_args()

    try:
        asyncio.run(
            main(
                args.agent,
                args.model,
                args.server,
                args.mode,
                args.bots_dir,
                args.load_mem,
                args.focus,
                args.embedding_model,
                args.allow_coding,
                args.code_timeout,
                args.relevant_docs,
                args.profile,
                args.use_executor,
                args.allow_vision,
            )
        )
    except KeyboardInterrupt:
        logger.info("Brain stopped by user.")
