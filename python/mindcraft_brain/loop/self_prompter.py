"""Python self-prompter — autonomous goal-pursuit loop.

Port of src/agent/self_prompter.js.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from mindcraft_brain.models.protocol import ChatMessage, CommandInfo, HandleMessageSettings

if TYPE_CHECKING:
    from mindcraft_brain.loop.agentic_loop import AgenticLoop
    from mindcraft_brain.bridge.client import MindcraftBridge

logger = logging.getLogger(__name__)

STOPPED = 0
ACTIVE = 1
PAUSED = 2

MAX_NO_COMMAND = 3
COOLDOWN = 2.0


class SelfPrompter:
    """Autonomous goal-pursuit loop that repeatedly calls the agentic loop."""

    def __init__(
        self,
        bridge: MindcraftBridge,
        agentic_loop: AgenticLoop,
        agent_name: str,
    ) -> None:
        self.bridge = bridge
        self.agentic_loop = agentic_loop
        self.agent_name = agent_name
        self.state = STOPPED
        self.prompt = ""
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        # Cached from the last handle-message call for self-prompt iterations
        self._last_history: list[ChatMessage] = []
        self._last_settings: HandleMessageSettings = HandleMessageSettings(max_commands=-1, show_command_syntax="full")
        self._last_command_list: list[CommandInfo] = []

    def is_active(self) -> bool:
        return self.state == ACTIVE

    def is_stopped(self) -> bool:
        return self.state == STOPPED

    async def start(self, prompt: str) -> None:
        """Start the self-prompting loop."""
        if not prompt:
            if not self.prompt:
                logger.warning("No prompt specified. Ignoring start request.")
                return
            prompt = self.prompt
        logger.info("Self-prompting started with goal: %s", prompt)
        self.state = ACTIVE
        self.prompt = prompt
        if self._task is not None and not self._task.done():
            logger.warning("Self-prompt loop already running, cancelling old one.")
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = asyncio.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        """Main self-prompting loop."""
        no_command_count = 0
        try:
            while self.state == ACTIVE:
                msg = (
                    f"You are self-prompting with the goal: '{self.prompt}'. "
                    f"Your next response MUST contain a command with this syntax: !commandName. Respond:"
                )
                async with self._lock:
                    used_command = await self.agentic_loop.handle_message(
                        "system",
                        msg,
                        -1,
                        self._last_history,
                        "",
                        self._last_settings,
                        self._last_command_list,
                    )
                    # Update history for next iteration from the agentic loop's final state
                    self._last_history = list(self.agentic_loop.last_history)

                if self.state != ACTIVE:
                    break

                if not used_command:
                    no_command_count += 1
                    if no_command_count >= MAX_NO_COMMAND:
                        out = (
                            f"Agent did not use command in the last {MAX_NO_COMMAND} "
                            f"auto-prompts. Stopping auto-prompting."
                        )
                        logger.warning(out)
                        await self.bridge.send_chat_output(self.agent_name, out, "system")
                        self.state = STOPPED
                        break
                else:
                    no_command_count = 0
                    await asyncio.sleep(COOLDOWN)
        except asyncio.CancelledError:
            logger.info("Self-prompt loop cancelled")
        except Exception:
            logger.exception("Self-prompt loop error")
        finally:
            logger.info("Self-prompt loop stopped")

    async def pause(self) -> None:
        """Pause the self-prompting loop."""
        logger.info("Self-prompting paused")
        self.state = PAUSED
        await self._cancel_task()

    async def stop(self) -> None:
        """Stop the self-prompting loop."""
        logger.info("Self-prompting stopped")
        self.state = STOPPED
        await self._cancel_task()

    async def _cancel_task(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    def update_context(
        self,
        history: list[ChatMessage],
        settings: HandleMessageSettings,
        command_list: list[CommandInfo],
    ) -> None:
        """Update cached context from the latest handle-message call."""
        self._last_history = history
        self._last_settings = settings
        self._last_command_list = command_list
