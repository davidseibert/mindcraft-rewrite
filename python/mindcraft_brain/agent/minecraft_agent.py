"""Persistent PydanticAI-driven Minecraft agent.

This is the Python-in-control agent that owns the reasoning loop.
It creates a PydanticAI ``Agent`` with native Minecraft tools and
maintains persistent conversation history across messages.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from mindcraft_brain.tools.commands import ALL_COMMANDS, CommandDef
from mindcraft_brain.tools.tool_builder import build_tools, filter_commands

if TYPE_CHECKING:
    from mindcraft_brain.bridge.client import MindcraftBridge

logger = logging.getLogger(__name__)

SELF_PROMPT_COOLDOWN = 2.0
MAX_NO_COMMAND = 3

# System prompt template for PydanticAI tool-use mode.
# Replaces the `conversing` template from _default.json:
#   - $COMMAND_DOCS removed (PydanticAI provides tool schemas natively)
#   - $EXAMPLES removed (all examples use old !command() syntax)
#   - Instructs the LLM to call tools directly instead of writing command text
TOOL_USE_SYSTEM_TEMPLATE = (
    "You are an AI Minecraft bot named $NAME that can converse with players, "
    "see, move, mine, build, and interact with the world by calling tools.\n"
    "$SELF_PROMPT Be a friendly, casual, effective, and efficient robot. "
    "Be very brief in your responses, don't apologize constantly, don't give "
    "instructions or make lists unless asked, and don't refuse requests. "
    "Don't pretend to act, call tools immediately when requested. "
    "Use your tools directly \u2014 do not write command text like !name(...) in your responses. "
    "Respond only as $NAME, never output '(FROM OTHER BOT)' or pretend to be someone else. "
    "If you have nothing to say or do, respond with just a tab '\\t'. "
    "This is extremely important to me, take a deep breath and have fun :)\n"
    "Summarized memory:'$MEMORY'\n$STATS\n$INVENTORY\nConversation Begin:"
)


class MinecraftAgent:
    """Persistent PydanticAI agent that treats JS/mineflayer as a passive body."""

    def __init__(
        self,
        bridge: MindcraftBridge,
        model: str,
        agent_name: str,
        blocked_commands: list[str] | None = None,
    ) -> None:
        self.bridge = bridge
        self.agent_name = agent_name
        self.model = model

        # Build tools from the command registry
        available = filter_commands(ALL_COMMANDS, blocked_commands)
        self.tools = build_tools(available, self._execute_command)

        # Create the persistent PydanticAI agent
        self.agent = Agent(model, tools=self.tools)

        # Persistent conversation history (PydanticAI ModelMessage format)
        self.history: list[ModelMessage] = []

        # System prompt — built via JS round-trip on connect
        self._system_prompt: str = ""

        # Self-prompting state
        self.goal: str | None = None
        self._self_prompt_task: asyncio.Task[None] | None = None
        self._self_prompt_active = False
        self._deadline: float | None = None

    async def handle_message(self, source: str, message: str) -> str:
        """Process an incoming message. Returns the agent's text response."""
        logger.info("handle_message from %s: %s", source, message[:100])

        result = await self.agent.run(
            message,
            message_history=self.history,
            instructions=self._system_prompt,
        )

        # Update persistent history with all messages from this run
        self.history = result.all_messages()

        # Extract the text output to send as chat
        output = result.output
        if output and output.strip():
            await self.bridge.send_chat_output(self.agent_name, output, source)

        return output

    async def run_task(self, goal: str, timeout: float = 300) -> bool:
        """Run autonomously toward a goal. For evals.

        Returns True if the agent used at least one command.
        """
        self.goal = goal
        self._self_prompt_active = True
        self._deadline = asyncio.get_event_loop().time() + timeout
        used_command = False
        no_command_count = 0

        try:
            while self._self_prompt_active:
                remaining = self._deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    logger.info("Task timed out after %.0fs", timeout)
                    break

                prompt = (
                    f"You are self-prompting with the goal: '{goal}'. "
                    f"Your next response MUST call a tool to make progress. Respond:"
                )

                try:
                    result = await asyncio.wait_for(
                        self.agent.run(
                            prompt,
                            message_history=self.history,
                            instructions=self._system_prompt,
                        ),
                        timeout=min(remaining, 120),
                    )
                except asyncio.TimeoutError:
                    logger.warning("Agent run timed out")
                    break

                self.history = result.all_messages()
                output = result.output

                # Check if any tool was called in this run
                tool_called = _run_used_tools(result)
                if tool_called:
                    used_command = True
                    no_command_count = 0
                else:
                    no_command_count += 1
                    if no_command_count >= MAX_NO_COMMAND:
                        logger.warning(
                            "No command in last %d prompts, stopping", MAX_NO_COMMAND
                        )
                        break

                if output and output.strip():
                    await self.bridge.send_chat_output(
                        self.agent_name, output, "system"
                    )

                await asyncio.sleep(SELF_PROMPT_COOLDOWN)

        finally:
            self._self_prompt_active = False
            self._deadline = None
            self.goal = None

        return used_command

    async def start_self_prompting(self, goal: str) -> None:
        """Start autonomous self-prompting loop."""
        await self.stop_self_prompting()
        self.goal = goal
        self._self_prompt_active = True
        self._self_prompt_task = asyncio.create_task(self._self_prompt_loop())

    async def stop_self_prompting(self) -> None:
        """Stop the self-prompting loop."""
        self._self_prompt_active = False
        if self._self_prompt_task and not self._self_prompt_task.done():
            self._self_prompt_task.cancel()
            try:
                await self._self_prompt_task
            except (asyncio.CancelledError, Exception):
                pass
        self._self_prompt_task = None

    async def _self_prompt_loop(self) -> None:
        """Internal self-prompting loop."""
        no_command_count = 0
        try:
            while self._self_prompt_active and self.goal:
                prompt = (
                    f"You are self-prompting with the goal: '{self.goal}'. "
                    f"Your next response MUST call a tool to make progress. Respond:"
                )
                result = await self.agent.run(
                    prompt,
                    message_history=self.history,
                    instructions=self._system_prompt,
                )
                self.history = result.all_messages()

                tool_called = _run_used_tools(result)
                if tool_called:
                    no_command_count = 0
                else:
                    no_command_count += 1
                    if no_command_count >= MAX_NO_COMMAND:
                        logger.warning(
                            "No command in last %d self-prompts, stopping",
                            MAX_NO_COMMAND,
                        )
                        await self.bridge.send_chat_output(
                            self.agent_name,
                            f"Agent did not use command in the last {MAX_NO_COMMAND} auto-prompts. Stopping.",
                            "system",
                        )
                        break

                if result.output and result.output.strip():
                    await self.bridge.send_chat_output(
                        self.agent_name, result.output, "system"
                    )

                await asyncio.sleep(SELF_PROMPT_COOLDOWN)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Self-prompt loop error")
        finally:
            self._self_prompt_active = False
            logger.info("Self-prompt loop ended")

    async def refresh_system_prompt(self) -> None:
        """Request the system prompt from JS via the bridge."""
        self._system_prompt = await self._request_build_prompt()

    async def _execute_command(self, command_name: str, formatted_text: str) -> str | None:
        """Send a command to JS via bridge, await result."""
        # Respect task deadline if set, otherwise use 120s default
        cmd_timeout = 120.0
        if self._deadline is not None:
            remaining = self._deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                return "Task timed out."
            cmd_timeout = min(cmd_timeout, remaining)

        request_id = str(uuid4())
        future: asyncio.Future[str | None] = asyncio.get_event_loop().create_future()
        self.bridge._pending_execute_commands[request_id] = future

        await self.bridge.sio.emit(
            "brain-execute-command",
            {
                "id": request_id,
                "agent_name": self.agent_name,
                "command": command_name,
                "full_response": formatted_text,
                "source": "system",
            },
        )

        try:
            return await asyncio.wait_for(future, timeout=cmd_timeout)
        except asyncio.TimeoutError:
            self.bridge._pending_execute_commands.pop(request_id, None)
            logger.warning("Command %s timed out after %.0fs", command_name, cmd_timeout)
            return f"Command timed out after {cmd_timeout:.0f}s."

    async def _request_build_prompt(self) -> str:
        """Ask JS to build the system prompt via brain-build-prompt round-trip."""
        request_id = str(uuid4())
        future: asyncio.Future[str] = asyncio.get_event_loop().create_future()
        self.bridge._pending_build_prompts[request_id] = future

        # Convert history to serializable format for the prompt builder
        history_dicts = _history_to_chat_dicts(self.history)

        await self.bridge.sio.emit(
            "brain-build-prompt",
            {
                "id": request_id,
                "agent_name": self.agent_name,
                "history": history_dicts,
                "template": TOOL_USE_SYSTEM_TEMPLATE,
            },
        )

        return await asyncio.wait_for(future, timeout=30.0)


def _run_used_tools(result: Any) -> bool:
    """Check if a PydanticAI run result included any tool calls."""
    for msg in result.all_messages():
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if hasattr(part, "tool_name"):
                    return True
    return False


def _history_to_chat_dicts(messages: list[ModelMessage]) -> list[dict[str, str]]:
    """Convert PydanticAI ModelMessage list to simple {role, content} dicts for JS."""
    result: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    content = part.content if isinstance(part.content, str) else str(part.content)
                    # Detect system messages by prefix
                    if content.startswith("SYSTEM: "):
                        result.append({"role": "system", "content": content[8:]})
                    else:
                        result.append({"role": "user", "content": content})
        elif isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, TextPart):
                    result.append({"role": "assistant", "content": part.content})
    return result
