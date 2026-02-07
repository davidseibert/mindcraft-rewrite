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

from pydantic_ai import Agent, Tool
from pydantic_ai.messages import ModelResponse

from mindcraft_brain.history.conversation import ConversationHistory
from mindcraft_brain.history.memory_bank import MemoryBank
from mindcraft_brain.prompt.renderer import render_system_prompt
from mindcraft_brain.tools.commands import ALL_COMMANDS
from mindcraft_brain.tools.focus import (
    DEFAULT_FOCUS,
    FOCUS_AREAS,
    build_all_focused_tool_sets,
    make_set_focus_tool,
)

if TYPE_CHECKING:
    from mindcraft_brain.bridge.client import MindcraftBridge
    from mindcraft_brain.codegen.code_generator import CodeGenerator
    from mindcraft_brain.embeddings.skill_library import SkillLibrary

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
    "IMPORTANT: Call only ONE action tool per response. You may call query tools "
    "(stats, inventory, nearbyBlocks, craftable, etc.) alongside it, but never "
    "multiple actions \u2014 the bot can only do one physical thing at a time. "
    "Before gathering resources, check your inventory to avoid collecting items "
    "you already have. Use getCraftingPlan before complex crafting to know exactly "
    "what materials you need. Use setFocus to switch tool categories when needed "
    "(e.g. setFocus('craft') when ready to craft).\n"
    "Key Minecraft tips: Mining stone gives cobblestone. A wooden pickaxe mines "
    "stone/coal. A stone pickaxe mines iron ore. Smelt iron ore in a furnace "
    "(needs fuel like coal/charcoal/logs) to get iron ingots.\n"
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
        bots_dir: str = "./bots",
        initial_focus: str = DEFAULT_FOCUS,
        skill_library: SkillLibrary | None = None,
        allow_insecure_coding: bool = False,
        code_timeout_mins: float = -1,
        relevant_docs_count: int = 5,
    ) -> None:
        self.bridge = bridge
        self.agent_name = agent_name
        self.model = model
        self.skill_library = skill_library

        # Filter newAction out of ALL_COMMANDS — it's handled as a custom tool
        commands_for_tools = [cmd for cmd in ALL_COMMANDS if cmd.name != "newAction"]

        # Focus-based tool selection
        self._current_focus: str = initial_focus
        self._focused_tools = build_all_focused_tool_sets(
            commands_for_tools, self._execute_command, blocked_commands
        )
        self._set_focus_tool = make_set_focus_tool(self)

        # Code generation
        self.code_generator: CodeGenerator | None = None
        if allow_insecure_coding:
            from mindcraft_brain.codegen.code_generator import CodeGenerator as CG
            self.code_generator = CG(
                bridge=bridge,
                model=model,
                agent_name=agent_name,
                skill_library=skill_library,
                code_timeout_mins=code_timeout_mins,
                relevant_docs_count=relevant_docs_count,
            )
            # Build newAction tool and add to control focus
            new_action_tool = self._make_new_action_tool()
            self._focused_tools["control"] = self._focused_tools["control"] + [new_action_tool]

        # Create the persistent PydanticAI agent (tools swapped per-run via override)
        self.agent = Agent(model)

        # Conversation history with summarization and persistence
        self.conversation = ConversationHistory(agent_name, model, bots_dir)

        # Place memory
        self.memory_bank = MemoryBank()

        # System prompt — rendered locally from bridge state
        self._system_prompt: str = ""

        # Serialize command execution — Minecraft can only run one action at a
        # time.  Without this lock, parallel tool calls from the LLM would
        # interrupt each other on the JS side (returning undefined).
        self._command_lock = asyncio.Lock()

        # Self-prompting state
        self.goal: str | None = None
        self._self_prompt_task: asyncio.Task[None] | None = None
        self._self_prompt_active = False
        self._deadline: float | None = None

    async def init(self) -> None:
        """Initialize async components (e.g. skill library embeddings)."""
        if self.skill_library is not None:
            await self.skill_library.init()

    def _get_current_tools(self) -> list:
        """Return the tool list for the current focus (+ setFocus meta-tool)."""
        return self._focused_tools[self._current_focus] + [self._set_focus_tool]

    async def handle_message(self, source: str, message: str) -> str:
        """Process an incoming message. Returns the agent's text response."""
        logger.info("handle_message from %s: %s", source, message[:100])

        self.refresh_system_prompt()
        tools = self._get_current_tools()
        with self.agent.override(tools=tools):
            result = await self.agent.run(
                message,
                message_history=self.conversation.messages,
                instructions=self._system_prompt,
            )

        # Update persistent history with all messages from this run
        await self.conversation.update_from_result(result.all_messages())

        # Extract the text output to send as chat
        output = result.output
        if output and output.strip():
            await self.bridge.send_chat_output(self.agent_name, output, source)

        # Persist to disk
        self.conversation.save()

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
                    f"Check your inventory first, then decide the single next "
                    f"step to make progress. Do not repeat completed actions. Respond:"
                )

                try:
                    self.refresh_system_prompt()
                    tools = self._get_current_tools()
                    with self.agent.override(tools=tools):
                        result = await asyncio.wait_for(
                            self.agent.run(
                                prompt,
                                message_history=self.conversation.messages,
                                instructions=self._system_prompt,
                            ),
                            timeout=min(remaining, 120),
                        )
                except asyncio.TimeoutError:
                    logger.warning("Agent run timed out")
                    break

                await self.conversation.update_from_result(result.all_messages())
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
                    f"Check your inventory first, then decide the single next "
                    f"step to make progress. Do not repeat completed actions. Respond:"
                )
                self.refresh_system_prompt()
                tools = self._get_current_tools()
                with self.agent.override(tools=tools):
                    result = await self.agent.run(
                        prompt,
                        message_history=self.conversation.messages,
                        instructions=self._system_prompt,
                    )
                await self.conversation.update_from_result(result.all_messages())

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

    def refresh_system_prompt(self) -> None:
        """Render the system prompt locally from the latest bridge state."""
        state = self.bridge.agent_states.get(self.agent_name)
        if state is None:
            logger.warning("No state available for %s, keeping previous prompt", self.agent_name)
            return
        self._system_prompt = render_system_prompt(
            template=TOOL_USE_SYSTEM_TEMPLATE,
            state=state,
            agent_name=self.agent_name,
            memory=self.conversation.memory,
            goal=self.goal,
        )

    async def _execute_command(self, command_name: str, formatted_text: str) -> str | None:
        """Send a command to JS via bridge, await result.

        Uses ``_command_lock`` to serialize execution — Minecraft can only
        run one action at a time, so parallel tool calls must queue up.
        """
        async with self._command_lock:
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


    def _make_new_action_tool(self) -> Tool:
        """Build the ``newAction`` PydanticAI Tool for code generation."""

        async def new_action(prompt: str) -> str:
            """Write and execute JavaScript code to perform a custom action.

            Use this for complex tasks that the other tools can't handle,
            like building structures, complex movements, or multi-step actions.
            Describe what you want to accomplish and code will be generated.
            """
            if self.code_generator is None:
                return "Code generation is disabled."
            return await self.code_generator.generate_code(
                prompt=prompt,
                conversation_messages=self.conversation.messages,
                conversation_memory=self.conversation.memory,
                goal=self.goal,
            )

        schema = {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "A description of what the code should do",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        }

        return Tool.from_schema(
            function=new_action,
            name="newAction",
            description=(
                "Write and execute JavaScript code to perform a custom action. "
                "Use for complex tasks like building structures or multi-step operations."
            ),
            json_schema=schema,
        )


def _run_used_tools(result: Any) -> bool:
    """Check if a PydanticAI run result included any tool calls."""
    for msg in result.all_messages():
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if hasattr(part, "tool_name"):
                    return True
    return False
