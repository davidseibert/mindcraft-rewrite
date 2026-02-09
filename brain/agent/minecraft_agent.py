"""Persistent PydanticAI-driven Minecraft agent.

This is the Python-in-control agent that owns the reasoning loop.
It creates a PydanticAI ``Agent`` with native Minecraft tools and
maintains persistent conversation history across messages.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import uuid4

import logfire
from pydantic_ai import Agent, ModelRetry, Tool
from pydantic_ai.messages import ModelResponse
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import Usage, UsageLimits

from brain.history.conversation import ConversationHistory
from brain.history.memory_bank import MemoryBank
from brain.prompt.renderer import render_system_prompt
from brain.conversation.manager import ConversationManager
from brain.tools.commands import ALL_COMMANDS
from brain.tools.focus import (
    DEFAULT_FOCUS,
    FOCUS_AREAS,
    build_all_focused_tool_sets,
    make_set_focus_tool,
)
from brain.tools.tool_builder import ToolCallTracker, ToolLoopError

if TYPE_CHECKING:
    from brain.bridge.client import MindcraftBridge
    from brain.codegen.code_generator import CodeGenerator
    from brain.embeddings.skill_library import SkillLibrary
    from brain.executor.executor import TaskExecutor
    from brain.vision.interpreter import VisionInterpreter

log = logfire.with_tags("agent")

SELF_PROMPT_COOLDOWN = 2.0
MAX_NO_COMMAND = 3
MAX_SAME_TOOL_REPEAT = 3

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
        initial_focus: str = DEFAULT_FOCUS,
        skill_library: SkillLibrary | None = None,
        allow_insecure_coding: bool = False,
        code_timeout_mins: float = -1,
        relevant_docs_count: int = 5,
        use_executor: bool = False,
        allow_vision: bool = False,
        model_settings: ModelSettings | None = None,
    ) -> None:
        self.bridge = bridge
        self.agent_name = agent_name
        self.model = model
        self.skill_library = skill_library

        # All Python-native tools are built directly — they never go through the
        # JS bridge and have been removed from ALL_COMMANDS.
        commands_for_tools = list(ALL_COMMANDS)

        # Focus-based tool selection
        self._current_focus: str = initial_focus
        self._tool_tracker = ToolCallTracker()
        self._focused_tools = build_all_focused_tool_sets(
            commands_for_tools, self._execute_command, blocked_commands,
            tracker=self._tool_tracker,
        )
        self._set_focus_tool = make_set_focus_tool(self)

        # Code generation
        self.code_generator: CodeGenerator | None = None
        if allow_insecure_coding:
            from brain.codegen.code_generator import CodeGenerator as CG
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

        # Vision analysis
        self.vision_interpreter: VisionInterpreter | None = None
        if allow_vision:
            from brain.vision.interpreter import VisionInterpreter as VI
            self.vision_interpreter = VI(model=model, agent_name=agent_name)
            vision_tools = self._make_vision_tools()
            # Add vision tools to ALL focus areas — they should be available
            # regardless of focus when vision is enabled (matches JS behavior
            # where lookAt commands are always in the full command list).
            for focus_name in self._focused_tools:
                self._focused_tools[focus_name] = self._focused_tools[focus_name] + vision_tools

        # Memory tools — Python-native, no bridge round-trip
        memory_tools = self._make_memory_tools()
        self._focused_tools["gather"] = self._focused_tools["gather"] + memory_tools

        # Goal + clearChat tools — Python-native, no bridge round-trip
        goal_tool = self._make_goal_tool()
        clear_chat_tool = self._make_clear_chat_tool()
        self._focused_tools["control"] = self._focused_tools["control"] + [goal_tool, clear_chat_tool]

        # Wiki search — pure Python, no bridge round-trip needed
        wiki_tool = self._make_search_wiki_tool()
        self._focused_tools["craft"] = self._focused_tools["craft"] + [wiki_tool]

        # Create the persistent PydanticAI agent (tools swapped per-run via override)
        self.agent = Agent(model, model_settings=model_settings, retries=3)

        @self.agent.output_validator
        def catch_text_tool_calls(data: str) -> str:
            """Detect when the model writes tool calls as text instead of using structured tool calling."""
            if not data:
                return data
            stripped = data.strip()
            # Case 1: JSON-formatted tool call as text
            if '"name"' in stripped and ('"arguments"' in stripped or '"parameters"' in stripped):
                log.warn("Model output JSON tool call as text: {text}", text=stripped[:120])
                raise ModelRetry(
                    "You wrote a tool call as JSON text. Do NOT write JSON tool calls in your response. "
                    "Instead, use the tool calling API to call tools directly."
                )
            # Case 2: bare tool name as text (e.g. "inventory", "nearbyBlocks")
            tool_names = {t.name for t in self._get_current_tools() if hasattr(t, "name")}
            if stripped in tool_names:
                log.warn("Model output bare tool name as text: {name}", name=stripped)
                raise ModelRetry(
                    f"You wrote '{stripped}' as plain text. Do not write tool names as text. "
                    f"Call the {stripped} tool directly using the tool calling API."
                )
            return data

        # Conversation history with summarization and persistence
        self.conversation = ConversationHistory(agent_name, model)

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
        self._self_prompt_paused = False
        self._deadline: float | None = None

        # Bot-to-bot conversation manager
        self.convo_manager = ConversationManager(
            bridge=bridge,
            agent_name=agent_name,
            model=model,
            command_lock=self._command_lock,
            handle_message_fn=self._handle_message_for_convo,
            pause_self_prompter_fn=self.pause_self_prompting,
            resume_self_prompter_fn=self._resume_self_prompting,
            is_self_prompter_paused_fn=lambda: self._self_prompt_paused,
        )

        # Build startConversation / endConversation native tools
        convo_tools = self._make_conversation_tools()
        self._focused_tools["converse"] = self._focused_tools["converse"] + convo_tools

        # endGoal — native tool that stops the Python self-prompt loop
        self._end_goal_tool = self._make_end_goal_tool()

        # Executor sub-agent system
        self.executor: TaskExecutor | None = None
        if use_executor:
            from brain.executor.executor import TaskExecutor as TE
            self.executor = TE(
                bridge=bridge,
                model=model,
                agent_name=agent_name,
                execute_fn=self._execute_command,
                blocked_commands=blocked_commands,
            )

    async def init(self) -> None:
        """Initialize async components (e.g. skill library embeddings)."""
        if self.skill_library is not None:
            await self.skill_library.init()

    def _get_current_tools(self) -> list:
        """Return the tool list for the current focus (+ always-available meta-tools)."""
        return self._focused_tools[self._current_focus] + [
            self._set_focus_tool,
            self._end_goal_tool,
        ]

    async def handle_message(self, source: str, message: str, behavior_log: str = "") -> str:
        """Process an incoming message. Routes response via conversation manager or open chat."""
        log.info("handle_message from {source}: {msg}", source=source, msg=message[:100])

        # Prepend behavior log so the LLM sees recent mode activity
        if behavior_log:
            message = f"Recent behaviors log:\n{behavior_log}\n\n{message}"

        self.refresh_system_prompt()
        old_focus = self._current_focus
        tools = self._get_current_tools()
        self._tool_tracker.reset()
        with self.agent.override(tools=tools):
            result = await self.agent.run(
                message,
                message_history=self.conversation.messages,
                instructions=self._system_prompt,
            )

        # Update persistent history with all messages from this run
        await self.conversation.update_from_result(result.all_messages())

        # If focus changed during the run, re-run with the new tools so the
        # model can actually use them (the override was locked to the old set).
        if self._current_focus != old_focus:
            log.info("Focus changed ({old} -> {new}), re-running with new tools", old=old_focus, new=self._current_focus)
            self.refresh_system_prompt()
            tools = self._get_current_tools()
            self._tool_tracker.reset()
            with self.agent.override(tools=tools):
                result = await self.agent.run(
                    "Continue with your task using the new tools.",
                    message_history=self.conversation.messages,
                    instructions=self._system_prompt,
                )
            await self.conversation.update_from_result(result.all_messages())

        # Extract the text output and route it
        output = result.output
        if output and output.strip():
            await self.route_response(source, output)

        # Persist to disk

        return output

    async def route_response(self, source: str, message: str) -> None:
        """Route a response — to the bot if in conversation, else open chat."""
        if self.convo_manager.is_other_agent(source) and self.convo_manager.in_conversation(source):
            await self.convo_manager.send_to_bot(source, message)
        else:
            await self.bridge.send_chat_output(self.agent_name, message, source)

    async def run_task(self, goal: str, timeout: float = 300, request_limit: int = 20) -> bool:
        """Run autonomously toward a goal. For evals.

        If executor is enabled and the goal matches a known recipe, uses
        the planned executor path. Otherwise falls back to the flat loop.

        Args:
            request_limit: Total LLM request budget across all steps.

        Returns True if the agent used at least one command.
        """
        with log.span("run_task {goal}", goal=goal, timeout=timeout, request_limit=request_limit):
            if self.executor is not None:
                planned = await self._try_planned_execution(goal, timeout)
                if planned is not None:
                    return planned

            return await self._flat_run_task(goal, timeout, request_limit=request_limit)

    async def _try_planned_execution(self, goal: str, timeout: float) -> bool | None:
        """Try to execute a goal using the deterministic planner + executor.

        Returns True/False if a plan was found and executed, or None if
        no plan was found (caller should fall back to flat loop).
        """
        from brain.executor.planner import KNOWN_RECIPES, make_plan

        target = self._extract_target_from_goal(goal)
        if target is None:
            log.info("[executor] No known recipe matches goal: {goal}", goal=goal[:80])
            return None

        # Get current inventory from bridge
        state = self.bridge.agent_states.get(self.agent_name)
        current_inv = {}
        if state and state.inventory:
            current_inv = dict(state.inventory.counts)

        plan = make_plan(target, count=1, current_inventory=current_inv)
        if plan is None:
            return None

        if not plan:
            log.info("[executor] Plan is empty — inventory already satisfies {target}", target=target)
            return True

        log.info("[executor] Plan for {target}: {n} steps", target=target, n=len(plan))
        for i, step in enumerate(plan):
            log.info(
                "[executor]   Step {n}/{total}: {task_type} {count} {target}",
                n=i + 1, total=len(plan), task_type=step.task_type, count=step.count, target=step.target,
            )

        used_command = False
        deadline = asyncio.get_event_loop().time() + timeout

        for i, step in enumerate(plan):
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                log.info("[executor] Overall timeout reached at step {n}", n=i + 1)
                break

            step_timeout = min(remaining, step.max_turns * 10.0)

            with log.span(
                "executor step {n}/{total}: {task_type} {count} {target}",
                n=i + 1,
                total=len(plan),
                task_type=step.task_type,
                count=step.count,
                target=step.target,
            ):
                assert self.executor is not None
                result = await self.executor.execute(
                    task_type=step.task_type,
                    target=step.target,
                    count=step.count,
                    max_turns=step.max_turns,
                    timeout=step_timeout,
                )

                if result.turns_used > 0:
                    used_command = True

                if not result.success:
                    log.warn(
                        "[executor] Step {n} failed: {task_type} {count} {target} — {reason}",
                        n=i + 1, task_type=step.task_type, count=step.count,
                        target=step.target, reason=result.failure_reason,
                    )
                    # Fall back to flat loop for the overall goal
                    log.info("[executor] Falling back to flat loop for: {goal}", goal=goal[:80])
                    flat_result = await self._flat_run_task(goal, max(remaining, 30))
                    return used_command or flat_result

                log.info(
                    "step {n} complete: {achieved}/{count} {target} in {turns} turns",
                    n=i + 1,
                    achieved=result.achieved_count,
                    count=step.count,
                    target=step.target,
                    turns=result.turns_used,
                )

        return used_command

    @staticmethod
    def _extract_target_from_goal(goal: str) -> str | None:
        """Extract a known recipe target from a goal string.

        Simple substring match against KNOWN_RECIPES keys.
        """
        from brain.executor.planner import KNOWN_RECIPES

        goal_lower = goal.lower()
        # Try longest match first to prefer "stone_pickaxe" over "pickaxe"
        for target in sorted(KNOWN_RECIPES, key=len, reverse=True):
            if target.replace("_", " ") in goal_lower or target in goal_lower:
                return target
        return None

    async def _flat_run_task(self, goal: str, timeout: float = 300, request_limit: int = 20) -> bool:
        """Original flat self-prompt loop for goal pursuit.

        Args:
            request_limit: Total LLM request budget across all steps.

        Returns True if the agent used at least one command.
        """
        self.goal = goal
        self._self_prompt_active = True
        self._deadline = asyncio.get_event_loop().time() + timeout
        used_command = False
        no_command_count = 0
        last_tools: set[str] = set()
        same_tool_count = 0
        step_num = 0
        cumulative_usage = Usage()
        usage_limits = UsageLimits(request_limit=request_limit)
        try:
            while self._self_prompt_active:
                remaining = self._deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    log.info("Task timed out after {timeout:.0f}s", timeout=timeout)
                    break

                step_num += 1
                prompt = (
                    f"You are self-prompting with the goal: '{goal}'. "
                    f"Check your inventory first, then decide the single next "
                    f"step to make progress. Do not repeat completed actions. Respond:"
                )

                with log.span("step {step_num}", step_num=step_num):
                    try:
                        self.refresh_system_prompt()
                        tools = self._get_current_tools()
                        tool_names = sorted(t.name for t in tools if hasattr(t, "name"))
                        log.info("focus={focus} tools={tools}", focus=self._current_focus, tools=tool_names)
                        self._tool_tracker.reset()
                        with self.agent.override(tools=tools):
                            result = await asyncio.wait_for(
                                self.agent.run(
                                    prompt,
                                    message_history=self.conversation.messages,
                                    instructions=self._system_prompt,
                                    usage_limits=usage_limits,
                                    usage=cumulative_usage,
                                ),
                                timeout=min(remaining, 120),
                            )
                    except asyncio.TimeoutError:
                        log.warn("Agent run timed out")
                        break
                    except ToolLoopError as exc:
                        log.warn("Tool loop detected: {err}, re-prompting", err=exc)
                        continue
                    except Exception as exc:
                        if "request_limit" in str(exc):
                            log.warn("Request limit reached ({usage})", usage=cumulative_usage)
                            break
                        raise

                    await self.conversation.update_from_result(result.all_messages())
                    output = result.output

                    # Log usage + tools for this step
                    tool_called = _run_used_tools(result)
                    usage = result.usage()
                    log.info(
                        "tools={tools} tokens={req_tokens}→{res_tokens}",
                        tools=sorted(tool_called) if tool_called else ["(none)"],
                        req_tokens=usage.request_tokens or 0,
                        res_tokens=usage.response_tokens or 0,
                    )

                    if tool_called:
                        used_command = True
                        no_command_count = 0
                        # Detect same-tool loop (e.g. calling craftable repeatedly)
                        if tool_called == last_tools:
                            same_tool_count += 1
                            if same_tool_count >= MAX_SAME_TOOL_REPEAT:
                                log.warn(
                                    "Same tool(s) {tools} called {count} times in a row, stopping",
                                    tools=tool_called, count=same_tool_count,
                                )
                                break
                        else:
                            same_tool_count = 1
                            last_tools = tool_called
                    else:
                        no_command_count += 1
                        if no_command_count >= MAX_NO_COMMAND:
                            log.warn(
                                "No command in last {n} prompts, stopping", n=MAX_NO_COMMAND
                            )
                            break

                    if output and output.strip():
                        await self.route_response("system", output)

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
        self._self_prompt_paused = False
        self._self_prompt_task = asyncio.create_task(self._self_prompt_loop())

    async def pause_self_prompting(self) -> None:
        """Pause the self-prompting loop (can be resumed later)."""
        if self._self_prompt_active and not self._self_prompt_paused:
            self._self_prompt_paused = True
            self._self_prompt_active = False
            if self._self_prompt_task and not self._self_prompt_task.done():
                self._self_prompt_task.cancel()
                try:
                    await self._self_prompt_task
                except (asyncio.CancelledError, Exception):
                    pass
            self._self_prompt_task = None
            log.info("Self-prompting paused")

    async def _resume_self_prompting(self) -> None:
        """Resume the self-prompting loop after a pause."""
        if self._self_prompt_paused and self.goal:
            self._self_prompt_paused = False
            self._self_prompt_active = True
            self._self_prompt_task = asyncio.create_task(self._self_prompt_loop())
            log.info("Self-prompting resumed with goal: {goal}", goal=self.goal)

    async def stop_self_prompting(self) -> None:
        """Stop the self-prompting loop permanently."""
        self._self_prompt_active = False
        self._self_prompt_paused = False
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
        last_tools: set[str] = set()
        same_tool_count = 0
        step_num = 0
        cumulative_usage = Usage()
        usage_limits = UsageLimits(request_limit=20)
        try:
            with log.span("self_prompt_loop {goal}", goal=self.goal):
                while self._self_prompt_active and self.goal:
                    step_num += 1
                    prompt = (
                        f"You are self-prompting with the goal: '{self.goal}'. "
                        f"Check your inventory first, then decide the single next "
                        f"step to make progress. Do not repeat completed actions. Respond:"
                    )

                    with log.span("step {step_num}", step_num=step_num):
                        try:
                            self.refresh_system_prompt()
                            tools = self._get_current_tools()
                            tool_names = sorted(t.name for t in tools if hasattr(t, "name"))
                            log.info("focus={focus} tools={tools}", focus=self._current_focus, tools=tool_names)
                            self._tool_tracker.reset()
                            with self.agent.override(tools=tools):
                                result = await self.agent.run(
                                    prompt,
                                    message_history=self.conversation.messages,
                                    instructions=self._system_prompt,
                                    usage_limits=usage_limits,
                                    usage=cumulative_usage,
                                )
                        except ToolLoopError as exc:
                            log.warn("Tool loop detected: {err}, re-prompting", err=exc)
                            continue
                        except Exception as exc:
                            if "request_limit" in str(exc):
                                log.warn("Request limit reached ({usage})", usage=cumulative_usage)
                                break
                            raise
                        await self.conversation.update_from_result(result.all_messages())

                        tool_called = _run_used_tools(result)
                        usage = result.usage()
                        log.info(
                            "tools={tools} tokens={req_tokens}→{res_tokens}",
                            tools=sorted(tool_called) if tool_called else ["(none)"],
                            req_tokens=usage.request_tokens or 0,
                            res_tokens=usage.response_tokens or 0,
                        )

                        if tool_called:
                            no_command_count = 0
                            if tool_called == last_tools:
                                same_tool_count += 1
                                if same_tool_count >= MAX_SAME_TOOL_REPEAT:
                                    log.warn(
                                        "Same tool(s) {tools} called {count} times in a row, stopping",
                                        tools=tool_called, count=same_tool_count,
                                    )
                                    await self.route_response(
                                        "system",
                                        f"Agent called the same tool {same_tool_count} times in a row. Stopping.",
                                    )
                                    break
                            else:
                                same_tool_count = 1
                                last_tools = tool_called
                        else:
                            no_command_count += 1
                            if no_command_count >= MAX_NO_COMMAND:
                                log.warn(
                                    "No command in last {n} self-prompts, stopping",
                                    n=MAX_NO_COMMAND,
                                )
                                await self.route_response(
                                    "system",
                                    f"Agent did not use command in the last {MAX_NO_COMMAND} auto-prompts. Stopping.",
                                )
                                break

                        if result.output and result.output.strip():
                            await self.route_response("system", result.output)

                    await asyncio.sleep(SELF_PROMPT_COOLDOWN)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Self-prompt loop error")
        finally:
            self._self_prompt_active = False
            log.info("Self-prompt loop ended")

    async def _handle_message_for_convo(self, source: str, message: str) -> str:
        """Handle a message for the ConversationManager — returns text without routing."""
        log.info("_handle_message_for_convo from {source}: {msg}", source=source, msg=message[:100])

        self.refresh_system_prompt()
        tools = self._get_current_tools()
        self._tool_tracker.reset()
        with self.agent.override(tools=tools):
            result = await self.agent.run(
                message,
                message_history=self.conversation.messages,
                instructions=self._system_prompt,
            )

        await self.conversation.update_from_result(result.all_messages())
        return result.output or ""

    def _make_conversation_tools(self) -> list[Tool]:
        """Build native Python tools for startConversation and endConversation."""

        async def start_conversation(player_name: str, message: str) -> str:
            """Start a conversation with another bot. Use this to initiate multi-bot chat."""
            return await self.convo_manager.start_conversation(player_name, message)

        async def end_conversation(player_name: str) -> str:
            """End the conversation with the given bot."""
            await self.convo_manager.end_conversation(player_name)
            return f"Ended conversation with {player_name}."

        start_schema = {
            "type": "object",
            "properties": {
                "player_name": {
                    "type": "string",
                    "description": "The name of the bot to start a conversation with.",
                },
                "message": {
                    "type": "string",
                    "description": "The message to send to start the conversation.",
                },
            },
            "required": ["player_name", "message"],
            "additionalProperties": False,
        }
        end_schema = {
            "type": "object",
            "properties": {
                "player_name": {
                    "type": "string",
                    "description": "The name of the bot to end the conversation with.",
                },
            },
            "required": ["player_name"],
            "additionalProperties": False,
        }

        return [
            Tool.from_schema(
                function=start_conversation,
                name="startConversation",
                description="Start a conversation with another bot. (FOR OTHER BOTS ONLY)",
                json_schema=start_schema,
            ),
            Tool.from_schema(
                function=end_conversation,
                name="endConversation",
                description="End the conversation with the given bot. (FOR OTHER BOTS ONLY)",
                json_schema=end_schema,
            ),
        ]

    def _make_end_goal_tool(self) -> Tool:
        """Build native ``endGoal`` tool that stops the Python self-prompt loop."""

        async def end_goal() -> str:
            """Call when you have accomplished your goal. Stops self-prompting and the current action."""
            self._self_prompt_active = False
            self.goal = None
            log.info("endGoal called — stopping self-prompt loop")
            return "Goal ended. Stopping."

        schema = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

        return Tool.from_schema(
            function=end_goal,
            name="endGoal",
            description="Call when you have accomplished your goal. Stops self-prompting and the current action.",
            json_schema=schema,
        )

    def _make_memory_tools(self) -> list[Tool]:
        """Build native Python tools for rememberHere, goToRememberedPlace, savedPlaces."""

        async def remember_here(name: str) -> str:
            """Save the current location with a given name."""
            state = self.bridge.agent_states.get(self.agent_name)
            if not state or not state.gameplay or not state.gameplay.position:
                return "Cannot save location — position not available."
            pos = state.gameplay.position
            self.memory_bank.remember_place(name, pos.x, pos.y, pos.z)
            return f'Location saved as "{name}".'

        async def go_to_remembered_place(name: str) -> str:
            """Go to a saved location."""
            pos = self.memory_bank.recall_place(name)
            if not pos:
                return f'No location named "{name}" saved.'
            return await self._execute_command(
                "goToCoordinates", {"x": pos[0], "y": pos[1], "z": pos[2], "closeness": 1}
            ) or f'Going to "{name}".'

        async def saved_places() -> str:
            """List all saved locations."""
            keys = self.memory_bank.get_keys()
            if not keys:
                return "No saved places."
            return "Saved place names: " + ", ".join(keys)

        remember_schema = {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name to remember the location as.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        }
        goto_schema = {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the location to go to.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        }
        saved_schema = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

        return [
            Tool.from_schema(
                function=remember_here,
                name="rememberHere",
                description="Save the current location with a given name.",
                json_schema=remember_schema,
            ),
            Tool.from_schema(
                function=go_to_remembered_place,
                name="goToRememberedPlace",
                description="Go to a saved location.",
                json_schema=goto_schema,
            ),
            Tool.from_schema(
                function=saved_places,
                name="savedPlaces",
                description="List all saved locations.",
                json_schema=saved_schema,
            ),
        ]

    def _make_goal_tool(self) -> Tool:
        """Build native ``goal`` tool that starts the Python self-prompt loop."""

        async def goal(selfPrompt: str) -> str:
            """Set a goal prompt to endlessly work towards with continuous self-prompting."""
            await self.start_self_prompting(selfPrompt)
            return f"Goal set: {selfPrompt}. Self-prompting started."

        schema = {
            "type": "object",
            "properties": {
                "selfPrompt": {
                    "type": "string",
                    "description": "The goal prompt.",
                },
            },
            "required": ["selfPrompt"],
            "additionalProperties": False,
        }

        return Tool.from_schema(
            function=goal,
            name="goal",
            description="Set a goal prompt to endlessly work towards with continuous self-prompting.",
            json_schema=schema,
        )

    def _make_clear_chat_tool(self) -> Tool:
        """Build native ``clearChat`` tool that clears Python conversation history."""

        async def clear_chat() -> str:
            """Clear the chat history."""
            self.conversation.clear()
            return f"{self.agent_name}'s chat history was cleared, starting new conversation from scratch."

        schema = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

        return Tool.from_schema(
            function=clear_chat,
            name="clearChat",
            description="Clear the chat history.",
            json_schema=schema,
        )

    def _make_search_wiki_tool(self) -> Tool:
        """Build native ``searchWiki`` tool — fetches from minecraft.wiki in Python."""

        async def search_wiki(query: str) -> str:
            """Search the Minecraft Wiki for the given query."""
            import aiohttp
            from bs4 import BeautifulSoup

            url = f"https://minecraft.wiki/w/{quote(query)}"
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url) as resp:
                        if resp.status == 404:
                            return f"{query} was not found on the Minecraft Wiki. Try adjusting your search term."
                        html = await resp.text()
            except Exception as exc:
                return f"Error fetching wiki: {exc}"

            soup = BeautifulSoup(html, "html.parser")
            parser_output = soup.select_one("div.mw-parser-output")
            if parser_output is None:
                return f"No content found for {query} on the Minecraft Wiki."
            for navbox in parser_output.select("table.navbox"):
                navbox.decompose()
            return parser_output.get_text().strip()

        schema = {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The query to search for.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        }

        return Tool.from_schema(
            function=search_wiki,
            name="searchWiki",
            description="Search the Minecraft Wiki for the given query.",
            json_schema=schema,
        )

    def _make_vision_tools(self) -> list[Tool]:
        """Build native Python tools for lookAtPlayer and lookAtPosition."""

        async def look_at_player(player_name: str, direction: str) -> str:
            """Look at a player or look in the same direction as the player.

            Use this to see what a player is looking at or to look directly at them.
            """
            capture = await self.bridge.capture_vision(
                self.agent_name, "player",
                {"player_name": player_name, "direction": direction},
            )
            if not capture.success:
                return capture.error or "Vision capture failed."

            prefix = (
                f"Looking in the same direction as {player_name}\n"
                if direction == "with"
                else f"Looking at player {player_name}\n"
            )

            assert self.vision_interpreter is not None
            state = self.bridge.agent_states.get(self.agent_name)
            analysis = await self.vision_interpreter.analyze(
                capture.image_base64, capture.center_block, state,
            )
            return prefix + f'Image analysis: "{analysis}"'

        async def look_at_position(x: int, y: int, z: int) -> str:
            """Look at specified coordinates and analyze what you see."""
            capture = await self.bridge.capture_vision(
                self.agent_name, "position",
                {"x": x, "y": y, "z": z},
            )
            if not capture.success:
                return capture.error or "Vision capture failed."

            assert self.vision_interpreter is not None
            state = self.bridge.agent_states.get(self.agent_name)
            analysis = await self.vision_interpreter.analyze(
                capture.image_base64, capture.center_block, state,
            )
            return f"Looking at coordinate {x}, {y}, {z}\n" + f'Image analysis: "{analysis}"'

        look_player_schema = {
            "type": "object",
            "properties": {
                "player_name": {
                    "type": "string",
                    "description": "Name of the target player.",
                },
                "direction": {
                    "type": "string",
                    "description": 'How to look ("at": look at the player, "with": look in the same direction as the player).',
                },
            },
            "required": ["player_name", "direction"],
            "additionalProperties": False,
        }

        look_pos_schema = {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "x coordinate"},
                "y": {"type": "integer", "description": "y coordinate"},
                "z": {"type": "integer", "description": "z coordinate"},
            },
            "required": ["x", "y", "z"],
            "additionalProperties": False,
        }

        return [
            Tool.from_schema(
                function=look_at_player,
                name="lookAtPlayer",
                description="Look at a player or look in the same direction as the player.",
                json_schema=look_player_schema,
            ),
            Tool.from_schema(
                function=look_at_position,
                name="lookAtPosition",
                description="Look at specified coordinates and analyze what you see.",
                json_schema=look_pos_schema,
            ),
        ]

    def refresh_system_prompt(self) -> None:
        """Render the system prompt locally from the latest bridge state."""
        state = self.bridge.agent_states.get(self.agent_name)
        if state is None:
            log.warn("No state available for {name}, keeping previous prompt", name=self.agent_name)
            return
        self._system_prompt = render_system_prompt(
            template=TOOL_USE_SYSTEM_TEMPLATE,
            state=state,
            agent_name=self.agent_name,
            memory=self.conversation.memory,
            goal=self.goal,
        )

    async def _execute_command(self, command_name: str, args: dict[str, Any]) -> str | None:
        """Send a command to JS via bridge, await result.

        Uses ``_command_lock`` to serialize execution — Minecraft can only
        run one action at a time, so parallel tool calls must queue up.
        """
        async with self._command_lock:
            with log.span("execute_command {command_name}", command_name=command_name, args=args):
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
                        "args": args,
                        "source": "system",
                    },
                )

                try:
                    return await asyncio.wait_for(future, timeout=cmd_timeout)
                except asyncio.TimeoutError:
                    self.bridge._pending_execute_commands.pop(request_id, None)
                    log.warn("Command {cmd} timed out after {timeout:.0f}s", cmd=command_name, timeout=cmd_timeout)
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


def _run_used_tools(result: Any) -> set[str]:
    """Return the set of tool names called in a PydanticAI run result.

    Truthy when at least one tool was called, so existing ``if tool_called``
    checks still work.
    """
    names: set[str] = set()
    for msg in result.all_messages():
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if hasattr(part, "tool_name"):
                    names.add(part.tool_name)
    return names
