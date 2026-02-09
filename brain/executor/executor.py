"""Task executor sub-agent — focused execution with minimal tools.

Each executor instance handles one specific task (e.g. "gather 4 oak_log")
with a task-type-specific tool set and system prompt. It runs a self-prompt
loop and checks inventory after each turn for deterministic success detection.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import logfire
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import UsageLimits

from brain.executor.task_tools import TASK_TOOL_SETS, build_all_task_tool_sets
from brain.tools.tool_builder import ExecuteFn

if TYPE_CHECKING:
    from pydantic_ai import Tool

    from brain.bridge.client import MindcraftBridge

log = logfire.with_tags("executor")

DEFAULT_MAX_TURNS = 15
DEFAULT_TIMEOUT = 120.0

# ---------------------------------------------------------------------------
# Task-type-specific system prompts — short, imperative, ~4 lines each
# ---------------------------------------------------------------------------

TASK_PROMPTS: dict[str, str] = {
    "gather": (
        "You are a Minecraft bot. Your ONLY job is to gather {count} {target}.\n"
        "Search for the block, then collect it. Equip better tools if available.\n"
        "Do NOT craft, smelt, or do anything else. Focus only on gathering.\n"
        "Call ONE action tool per response. Check inventory to track progress."
    ),
    "craft": (
        "You are a Minecraft bot. Your ONLY job is to craft {count} {target}.\n"
        "Check your inventory and crafting plan first. Place a crafting table if needed.\n"
        "Do NOT gather resources or explore. You should already have the materials.\n"
        "Call ONE action tool per response."
    ),
    "smelt": (
        "You are a Minecraft bot. Your ONLY job is to smelt {count} {target}.\n"
        "Place a furnace if needed, then smelt the ore. Clear furnace to collect output.\n"
        "Do NOT gather resources or explore. You should already have the materials.\n"
        "Call ONE action tool per response."
    ),
    "hunt": (
        "You are a Minecraft bot. Your ONLY job is to hunt and kill entities to get {count} {target}.\n"
        "Search for the entity, equip a weapon, and attack. Check stats for your health.\n"
        "Do NOT craft, gather blocks, or do anything else. Focus only on hunting.\n"
        "Call ONE action tool per response."
    ),
}


@dataclass
class ExecutorResult:
    """Result of a single executor run."""

    success: bool
    task_type: str
    target: str
    target_count: int
    achieved_count: int
    turns_used: int
    failure_reason: str | None = None


class TaskExecutor:
    """Focused executor sub-agent for specific task types."""

    def __init__(
        self,
        bridge: MindcraftBridge,
        model: str,
        agent_name: str,
        execute_fn: ExecuteFn,
        blocked_commands: list[str] | None = None,
    ) -> None:
        self.bridge = bridge
        self.model = model
        self.agent_name = agent_name

        # Pre-build tool sets for all task types (like focus system)
        self._tool_sets = build_all_task_tool_sets(execute_fn, blocked_commands)

    def _check_inventory(self, item: str) -> int:
        """Read current inventory count for an item from bridge state."""
        state = self.bridge.agent_states.get(self.agent_name)
        if state is None or state.inventory is None:
            return 0
        return state.inventory.counts.get(item, 0)

    def _render_prompt(self, task_type: str, target: str, count: int) -> str:
        """Render the task-specific system prompt with placeholders filled."""
        template = TASK_PROMPTS.get(task_type)
        if template is None:
            return f"Gather/craft/smelt/hunt {count} {target}."
        return template.format(target=target, count=count)

    async def execute(
        self,
        task_type: str,
        target: str,
        count: int,
        max_turns: int = DEFAULT_MAX_TURNS,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> ExecutorResult:
        """Execute a single focused task.

        Args:
            task_type: One of "gather", "craft", "smelt", "hunt".
            target: Item/block name (e.g. "oak_log", "shears").
            count: How many to acquire.
            max_turns: Maximum LLM turns before giving up.
            timeout: Hard timeout in seconds.

        Returns:
            ExecutorResult with success/failure info.
        """
        # Validate task type
        if task_type not in TASK_TOOL_SETS:
            return ExecutorResult(
                success=False,
                task_type=task_type,
                target=target,
                target_count=count,
                achieved_count=0,
                turns_used=0,
                failure_reason=f"Unknown task type: {task_type!r}",
            )

        # Check if already satisfied
        current = self._check_inventory(target)
        if current >= count:
            log.info(
                "[executor] Already have {current}/{count} {target} — skipping",
                current=current, count=count, target=target,
            )
            return ExecutorResult(
                success=True,
                task_type=task_type,
                target=target,
                target_count=count,
                achieved_count=current,
                turns_used=0,
            )

        # Set up executor agent with fresh context
        tools = self._tool_sets[task_type]
        # Each step gets its own Agent with a generous request limit
        # (default 50 is too low for multi-step plans)
        agent = Agent(self.model)
        usage_limits = UsageLimits(request_limit=max_turns + 5)
        system_prompt = self._render_prompt(task_type, target, count)

        turns_used = 0
        no_tool_count = 0
        deadline = asyncio.get_event_loop().time() + timeout

        log.info(
            "[executor] Starting {task_type} {count} {target} (have {current}, max_turns={max_turns})",
            task_type=task_type, count=count, target=target, current=current, max_turns=max_turns,
        )

        while turns_used < max_turns:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                log.info("[executor] Timeout reached for {task_type} {target}", task_type=task_type, target=target)
                break

            prompt = (
                f"You need {count} {target}. You currently have "
                f"{self._check_inventory(target)}. What is the next step?"
            )

            try:
                with agent.override(tools=tools):
                    result = await asyncio.wait_for(
                        agent.run(
                            prompt,
                            instructions=system_prompt,
                            usage_limits=usage_limits,
                        ),
                        timeout=min(remaining, 60),
                    )
            except asyncio.TimeoutError:
                log.warn("[executor] LLM call timed out for {task_type} {target}", task_type=task_type, target=target)
                break
            except Exception as exc:
                if "request_limit" in str(exc):
                    log.warn("[executor] Request limit reached for {task_type} {target}: {exc}", task_type=task_type, target=target, exc=exc)
                    break
                raise

            turns_used += 1

            # Check if any tool was called
            tool_called = _result_used_tools(result)
            if tool_called:
                no_tool_count = 0
            else:
                no_tool_count += 1
                if no_tool_count >= 3:
                    log.warn(
                        "[executor] No tool calls in last 3 turns for {task_type} {target}",
                        task_type=task_type, target=target,
                    )
                    break

            # Deterministic success check — read inventory from bridge
            achieved = self._check_inventory(target)
            if achieved >= count:
                log.info(
                    "[executor] Success: {task_type} {achieved}/{count} {target} in {turns_used} turns",
                    task_type=task_type, achieved=achieved, count=count, target=target, turns_used=turns_used,
                )
                return ExecutorResult(
                    success=True,
                    task_type=task_type,
                    target=target,
                    target_count=count,
                    achieved_count=achieved,
                    turns_used=turns_used,
                )

            await asyncio.sleep(1.0)

        # Failed — report what we achieved
        achieved = self._check_inventory(target)
        reason = (
            f"Reached max turns ({max_turns})"
            if turns_used >= max_turns
            else "Timeout or no progress"
        )
        log.info(
            "[executor] Failed: {task_type} {achieved}/{count} {target} after {turns_used} turns ({reason})",
            task_type=task_type, achieved=achieved, count=count, target=target, turns_used=turns_used, reason=reason,
        )
        return ExecutorResult(
            success=False,
            task_type=task_type,
            target=target,
            target_count=count,
            achieved_count=achieved,
            turns_used=turns_used,
            failure_reason=reason,
        )


def _result_used_tools(result: Any) -> bool:
    """Check if a PydanticAI run result included any tool calls."""
    for msg in result.all_messages():
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if hasattr(part, "tool_name"):
                    return True
    return False
