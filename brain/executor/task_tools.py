"""Task-type tool sets — tighter than focus areas.

Each task type (gather, craft, smelt, hunt) gets a minimal set of commands
so the executor sub-agent isn't overwhelmed with irrelevant tools.
"""

from __future__ import annotations

from pydantic_ai import Tool

from mindcraft_brain.tools.commands import ALL_COMMANDS, CommandDef
from mindcraft_brain.tools.tool_builder import ExecuteFn, build_tools, filter_commands

# ---------------------------------------------------------------------------
# Task-specific command sets — much tighter than focus areas
# ---------------------------------------------------------------------------

TASK_TOOL_SETS: dict[str, list[str]] = {
    "gather": [
        "searchForBlock",
        "collectBlocks",
        "equip",
        "nearbyBlocks",
        "inventory",
        "stats",
        "goToCoordinates",
        "digDown",
        "goToSurface",
    ],
    "craft": [
        "craftRecipe",
        "getCraftingPlan",
        "inventory",
        "nearbyBlocks",
        "placeHere",
        "searchForBlock",
    ],
    "smelt": [
        "smeltItem",
        "clearFurnace",
        "inventory",
        "nearbyBlocks",
        "placeHere",
        "searchForBlock",
        "collectBlocks",
    ],
    "hunt": [
        "searchForEntity",
        "attack",
        "entities",
        "stats",
        "equip",
        "goToCoordinates",
    ],
}


def get_commands_for_task_type(task_type: str) -> list[CommandDef]:
    """Return the CommandDefs for a given task type.

    Raises ValueError if the task type is unknown.
    """
    if task_type not in TASK_TOOL_SETS:
        raise ValueError(
            f"Unknown task type: {task_type!r}. Valid: {sorted(TASK_TOOL_SETS)}"
        )
    wanted_names = set(TASK_TOOL_SETS[task_type])
    return [cmd for cmd in ALL_COMMANDS if cmd.name in wanted_names]


def build_task_tools(
    task_type: str,
    execute_fn: ExecuteFn,
    blocked: list[str] | None = None,
) -> list[Tool]:
    """Build PydanticAI Tools for the given task type, minus blocked commands."""
    commands = get_commands_for_task_type(task_type)
    if blocked:
        commands = filter_commands(commands, blocked)
    return build_tools(commands, execute_fn)


def build_all_task_tool_sets(
    execute_fn: ExecuteFn,
    blocked: list[str] | None = None,
) -> dict[str, list[Tool]]:
    """Pre-build tool lists for every task type. Returns {task_type: [Tool, ...]}."""
    return {
        task_type: build_task_tools(task_type, execute_fn, blocked)
        for task_type in TASK_TOOL_SETS
    }
