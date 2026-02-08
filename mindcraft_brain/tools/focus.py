"""Focus-based tool selection — reduces tool overload for the LLM.

Instead of presenting all 55 tools on every call, the agent exposes a
core set (~13 tools) plus one focus area (~6-10 tools) at a time.  The
``setFocus`` meta-tool lets the LLM switch focus areas mid-conversation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Coroutine

from pydantic_ai import Tool

from mindcraft_brain.tools.commands import ALL_COMMANDS, CommandDef
from mindcraft_brain.tools.tool_builder import ExecuteFn, build_tools, filter_commands

if TYPE_CHECKING:
    from mindcraft_brain.agent.minecraft_agent import MinecraftAgent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core commands — always available regardless of focus
# ---------------------------------------------------------------------------

CORE_COMMANDS: list[str] = [
    # Queries
    "stats",
    "inventory",
    "nearbyBlocks",
    "entities",
    "craftable",
    "help",
    # Movement
    "goToPlayer",
    "goToCoordinates",
    "stop",
    "searchForBlock",
    "searchForEntity",
    # Meta
    "endGoal",
]

# ---------------------------------------------------------------------------
# Focus areas — each maps to a list of *additional* command names
# (core commands are always included and don't need to be listed here,
#  but listing them is harmless — dedup happens in get_tools_for_focus)
# ---------------------------------------------------------------------------

FOCUS_AREAS: dict[str, list[str]] = {
    "gather": [
        "collectBlocks",
        "digDown",
        "goToSurface",
        "equip",
        "moveAway",
        "attack",
        "rememberHere",
        "goToRememberedPlace",
        "savedPlaces",
    ],
    "craft": [
        "craftRecipe",
        "smeltItem",
        "clearFurnace",
        "getCraftingPlan",
        "searchWiki",
        "placeHere",
    ],
    "build": [
        "placeHere",
        "useOn",
        "collectBlocks",
        "digDown",
        "lookAtPosition",
    ],
    "combat": [
        "attack",
        "attackPlayer",
        "equip",
        "consume",
        "moveAway",
        "searchForEntity",
    ],
    "manage": [
        "givePlayer",
        "putInChest",
        "takeFromChest",
        "viewChest",
        "discard",
        "consume",
        "equip",
        "showVillagerTrades",
        "tradeWithVillager",
        "goToBed",
        "followPlayer",
    ],
    "converse": [
        "startConversation",
        "endConversation",
        "lookAtPlayer",
        "lookAtPosition",
    ],
    "control": [
        "setMode",
        "modes",
        "stay",
        "stfu",
        "restart",
        "clearChat",
        "goal",
        # newAction is handled as a custom tool by MinecraftAgent when coding is enabled
    ],
}

DEFAULT_FOCUS: str = "gather"


def get_tools_for_focus(focus: str) -> list[str]:
    """Return deduplicated list of command names for core + the given focus."""
    if focus not in FOCUS_AREAS:
        raise ValueError(f"Unknown focus area: {focus!r}. Valid: {sorted(FOCUS_AREAS)}")
    combined = list(CORE_COMMANDS)
    for name in FOCUS_AREAS[focus]:
        if name not in combined:
            combined.append(name)
    return combined


def build_focused_tools(
    focus: str,
    all_commands: list[CommandDef],
    execute_fn: ExecuteFn,
    blocked: list[str] | None = None,
) -> list[Tool]:
    """Build PydanticAI Tools for core + given focus, minus blocked."""
    wanted_names = set(get_tools_for_focus(focus))
    if blocked:
        wanted_names -= set(blocked)
    wanted = [cmd for cmd in all_commands if cmd.name in wanted_names]
    return build_tools(wanted, execute_fn)


def make_set_focus_tool(agent: MinecraftAgent) -> Tool:
    """Build the ``setFocus`` PydanticAI Tool that switches the agent's focus area."""

    async def set_focus(focus_name: str) -> str:
        """Switch tool focus area. Available areas: gather, craft, build, combat, manage, converse, control."""
        if focus_name not in FOCUS_AREAS:
            valid = ", ".join(sorted(FOCUS_AREAS))
            return f"Unknown focus '{focus_name}'. Valid focus areas: {valid}"

        agent._current_focus = focus_name
        tool_names = get_tools_for_focus(focus_name)
        logger.info("Focus changed to '%s' (%d tools)", focus_name, len(tool_names))
        return (
            f"Focus changed to '{focus_name}'. "
            f"Available tools ({len(tool_names) + 1}): "  # +1 for setFocus itself
            + ", ".join(tool_names + ["setFocus"])
        )

    schema = {
        "type": "object",
        "properties": {
            "focus_name": {
                "type": "string",
                "description": (
                    "The focus area to switch to. One of: "
                    + ", ".join(sorted(FOCUS_AREAS))
                ),
            },
        },
        "required": ["focus_name"],
        "additionalProperties": False,
    }

    return Tool.from_schema(
        function=set_focus,
        name="setFocus",
        description=(
            "Switch which tools are available. Focus areas: "
            "gather (mining, collecting), craft (crafting, smelting), "
            "build (placing blocks), combat (fighting), "
            "manage (inventory, chests, trading), converse (multi-bot chat), "
            "control (modes, settings). Core tools (movement, queries) are always available."
        ),
        json_schema=schema,
    )


def build_all_focused_tool_sets(
    all_commands: list[CommandDef],
    execute_fn: ExecuteFn,
    blocked: list[str] | None = None,
) -> dict[str, list[Tool]]:
    """Pre-build tool lists for every focus area. Returns {focus_name: [Tool, ...]}."""
    return {
        focus: build_focused_tools(focus, all_commands, execute_fn, blocked)
        for focus in FOCUS_AREAS
    }
