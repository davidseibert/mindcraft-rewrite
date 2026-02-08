"""Tests for focus-based tool selection."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from mindcraft_brain.tools.commands import ALL_COMMANDS
from mindcraft_brain.tools.focus import (
    CORE_COMMANDS,
    DEFAULT_FOCUS,
    FOCUS_AREAS,
    build_all_focused_tool_sets,
    build_focused_tools,
    get_tools_for_focus,
    make_set_focus_tool,
)

ALL_COMMAND_NAMES = {cmd.name for cmd in ALL_COMMANDS}


async def _noop_execute(name: str, text: str) -> str | None:
    return "ok"


# ---------------------------------------------------------------------------
# get_tools_for_focus
# ---------------------------------------------------------------------------


def test_core_commands_always_present():
    """Every focus includes all core commands."""
    for focus in FOCUS_AREAS:
        names = get_tools_for_focus(focus)
        for core_cmd in CORE_COMMANDS:
            assert core_cmd in names, f"{core_cmd} missing from focus '{focus}'"


def test_focus_areas_valid():
    """All command names referenced in FOCUS_AREAS exist in ALL_COMMANDS."""
    for focus, cmd_names in FOCUS_AREAS.items():
        for name in cmd_names:
            assert name in ALL_COMMAND_NAMES, (
                f"Unknown command '{name}' in focus '{focus}'"
            )


def test_core_commands_valid():
    """All command names in CORE_COMMANDS exist in ALL_COMMANDS."""
    for name in CORE_COMMANDS:
        assert name in ALL_COMMAND_NAMES, f"Unknown core command '{name}'"


def test_no_duplicate_in_focus():
    """get_tools_for_focus returns unique names (no duplicates)."""
    for focus in FOCUS_AREAS:
        names = get_tools_for_focus(focus)
        assert len(names) == len(set(names)), f"Duplicates in focus '{focus}'"


def test_default_focus_valid():
    """DEFAULT_FOCUS is a valid focus area."""
    assert DEFAULT_FOCUS in FOCUS_AREAS


def test_unknown_focus_raises():
    """get_tools_for_focus raises ValueError for unknown focus."""
    with pytest.raises(ValueError, match="Unknown focus area"):
        get_tools_for_focus("nonexistent")


def test_all_commands_reachable():
    """Every command in ALL_COMMANDS appears in at least one focus or core.

    newAction is excluded — it's handled as a custom tool by MinecraftAgent.
    """
    reachable: set[str] = set(CORE_COMMANDS)
    for cmd_names in FOCUS_AREAS.values():
        reachable.update(cmd_names)
    for cmd in ALL_COMMANDS:
        if cmd.name == "newAction":
            continue  # Custom tool, not in focus areas
        assert cmd.name in reachable, (
            f"Command '{cmd.name}' is not reachable from any focus area or core"
        )


# ---------------------------------------------------------------------------
# build_focused_tools
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_focused_tools_count():
    """Correct number of tools for a focus (core + focus-specific, deduped)."""
    tools = build_focused_tools("gather", ALL_COMMANDS, _noop_execute)
    expected_names = get_tools_for_focus("gather")
    assert len(tools) == len(expected_names)


@pytest.mark.asyncio
async def test_build_focused_tools_respects_blocked():
    """Blocked commands are excluded from focused tools."""
    blocked = ["collectBlocks", "stats"]
    tools = build_focused_tools("gather", ALL_COMMANDS, _noop_execute, blocked=blocked)
    tool_names = {t.name for t in tools}
    assert "collectBlocks" not in tool_names
    assert "stats" not in tool_names


@pytest.mark.asyncio
async def test_build_all_focused_tool_sets():
    """build_all_focused_tool_sets returns one entry per focus area."""
    all_sets = build_all_focused_tool_sets(ALL_COMMANDS, _noop_execute)
    assert set(all_sets.keys()) == set(FOCUS_AREAS.keys())
    for focus, tools in all_sets.items():
        expected = get_tools_for_focus(focus)
        assert len(tools) == len(expected), f"Wrong count for focus '{focus}'"


# ---------------------------------------------------------------------------
# make_set_focus_tool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_focus_tool_updates_agent():
    """Calling setFocus changes _current_focus on the agent."""
    mock_agent = MagicMock()
    mock_agent._current_focus = "gather"
    tool = make_set_focus_tool(mock_agent)

    result = await tool.function(focus_name="craft")
    assert mock_agent._current_focus == "craft"
    assert "craft" in result


@pytest.mark.asyncio
async def test_set_focus_invalid_name():
    """setFocus with invalid name returns error and doesn't change focus."""
    mock_agent = MagicMock()
    mock_agent._current_focus = "gather"
    tool = make_set_focus_tool(mock_agent)

    result = await tool.function(focus_name="invalid")
    assert mock_agent._current_focus == "gather"
    assert "Unknown focus" in result


@pytest.mark.asyncio
async def test_set_focus_returns_tool_list():
    """setFocus return value lists available tools."""
    mock_agent = MagicMock()
    mock_agent._current_focus = "gather"
    tool = make_set_focus_tool(mock_agent)

    result = await tool.function(focus_name="craft")
    # Should mention setFocus and some craft tools
    assert "setFocus" in result
    assert "craftRecipe" in result
