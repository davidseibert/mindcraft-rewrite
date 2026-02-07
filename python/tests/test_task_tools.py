"""Tests for executor/task_tools.py — task-type tool sets."""

from __future__ import annotations

import pytest

from mindcraft_brain.tools.commands import ALL_COMMANDS
from mindcraft_brain.executor.task_tools import (
    TASK_TOOL_SETS,
    build_all_task_tool_sets,
    build_task_tools,
    get_commands_for_task_type,
)

# Collect all known command names for validation
ALL_COMMAND_NAMES = {cmd.name for cmd in ALL_COMMANDS}


# Dummy execute_fn for building tools
async def _noop_execute(name: str, text: str) -> str | None:
    return None


class TestTaskToolSets:
    """Validate the static TASK_TOOL_SETS registry."""

    def test_all_command_names_are_valid(self) -> None:
        """Every command name in TASK_TOOL_SETS must exist in ALL_COMMANDS."""
        for task_type, names in TASK_TOOL_SETS.items():
            for name in names:
                assert name in ALL_COMMAND_NAMES, (
                    f"{name!r} in task type {task_type!r} not found in ALL_COMMANDS"
                )

    def test_gather_has_collect_blocks(self) -> None:
        assert "collectBlocks" in TASK_TOOL_SETS["gather"]

    def test_craft_has_craft_recipe(self) -> None:
        assert "craftRecipe" in TASK_TOOL_SETS["craft"]

    def test_smelt_has_smelt_item(self) -> None:
        assert "smeltItem" in TASK_TOOL_SETS["smelt"]

    def test_hunt_has_attack(self) -> None:
        assert "attack" in TASK_TOOL_SETS["hunt"]

    def test_task_sets_are_smaller_than_all_commands(self) -> None:
        """Each task set should be a small subset of ALL_COMMANDS."""
        for task_type, names in TASK_TOOL_SETS.items():
            assert len(names) < len(ALL_COMMANDS), (
                f"Task type {task_type!r} has {len(names)} commands, "
                f"expected fewer than {len(ALL_COMMANDS)}"
            )

    def test_task_sets_have_at_least_four_commands(self) -> None:
        for task_type, names in TASK_TOOL_SETS.items():
            assert len(names) >= 4, (
                f"Task type {task_type!r} has only {len(names)} commands"
            )


class TestGetCommandsForTaskType:
    def test_returns_command_defs_for_gather(self) -> None:
        cmds = get_commands_for_task_type("gather")
        names = {c.name for c in cmds}
        assert "collectBlocks" in names
        assert "inventory" in names

    def test_unknown_task_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task type"):
            get_commands_for_task_type("fishing")

    def test_count_matches_set(self) -> None:
        for task_type, expected_names in TASK_TOOL_SETS.items():
            cmds = get_commands_for_task_type(task_type)
            assert len(cmds) == len(expected_names)


class TestBuildTaskTools:
    def test_returns_correct_count(self) -> None:
        tools = build_task_tools("craft", _noop_execute)
        expected = len(TASK_TOOL_SETS["craft"])
        assert len(tools) == expected

    def test_blocked_commands_excluded(self) -> None:
        tools = build_task_tools("gather", _noop_execute, blocked=["collectBlocks"])
        names = {t.name for t in tools}
        assert "collectBlocks" not in names
        assert "inventory" in names

    def test_unknown_task_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task type"):
            build_task_tools("unknown", _noop_execute)


class TestBuildAllTaskToolSets:
    def test_covers_all_types(self) -> None:
        result = build_all_task_tool_sets(_noop_execute)
        assert set(result.keys()) == set(TASK_TOOL_SETS.keys())

    def test_blocked_commands_respected(self) -> None:
        result = build_all_task_tool_sets(_noop_execute, blocked=["inventory"])
        for task_type, tools in result.items():
            names = {t.name for t in tools}
            assert "inventory" not in names
