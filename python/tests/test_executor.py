"""Tests for executor/executor.py — TaskExecutor sub-agent."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from mindcraft_brain.executor.executor import (
    DEFAULT_MAX_TURNS,
    TASK_PROMPTS,
    ExecutorResult,
    TaskExecutor,
)
from mindcraft_brain.executor.task_tools import TASK_TOOL_SETS
from mindcraft_brain.models.state import (
    ActionState,
    AgentFullState,
    Equipment,
    GameplayState,
    InventoryState,
    ModesState,
    NearbyState,
    Position,
    SurroundingsState,
)


def _make_full_state(name: str = "andy", inventory: dict[str, int] | None = None) -> AgentFullState:
    """Build a realistic AgentFullState for tests."""
    counts = inventory or {}
    return AgentFullState(
        name=name,
        gameplay=GameplayState(
            position=Position(x=0, y=64, z=0),
            dimension="overworld", gamemode="survival",
            health=20, hunger=20, biome="plains",
            weather="Clear", timeOfDay=6000, timeLabel="Noon",
        ),
        action=ActionState(current="Idle", isIdle=True),
        surroundings=SurroundingsState(below="dirt", legs="air", head="air"),
        inventory=InventoryState(
            counts=counts, stacksUsed=len(counts), totalSlots=36,
            equipment=Equipment(),
        ),
        nearby=NearbyState(humanPlayers=[], botPlayers=[], entityTypes=[]),
        modes=ModesState(summary=""),
    )


# Dummy execute_fn for building tools
async def _noop_execute(name: str, text: str) -> str | None:
    return None


@pytest.fixture
def mock_bridge():
    bridge = MagicMock()
    bridge.agent_states = {"andy": _make_full_state("andy", {"oak_log": 3})}
    return bridge


@pytest.fixture
def executor(mock_bridge):
    return TaskExecutor(
        bridge=mock_bridge,
        model="test",
        agent_name="andy",
        execute_fn=_noop_execute,
    )


class TestExecutorResult:
    def test_success_result(self) -> None:
        r = ExecutorResult(
            success=True, task_type="gather", target="oak_log",
            target_count=4, achieved_count=4, turns_used=3,
        )
        assert r.success is True
        assert r.failure_reason is None

    def test_failure_result(self) -> None:
        r = ExecutorResult(
            success=False, task_type="craft", target="shears",
            target_count=1, achieved_count=0, turns_used=15,
            failure_reason="Reached max turns (15)",
        )
        assert r.success is False
        assert r.failure_reason is not None


class TestTaskExecutorInit:
    def test_has_tool_sets_for_all_types(self, executor: TaskExecutor) -> None:
        assert set(executor._tool_sets.keys()) == set(TASK_TOOL_SETS.keys())

    def test_tool_sets_are_non_empty(self, executor: TaskExecutor) -> None:
        for task_type, tools in executor._tool_sets.items():
            assert len(tools) > 0, f"Task type {task_type!r} has no tools"

    def test_blocked_commands_respected(self, mock_bridge) -> None:
        ex = TaskExecutor(
            bridge=mock_bridge, model="test", agent_name="andy",
            execute_fn=_noop_execute, blocked_commands=["inventory"],
        )
        for task_type, tools in ex._tool_sets.items():
            names = {t.name for t in tools}
            assert "inventory" not in names, (
                f"inventory found in task type {task_type!r}"
            )


class TestCheckInventory:
    def test_item_present(self, executor: TaskExecutor) -> None:
        assert executor._check_inventory("oak_log") == 3

    def test_item_missing(self, executor: TaskExecutor) -> None:
        assert executor._check_inventory("diamond") == 0

    def test_no_state(self, executor: TaskExecutor) -> None:
        executor.bridge.agent_states = {}
        assert executor._check_inventory("oak_log") == 0


class TestRenderPrompt:
    def test_all_task_types_have_prompts(self) -> None:
        for task_type in TASK_TOOL_SETS:
            assert task_type in TASK_PROMPTS, (
                f"No prompt template for task type {task_type!r}"
            )

    def test_substitutes_placeholders(self, executor: TaskExecutor) -> None:
        prompt = executor._render_prompt("gather", "oak_log", 4)
        assert "oak_log" in prompt
        assert "4" in prompt

    def test_unknown_type_returns_fallback(self, executor: TaskExecutor) -> None:
        prompt = executor._render_prompt("unknown", "diamond", 1)
        assert "diamond" in prompt


class TestExecute:
    @pytest.mark.asyncio
    async def test_unknown_task_type_returns_failure(self, executor: TaskExecutor) -> None:
        result = await executor.execute("fishing", "salmon", 1)
        assert result.success is False
        assert result.turns_used == 0
        assert "Unknown task type" in (result.failure_reason or "")

    @pytest.mark.asyncio
    async def test_already_have_enough_returns_success(self, mock_bridge) -> None:
        mock_bridge.agent_states = {
            "andy": _make_full_state("andy", {"oak_log": 10})
        }
        ex = TaskExecutor(
            bridge=mock_bridge, model="test", agent_name="andy",
            execute_fn=_noop_execute,
        )
        result = await ex.execute("gather", "oak_log", 5)
        assert result.success is True
        assert result.turns_used == 0
        assert result.achieved_count >= 5
