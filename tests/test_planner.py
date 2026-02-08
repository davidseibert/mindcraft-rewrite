"""Tests for executor/planner.py — deterministic planner."""

from __future__ import annotations

from mindcraft_brain.executor.planner import (
    KNOWN_RECIPES,
    PlanStep,
    make_plan,
)
from mindcraft_brain.executor.task_tools import TASK_TOOL_SETS


class TestPlanStep:
    def test_construction(self) -> None:
        step = PlanStep("gather", "oak_log", 4)
        assert step.task_type == "gather"
        assert step.target == "oak_log"
        assert step.count == 4
        assert step.max_turns == 15

    def test_custom_max_turns(self) -> None:
        step = PlanStep("craft", "shears", 1, max_turns=10)
        assert step.max_turns == 10


class TestKnownRecipes:
    def test_all_steps_have_valid_task_types(self) -> None:
        valid_types = set(TASK_TOOL_SETS.keys())
        for target, steps in KNOWN_RECIPES.items():
            for step in steps:
                assert step.task_type in valid_types, (
                    f"Step in {target!r} has invalid task_type {step.task_type!r}"
                )

    def test_all_steps_have_positive_count(self) -> None:
        for target, steps in KNOWN_RECIPES.items():
            for step in steps:
                assert step.count > 0, (
                    f"Step in {target!r} has non-positive count {step.count}"
                )

    def test_all_steps_have_positive_max_turns(self) -> None:
        for target, steps in KNOWN_RECIPES.items():
            for step in steps:
                assert step.max_turns > 0, (
                    f"Step in {target!r} has non-positive max_turns {step.max_turns}"
                )

    def test_shears_ends_with_craft_shears(self) -> None:
        steps = KNOWN_RECIPES["shears"]
        assert steps[-1].task_type == "craft"
        assert steps[-1].target == "shears"


class TestMakePlan:
    def test_known_target_returns_plan(self) -> None:
        plan = make_plan("shears")
        assert plan is not None
        assert len(plan) > 0

    def test_unknown_target_returns_none(self) -> None:
        assert make_plan("diamond_sword") is None

    def test_empty_plan_when_fully_satisfied(self) -> None:
        inv = {"shears": 1}
        # shears recipe ends with "craft shears 1". If we already have it, skip.
        # But the plan checks each intermediate step too, so we need full inv.
        plan = make_plan("shears", current_inventory={
            "oak_log": 4, "oak_planks": 4, "stick": 2,
            "crafting_table": 1, "wooden_pickaxe": 1,
            "cobblestone": 3, "stone_pickaxe": 1,
            "iron_ore": 2, "coal": 1, "furnace": 1,
            "iron_ingot": 2, "shears": 1,
        })
        assert plan is not None
        assert len(plan) == 0

    def test_skips_steps_when_inventory_satisfies(self) -> None:
        """If we already have oak_log, skip the gather oak_log step."""
        plan_without = make_plan("wooden_pickaxe")
        plan_with = make_plan("wooden_pickaxe", current_inventory={"oak_log": 4})
        assert plan_without is not None
        assert plan_with is not None
        assert len(plan_with) < len(plan_without)
        # First step of plan_with should NOT be gather oak_log
        assert not (plan_with[0].task_type == "gather" and plan_with[0].target == "oak_log")

    def test_adjusts_count_for_partial_inventory(self) -> None:
        """If we need 4 oak_log but have 2, gather only 2."""
        plan = make_plan("wooden_pickaxe", current_inventory={"oak_log": 2})
        assert plan is not None
        gather_logs = [s for s in plan if s.task_type == "gather" and s.target == "oak_log"]
        assert len(gather_logs) == 1
        assert gather_logs[0].count == 2

    def test_plan_steps_have_valid_task_types(self) -> None:
        valid_types = set(TASK_TOOL_SETS.keys())
        for target in KNOWN_RECIPES:
            plan = make_plan(target)
            assert plan is not None
            for step in plan:
                assert step.task_type in valid_types

    def test_count_param_unused_but_accepted(self) -> None:
        """The count param is accepted for future use."""
        plan = make_plan("shears", count=2)
        assert plan is not None
