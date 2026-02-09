"""Deterministic planner — pure Python, no LLM.

Given a target item and current inventory, produces a list of PlanSteps
that the executor can follow. Returns None for unknown targets (caller
falls back to the flat self-prompt loop).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlanStep:
    """A single step in an execution plan."""

    task_type: str  # "gather", "craft", "smelt", "hunt"
    target: str  # block/item name, e.g. "oak_log", "shears"
    count: int  # how many to acquire
    max_turns: int = 15


# ---------------------------------------------------------------------------
# Known recipes — manually encoded crafting chains
# ---------------------------------------------------------------------------

KNOWN_RECIPES: dict[str, list[PlanStep]] = {
    "oak_planks": [
        PlanStep("craft", "oak_planks", 1),
    ],
    "stick": [
        PlanStep("craft", "oak_planks", 1),
        PlanStep("craft", "stick", 1),
    ],
    "crafting_table": [
        PlanStep("craft", "oak_planks", 1),
        PlanStep("craft", "crafting_table", 1),
    ],
    "wooden_pickaxe": [
        PlanStep("gather", "oak_log", 4),
        PlanStep("craft", "oak_planks", 1),
        PlanStep("craft", "stick", 1),
        PlanStep("craft", "crafting_table", 1),
        PlanStep("craft", "wooden_pickaxe", 1),
    ],
    "stone_pickaxe": [
        PlanStep("gather", "oak_log", 4),
        PlanStep("craft", "oak_planks", 1),
        PlanStep("craft", "stick", 1),
        PlanStep("craft", "crafting_table", 1),
        PlanStep("craft", "wooden_pickaxe", 1),
        PlanStep("gather", "cobblestone", 3),
        PlanStep("craft", "stone_pickaxe", 1),
    ],
    "iron_ingot": [
        PlanStep("gather", "oak_log", 4),
        PlanStep("craft", "oak_planks", 1),
        PlanStep("craft", "stick", 1),
        PlanStep("craft", "crafting_table", 1),
        PlanStep("craft", "wooden_pickaxe", 1),
        PlanStep("gather", "cobblestone", 3),
        PlanStep("craft", "stone_pickaxe", 1),
        PlanStep("gather", "iron_ore", 1),
        PlanStep("gather", "coal", 1),
        PlanStep("craft", "furnace", 1),
        PlanStep("smelt", "iron_ingot", 1),
    ],
    "shears": [
        PlanStep("gather", "oak_log", 4),
        PlanStep("craft", "oak_planks", 1),
        PlanStep("craft", "stick", 1),
        PlanStep("craft", "crafting_table", 1),
        PlanStep("craft", "wooden_pickaxe", 1),
        PlanStep("gather", "cobblestone", 3),
        PlanStep("craft", "stone_pickaxe", 1),
        PlanStep("gather", "iron_ore", 2),
        PlanStep("gather", "coal", 1),
        PlanStep("craft", "furnace", 1),
        PlanStep("smelt", "iron_ingot", 2),
        PlanStep("craft", "shears", 1),
    ],
}


def _inventory_has(inventory: dict[str, int], item: str, count: int) -> bool:
    """Check if inventory has at least *count* of *item*."""
    return inventory.get(item, 0) >= count


def make_plan(
    target: str, count: int = 1, current_inventory: dict[str, int] | None = None
) -> list[PlanStep] | None:
    """Create an execution plan for the given target.

    Returns None if target is not in KNOWN_RECIPES (caller should fall back).
    Returns an empty list if inventory already satisfies the target.
    Skips steps where inventory already has enough of the required item.
    """
    if target not in KNOWN_RECIPES:
        return None

    inv = dict(current_inventory) if current_inventory else {}
    base_steps = KNOWN_RECIPES[target]
    plan: list[PlanStep] = []

    for step in base_steps:
        needed = step.count
        have = inv.get(step.target, 0)

        if have >= needed:
            # Already satisfied — skip this step
            continue

        shortfall = needed - have
        plan.append(PlanStep(
            task_type=step.task_type,
            target=step.target,
            count=shortfall,
            max_turns=step.max_turns,
        ))

        # Optimistically mark as acquired for subsequent steps
        inv[step.target] = needed

    return plan
