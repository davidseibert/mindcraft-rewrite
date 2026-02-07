"""Eval harness mapping Mindcraft task JSON files to pydantic_evals.

Loads task definitions (goal, inventory, blocked_actions, timeout, target)
and converts them into pydantic_evals Dataset/Case objects.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

logger = logging.getLogger(__name__)


class TaskInputs(BaseModel):
    """Inputs for a single eval task."""
    goal: str
    initial_inventory: dict[str, Any] = {}
    blocked_actions: list[str] = []
    timeout: float = 300
    task_type: str = "techtree"


class TaskExpected(BaseModel):
    """Expected outputs for a task."""
    target: str | dict[str, int] | None = None
    number_of_target: int = 1


class TaskOutput(BaseModel):
    """Output from running a task."""
    success: bool = False
    inventory: dict[str, int] = {}
    used_command: bool = False
    error: str | None = None


class TaskSuccessEvaluator(Evaluator[TaskInputs, TaskOutput, TaskExpected]):
    """Check if the agent achieved the task goal based on inventory."""

    def evaluate(
        self, ctx: EvaluatorContext[TaskInputs, TaskOutput, TaskExpected]
    ) -> float:
        if ctx.output.error:
            return 0.0
        if ctx.output.success:
            return 1.0

        # If we have a target, check the inventory
        if ctx.expected_output and ctx.expected_output.target:
            target = ctx.expected_output.target
            needed = ctx.expected_output.number_of_target

            if isinstance(target, str):
                # Single item target
                count = ctx.output.inventory.get(target, 0)
                return 1.0 if count >= needed else 0.0
            elif isinstance(target, dict):
                # Multiple item targets
                all_met = all(
                    ctx.output.inventory.get(item, 0) >= qty
                    for item, qty in target.items()
                )
                return 1.0 if all_met else 0.0

        # No target specified — success if any command was used
        return 1.0 if ctx.output.used_command else 0.0


def load_task_dataset(task_json_path: str | Path) -> Dataset[TaskInputs, TaskOutput, TaskExpected]:
    """Load a Mindcraft task JSON file as a pydantic_evals Dataset.

    Args:
        task_json_path: Path to a task JSON file (e.g. ``tasks/example_tasks.json``).

    Returns:
        A pydantic_evals Dataset ready for evaluation.
    """
    path = Path(task_json_path)
    with open(path) as f:
        tasks: dict[str, Any] = json.load(f)

    cases: list[Case[TaskInputs, TaskOutput, TaskExpected]] = []

    for task_id, task_def in tasks.items():
        # Skip debug tasks (just stand around, no useful eval signal)
        if task_def.get("type") == "debug":
            logger.debug("Skipping debug task: %s", task_id)
            continue

        # Skip multi-agent tasks (eval runs a single agent)
        if task_def.get("agent_count", 1) > 1:
            logger.debug("Skipping multi-agent task: %s", task_id)
            continue

        # Extract goal (may be string or dict for multi-agent)
        goal = task_def.get("goal", "")
        if isinstance(goal, dict):
            goal = goal.get("0", str(goal))

        # Extract blocked actions for agent 0
        blocked = task_def.get("blocked_actions", {})
        if isinstance(blocked, dict):
            blocked = blocked.get("0", [])
        elif not isinstance(blocked, list):
            blocked = []

        # Extract initial inventory for agent 0
        inventory = task_def.get("initial_inventory", {})
        if inventory and isinstance(next(iter(inventory.values()), None), dict):
            # Multi-agent format: {"0": {...}, "1": {...}}
            inventory = inventory.get("0", {})

        timeout = task_def.get("timeout", 300)
        task_type = task_def.get("type", "techtree")

        inputs = TaskInputs(
            goal=goal,
            initial_inventory=inventory,
            blocked_actions=blocked,
            timeout=timeout,
            task_type=task_type,
        )

        # Expected output
        target = task_def.get("target")
        number_of_target = task_def.get("number_of_target", 1)
        expected = TaskExpected(target=target, number_of_target=number_of_target)

        cases.append(
            Case(
                name=task_id,
                inputs=inputs,
                expected_output=expected,
                metadata={"type": task_type},
            )
        )

    return Dataset(
        cases=cases,
        evaluators=[TaskSuccessEvaluator()],
    )
