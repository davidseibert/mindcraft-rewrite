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

DEFAULT_AGENT_NAMES = [
    "andy", "jill", "bob", "sally", "mike",
    "laura", "john", "emma", "tom", "kate",
]


class AgentTaskData(BaseModel):
    """Per-agent fields for a multi-agent task."""
    name: str
    goal: str
    initial_inventory: dict[str, Any] = {}
    blocked_actions: list[str] = []
    setup_commands: list[str] = []


class TaskInputs(BaseModel):
    """Inputs for a single eval task."""
    goal: str
    initial_inventory: dict[str, Any] = {}
    blocked_actions: list[str] = []
    timeout: float = 300
    task_type: str = "techtree"
    agent_count: int = 1
    agents: list[AgentTaskData] = []
    conversation: str | None = None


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
    per_agent_inventory: dict[str, dict[str, int]] = {}


class TaskSuccessEvaluator(Evaluator[TaskInputs, TaskOutput, TaskExpected]):
    """Check if the agent achieved the task goal based on inventory."""

    def evaluate(
        self, ctx: EvaluatorContext[TaskInputs, TaskOutput, TaskExpected]
    ) -> float:
        if ctx.output.error:
            return 0.0
        if ctx.output.success:
            return 1.0

        # If we have a target, check the combined inventory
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


def _extract_agent_data(
    task_def: dict[str, Any], agent_count: int
) -> list[AgentTaskData]:
    """Extract per-agent data from a task definition."""
    goal_raw = task_def.get("goal", "")
    blocked_raw = task_def.get("blocked_actions", {})
    inventory_raw = task_def.get("initial_inventory", {})
    setup_commands: list[str] = task_def.get("setup_commands", [])

    agents: list[AgentTaskData] = []
    for i in range(agent_count):
        idx = str(i)
        name = DEFAULT_AGENT_NAMES[i] if i < len(DEFAULT_AGENT_NAMES) else f"agent_{i}"

        # Goal: string (shared) or dict keyed by index
        if isinstance(goal_raw, dict):
            agent_goal = goal_raw.get(idx, str(goal_raw))
        else:
            agent_goal = goal_raw

        # Blocked actions: list (shared) or dict keyed by index
        if isinstance(blocked_raw, dict):
            agent_blocked = blocked_raw.get(idx, [])
        elif isinstance(blocked_raw, list):
            agent_blocked = blocked_raw
        else:
            agent_blocked = []

        # Inventory: flat dict (shared, only for agent 0) or dict-of-dicts keyed by index
        if inventory_raw and isinstance(next(iter(inventory_raw.values()), None), dict):
            agent_inventory = inventory_raw.get(idx, {})
        elif i == 0:
            agent_inventory = inventory_raw
        else:
            agent_inventory = {}

        agents.append(AgentTaskData(
            name=name,
            goal=agent_goal,
            initial_inventory=agent_inventory,
            blocked_actions=agent_blocked,
            setup_commands=setup_commands,
        ))

    return agents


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

        agent_count = task_def.get("agent_count", 1)
        agents = _extract_agent_data(task_def, agent_count)

        # Top-level fields reflect agent 0 for backward compat
        agent0 = agents[0] if agents else None
        goal = agent0.goal if agent0 else ""
        inventory = agent0.initial_inventory if agent0 else {}
        blocked = agent0.blocked_actions if agent0 else []

        timeout = task_def.get("timeout", 300)
        task_type = task_def.get("type", "techtree")
        conversation = task_def.get("conversation")

        inputs = TaskInputs(
            goal=goal,
            initial_inventory=inventory,
            blocked_actions=blocked,
            timeout=timeout,
            task_type=task_type,
            agent_count=agent_count,
            agents=agents,
            conversation=conversation,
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
                metadata={"type": task_type, "agent_count": agent_count},
            )
        )

    return Dataset(
        cases=cases,
        evaluators=[TaskSuccessEvaluator()],
    )
