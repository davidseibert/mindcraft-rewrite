"""Eval harness mapping Mindcraft task JSON files to pydantic_evals.

Loads task definitions (goal, inventory, blocked_actions, timeout, target)
and converts them into pydantic_evals Dataset/Case objects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import logfire

from pydantic import BaseModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

log = logfire.with_tags("evals")

DEFAULT_AGENT_NAMES = [
    "andy", "jill", "bob", "sally", "mike",
    "laura", "john", "emma", "tom", "kate",
]


class AgentTaskData(BaseModel):
    """Per-agent fields for a multi-agent task."""
    name: str
    goal: str
    count_id: int = 0
    initial_inventory: dict[str, Any] = {}
    blocked_actions: list[str] = []
    setup_commands: list[str] = []


class TaskInputs(BaseModel):
    """Inputs for a single eval task."""
    goal: str
    initial_inventory: dict[str, Any] = {}
    blocked_actions: list[str] = []
    timeout: float = 300
    request_limit: int = 20
    task_type: str = "techtree"
    agent_count: int = 1
    agents: list[AgentTaskData] = []
    conversation: str | None = None
    task_id: str | None = None
    blueprint: dict[str, Any] | None = None
    human_count: int = 0
    usernames: list[str] = []
    restrict_to_inventory: bool = False


class TaskExpected(BaseModel):
    """Expected outputs for a task."""
    target: str | dict[str, int] | list[str] | None = None
    number_of_target: int = 1


class TaskOutput(BaseModel):
    """Output from running a task."""
    success: bool = False
    inventory: dict[str, int] = {}
    used_command: bool = False
    error: str | None = None
    per_agent_inventory: dict[str, dict[str, int]] = {}
    construction_score: float = 0.0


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

            if isinstance(target, list):
                # Hells kitchen mode: each agent must have their specific target
                per_inv = ctx.output.per_agent_inventory
                if not per_inv:
                    return 0.0
                agent_names = sorted(per_inv.keys())
                for i, item in enumerate(target):
                    if i >= len(agent_names):
                        return 0.0
                    agent_inv = per_inv[agent_names[i]]
                    if agent_inv.get(item, 0) < needed:
                        return 0.0
                return 1.0
            elif isinstance(target, str):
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


def _explain_blueprint(blueprint: dict[str, Any]) -> str:
    """Generate a text explanation of a construction blueprint (mirrors JS Blueprint.explain)."""
    parts: list[str] = []
    for level in blueprint.get("levels", []):
        coords = level["coordinates"]
        parts.append(
            f"Level {level['level']}: Start at coordinates "
            f"X: {coords[0]}, Y: {coords[1]}, Z: {coords[2]}"
        )
    return "".join(parts)


def build_agent_goal(
    task_def: dict[str, Any],
    agent_name: str,
    count_id: int,
    base_goal: str,
    all_agent_names: list[str],
) -> str:
    """Build enriched goal text for an agent, porting JS Task.getAgentGoal().

    Appends task-type-specific instructions (cooking coordination, techtree
    sharing, construction blueprint explanation, multi-agent collaboration).
    """
    if not base_goal:
        return base_goal

    task_type = task_def.get("type", "techtree")
    agent_count = task_def.get("agent_count", 1)
    human_count = task_def.get("human_count", 0)
    task_id = task_def.get("task_id") or ""
    blueprint = task_def.get("blueprint")

    goal = base_goal
    add_string = ""

    # Construction blueprint explanation
    if task_type == "construction" and blueprint:
        explanation = _explain_blueprint(blueprint)
        goal = (
            goal + " \n" + explanation + " \n"
            "make sure to place the lower levels of the blueprint first"
        )

    # Cooking-specific instructions
    if task_type == "cooking":
        if agent_count > 2:
            if agent_name.lower().startswith("andy"):
                add_string = (
                    "\nIn the end, all the food items should be given to you by "
                    "other bots. Make sure to talk to all the agents using "
                    "startConversation command to coordinate the task instead of "
                    "talking to just one agent. You can even end current "
                    "conversation with any agent using endConversation command "
                    "and then talk to a new agent using startConversation command."
                )
            else:
                add_string = (
                    "\nIn the end, all the food items should be given to one "
                    "single bot whose name starts with andy or Andy. Make sure "
                    "to talk to all the agents using startConversation command "
                    "to coordinate the task instead of talking to just one "
                    "agent. You can even end current conversation with any "
                    "agent using endConversation command and then talk to a new "
                    "agent using startConversation command."
                )
        else:
            if task_id.endswith("hells_kitchen"):
                add_string = ""
            else:
                add_string = (
                    "\nIn the end, all the food items should be given to one single bot."
                )

    # Techtree-specific instructions
    if task_type == "techtree" and agent_count > 2:
        add_string = (
            "\nMake sure to share resources among all agents and to talk to "
            "all the agents using startConversation command to coordinate the "
            "task instead of talking to just one agent. You can even end "
            "current conversation with any agent using endConversation command "
            "and then talk to a new agent using startConversation command."
        )

    goal += add_string

    # Multi-agent collaboration notice
    if agent_count + human_count > 1:
        others = [n for n in all_agent_names if n != agent_name]
        if others:
            goal += (
                "You have to collaborate with other agents/bots, namely "
                + ", ".join(others)
                + " to complete the task as soon as possible by dividing "
                "the work among yourselves."
            )

    return goal


def _extract_agent_data(
    task_def: dict[str, Any], agent_count: int
) -> list[AgentTaskData]:
    """Extract per-agent data from a task definition."""
    goal_raw = task_def.get("goal", "")
    blocked_raw = task_def.get("blocked_actions", {})
    inventory_raw = task_def.get("initial_inventory", {})
    setup_commands: list[str] = task_def.get("setup_commands", [])

    # Pre-compute all agent names for multi-agent collaboration text
    all_agent_names = [
        DEFAULT_AGENT_NAMES[i] if i < len(DEFAULT_AGENT_NAMES) else f"agent_{i}"
        for i in range(agent_count)
    ]

    agents: list[AgentTaskData] = []
    for i in range(agent_count):
        idx = str(i)
        name = all_agent_names[i]

        # Goal: string (shared) or dict keyed by index
        if isinstance(goal_raw, dict):
            base_goal = goal_raw.get(idx, str(goal_raw))
        else:
            base_goal = goal_raw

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

        enriched_goal = build_agent_goal(
            task_def, name, i, base_goal, all_agent_names,
        )

        agents.append(AgentTaskData(
            name=name,
            goal=enriched_goal,
            count_id=i,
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
            log.debug("Skipping debug task: {task_id}", task_id=task_id)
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
            request_limit=task_def.get("request_limit", 20),
            task_type=task_type,
            agent_count=agent_count,
            agents=agents,
            conversation=conversation,
            task_id=task_id,
            blueprint=task_def.get("blueprint"),
            human_count=task_def.get("human_count", 0),
            usernames=task_def.get("usernames", []),
            restrict_to_inventory=bool(task_def.get("restrict_to_inventory")),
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
