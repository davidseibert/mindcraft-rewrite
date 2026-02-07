"""Tests for task_eval multi-agent support."""

import json
import tempfile
from pathlib import Path

import pytest

from mindcraft_brain.evals.task_eval import (
    DEFAULT_AGENT_NAMES,
    AgentTaskData,
    TaskInputs,
    TaskOutput,
    TaskExpected,
    TaskSuccessEvaluator,
    _extract_agent_data,
    load_task_dataset,
)


class TestAgentTaskData:
    def test_defaults(self):
        agent = AgentTaskData(name="andy", goal="Build shears")
        assert agent.name == "andy"
        assert agent.goal == "Build shears"
        assert agent.initial_inventory == {}
        assert agent.blocked_actions == []

    def test_full_data(self):
        agent = AgentTaskData(
            name="jill",
            goal="Collect iron",
            initial_inventory={"iron_ingot": 1},
            blocked_actions=["!attack"],
        )
        assert agent.initial_inventory == {"iron_ingot": 1}
        assert agent.blocked_actions == ["!attack"]


class TestTaskInputsExtended:
    def test_new_fields_defaults(self):
        inputs = TaskInputs(goal="test")
        assert inputs.agent_count == 1
        assert inputs.agents == []
        assert inputs.conversation is None

    def test_multi_agent_fields(self):
        agents = [
            AgentTaskData(name="andy", goal="goal1"),
            AgentTaskData(name="jill", goal="goal2"),
        ]
        inputs = TaskInputs(
            goal="goal1",
            agent_count=2,
            agents=agents,
            conversation="Let's collaborate",
        )
        assert inputs.agent_count == 2
        assert len(inputs.agents) == 2
        assert inputs.conversation == "Let's collaborate"


class TestTaskOutputExtended:
    def test_per_agent_inventory_default(self):
        output = TaskOutput()
        assert output.per_agent_inventory == {}

    def test_per_agent_inventory(self):
        output = TaskOutput(
            inventory={"shears": 1},
            per_agent_inventory={
                "andy": {"iron_ingot": 0},
                "jill": {"shears": 1},
            },
        )
        assert output.per_agent_inventory["jill"]["shears"] == 1


class TestExtractAgentData:
    def test_single_agent_string_goal(self):
        task_def = {
            "goal": "Build shears",
            "initial_inventory": {"iron_ingot": 2},
            "blocked_actions": ["!attack"],
        }
        agents = _extract_agent_data(task_def, 1)
        assert len(agents) == 1
        assert agents[0].name == "andy"
        assert agents[0].goal == "Build shears"
        assert agents[0].initial_inventory == {"iron_ingot": 2}
        assert agents[0].blocked_actions == ["!attack"]

    def test_multi_agent_indexed_goal(self):
        task_def = {
            "goal": {"0": "Goal A", "1": "Goal B"},
            "initial_inventory": {
                "0": {"iron_ingot": 1},
                "1": {"iron_ingot": 1},
            },
        }
        agents = _extract_agent_data(task_def, 2)
        assert len(agents) == 2
        assert agents[0].name == "andy"
        assert agents[0].goal == "Goal A"
        assert agents[0].initial_inventory == {"iron_ingot": 1}
        assert agents[1].name == "jill"
        assert agents[1].goal == "Goal B"
        assert agents[1].initial_inventory == {"iron_ingot": 1}

    def test_shared_goal_multi_agent(self):
        task_def = {
            "goal": "Build together",
            "initial_inventory": {
                "0": {"wood": 5},
                "1": {"stone": 5},
            },
        }
        agents = _extract_agent_data(task_def, 2)
        assert agents[0].goal == "Build together"
        assert agents[1].goal == "Build together"

    def test_flat_inventory_only_agent_0(self):
        task_def = {
            "goal": "Build",
            "initial_inventory": {"iron_ingot": 2},
        }
        agents = _extract_agent_data(task_def, 2)
        assert agents[0].initial_inventory == {"iron_ingot": 2}
        assert agents[1].initial_inventory == {}

    def test_indexed_blocked_actions(self):
        task_def = {
            "goal": "Test",
            "blocked_actions": {"0": ["!attack"], "1": ["!mine"]},
        }
        agents = _extract_agent_data(task_def, 2)
        assert agents[0].blocked_actions == ["!attack"]
        assert agents[1].blocked_actions == ["!mine"]

    def test_shared_blocked_actions_list(self):
        task_def = {
            "goal": "Test",
            "blocked_actions": ["!attack"],
        }
        agents = _extract_agent_data(task_def, 2)
        assert agents[0].blocked_actions == ["!attack"]
        assert agents[1].blocked_actions == ["!attack"]

    def test_no_blocked_actions(self):
        task_def = {"goal": "Test"}
        agents = _extract_agent_data(task_def, 1)
        assert agents[0].blocked_actions == []

    def test_agent_names_follow_default_list(self):
        task_def = {"goal": "Test"}
        agents = _extract_agent_data(task_def, 5)
        names = [a.name for a in agents]
        assert names == ["andy", "jill", "bob", "sally", "mike"]

    def test_agent_names_overflow(self):
        task_def = {"goal": "Test"}
        agents = _extract_agent_data(task_def, 12)
        assert agents[10].name == "agent_10"
        assert agents[11].name == "agent_11"


class TestLoadTaskDataset:
    def _write_tasks(self, tasks: dict) -> str:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(tasks, f)
        f.close()
        return f.name

    def test_skips_debug_tasks(self):
        path = self._write_tasks({
            "debug_1": {"goal": "stand", "type": "debug"},
            "real_1": {"goal": "build", "target": "shears", "timeout": 60},
        })
        dataset = load_task_dataset(path)
        assert len(dataset.cases) == 1
        assert dataset.cases[0].name == "real_1"

    def test_multi_agent_tasks_included(self):
        """Multi-agent tasks should no longer be skipped."""
        path = self._write_tasks({
            "multi_1": {
                "goal": "Build shears",
                "agent_count": 2,
                "target": "shears",
                "initial_inventory": {
                    "0": {"iron_ingot": 1},
                    "1": {"iron_ingot": 1},
                },
            },
        })
        dataset = load_task_dataset(path)
        assert len(dataset.cases) == 1
        case = dataset.cases[0]
        assert case.inputs.agent_count == 2
        assert len(case.inputs.agents) == 2
        assert case.inputs.agents[0].name == "andy"
        assert case.inputs.agents[1].name == "jill"

    def test_single_agent_backward_compat(self):
        path = self._write_tasks({
            "task_1": {
                "goal": "Build shears",
                "initial_inventory": {"iron_ingot": 2},
                "target": "shears",
                "timeout": 60,
            },
        })
        dataset = load_task_dataset(path)
        case = dataset.cases[0]
        assert case.inputs.agent_count == 1
        assert len(case.inputs.agents) == 1
        assert case.inputs.goal == "Build shears"
        assert case.inputs.initial_inventory == {"iron_ingot": 2}

    def test_conversation_field(self):
        path = self._write_tasks({
            "multi_1": {
                "goal": "Build together",
                "conversation": "Let's collaborate",
                "agent_count": 2,
                "target": "shears",
            },
        })
        dataset = load_task_dataset(path)
        assert dataset.cases[0].inputs.conversation == "Let's collaborate"

    def test_metadata_includes_agent_count(self):
        path = self._write_tasks({
            "task_1": {"goal": "Build", "agent_count": 3, "target": "x"},
        })
        dataset = load_task_dataset(path)
        assert dataset.cases[0].metadata["agent_count"] == 3

    def test_indexed_goals(self):
        path = self._write_tasks({
            "task_1": {
                "goal": {"0": "Goal A", "1": "Goal B"},
                "agent_count": 2,
                "target": "x",
            },
        })
        dataset = load_task_dataset(path)
        case = dataset.cases[0]
        # Top-level goal = agent 0's goal
        assert case.inputs.goal == "Goal A"
        assert case.inputs.agents[0].goal == "Goal A"
        assert case.inputs.agents[1].goal == "Goal B"


class TestTaskSuccessEvaluatorMultiAgent:
    """Test that evaluator works with combined inventory from multi-agent tasks."""

    def test_combined_inventory_meets_target(self):
        """Two agents, each with 1 iron_ingot; target is shears=1 in combined."""
        from unittest.mock import MagicMock

        evaluator = TaskSuccessEvaluator()
        ctx = MagicMock()
        ctx.output = TaskOutput(
            inventory={"shears": 1},
            per_agent_inventory={"andy": {}, "jill": {"shears": 1}},
        )
        ctx.expected_output = TaskExpected(target="shears", number_of_target=1)
        assert evaluator.evaluate(ctx) == 1.0

    def test_combined_inventory_multi_target(self):
        from unittest.mock import MagicMock

        evaluator = TaskSuccessEvaluator()
        ctx = MagicMock()
        ctx.output = TaskOutput(
            inventory={"baked_potato": 1, "cooked_beef": 1},
        )
        ctx.expected_output = TaskExpected(
            target={"baked_potato": 1, "cooked_beef": 1}
        )
        assert evaluator.evaluate(ctx) == 1.0


class TestDefaultAgentNames:
    def test_length(self):
        assert len(DEFAULT_AGENT_NAMES) == 10

    def test_first_two(self):
        assert DEFAULT_AGENT_NAMES[0] == "andy"
        assert DEFAULT_AGENT_NAMES[1] == "jill"
