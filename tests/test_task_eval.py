"""Tests for task_eval multi-agent support."""

import json
import tempfile
from pathlib import Path

import pytest

from brain.evals.task_eval import (
    DEFAULT_AGENT_NAMES,
    AgentTaskData,
    TaskInputs,
    TaskOutput,
    TaskExpected,
    TaskSuccessEvaluator,
    _explain_blueprint,
    _extract_agent_data,
    build_agent_goal,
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
        # Top-level goal = agent 0's enriched goal (includes collaboration text)
        assert case.inputs.goal.startswith("Goal A")
        assert case.inputs.agents[0].goal.startswith("Goal A")
        assert case.inputs.agents[1].goal.startswith("Goal B")
        # Multi-agent collaboration text should be appended
        assert "collaborate" in case.inputs.agents[0].goal
        assert "collaborate" in case.inputs.agents[1].goal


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


class TestAgentTaskDataCountId:
    def test_count_id_default(self):
        agent = AgentTaskData(name="andy", goal="test")
        assert agent.count_id == 0

    def test_count_id_assigned(self):
        agents = _extract_agent_data({"goal": "test"}, 3)
        assert agents[0].count_id == 0
        assert agents[1].count_id == 1
        assert agents[2].count_id == 2


class TestTaskInputsNewFields:
    def test_new_field_defaults(self):
        inputs = TaskInputs(goal="test")
        assert inputs.task_id is None
        assert inputs.blueprint is None
        assert inputs.human_count == 0
        assert inputs.usernames == []
        assert inputs.restrict_to_inventory is False

    def test_new_fields_populated(self):
        inputs = TaskInputs(
            goal="test",
            task_id="cooking_1",
            blueprint={"levels": []},
            human_count=1,
            usernames=["player1"],
            restrict_to_inventory=True,
        )
        assert inputs.task_id == "cooking_1"
        assert inputs.blueprint == {"levels": []}
        assert inputs.human_count == 1
        assert inputs.usernames == ["player1"]
        assert inputs.restrict_to_inventory is True


class TestLoadTaskDatasetNewFields:
    def _write_tasks(self, tasks: dict) -> str:
        import tempfile
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(tasks, f)
        f.close()
        return f.name

    def test_task_id_populated(self):
        path = self._write_tasks({
            "my_cooking_task": {"goal": "cook food", "type": "cooking", "target": "bread"},
        })
        dataset = load_task_dataset(path)
        assert dataset.cases[0].inputs.task_id == "my_cooking_task"

    def test_blueprint_populated(self):
        bp = {"levels": [{"level": 0, "coordinates": [0, 0, 0], "placement": [["stone"]]}]}
        path = self._write_tasks({
            "build_1": {"goal": "build", "type": "construction", "blueprint": bp, "target": "x"},
        })
        dataset = load_task_dataset(path)
        assert dataset.cases[0].inputs.blueprint == bp

    def test_human_count_and_usernames(self):
        path = self._write_tasks({
            "multi": {
                "goal": "test",
                "human_count": 2,
                "usernames": ["alice", "bob"],
                "target": "x",
            },
        })
        dataset = load_task_dataset(path)
        assert dataset.cases[0].inputs.human_count == 2
        assert dataset.cases[0].inputs.usernames == ["alice", "bob"]

    def test_restrict_to_inventory(self):
        path = self._write_tasks({
            "task": {"goal": "test", "restrict_to_inventory": True, "target": "x"},
        })
        dataset = load_task_dataset(path)
        assert dataset.cases[0].inputs.restrict_to_inventory is True


class TestTaskOutputConstructionScore:
    def test_default_zero(self):
        output = TaskOutput()
        assert output.construction_score == 0.0

    def test_custom_score(self):
        output = TaskOutput(construction_score=85.5)
        assert output.construction_score == 85.5


class TestTaskExpectedListTarget:
    def test_list_target(self):
        expected = TaskExpected(target=["bread", "cake"])
        assert expected.target == ["bread", "cake"]


class TestHellsKitchenEvaluator:
    def test_hells_kitchen_both_agents_have_items(self):
        from unittest.mock import MagicMock

        evaluator = TaskSuccessEvaluator()
        ctx = MagicMock()
        ctx.output = TaskOutput(
            per_agent_inventory={
                "andy": {"bread": 1},
                "jill": {"cake": 1},
            },
        )
        ctx.expected_output = TaskExpected(target=["bread", "cake"])
        assert evaluator.evaluate(ctx) == 1.0

    def test_hells_kitchen_one_agent_missing(self):
        from unittest.mock import MagicMock

        evaluator = TaskSuccessEvaluator()
        ctx = MagicMock()
        ctx.output = TaskOutput(
            per_agent_inventory={
                "andy": {"bread": 1},
                "jill": {},
            },
        )
        ctx.expected_output = TaskExpected(target=["bread", "cake"])
        assert evaluator.evaluate(ctx) == 0.0

    def test_hells_kitchen_no_per_agent_inventory(self):
        from unittest.mock import MagicMock

        evaluator = TaskSuccessEvaluator()
        ctx = MagicMock()
        ctx.output = TaskOutput()
        ctx.expected_output = TaskExpected(target=["bread", "cake"])
        assert evaluator.evaluate(ctx) == 0.0


class TestExplainBlueprint:
    def test_single_level(self):
        bp = {"levels": [{"level": 0, "coordinates": [10, -60, 20], "placement": [["stone"]]}]}
        result = _explain_blueprint(bp)
        assert "Level 0" in result
        assert "X: 10" in result
        assert "Y: -60" in result
        assert "Z: 20" in result

    def test_multi_level(self):
        bp = {"levels": [
            {"level": 0, "coordinates": [0, 0, 0], "placement": [["stone"]]},
            {"level": 1, "coordinates": [0, 1, 0], "placement": [["stone"]]},
        ]}
        result = _explain_blueprint(bp)
        assert "Level 0" in result
        assert "Level 1" in result


class TestBuildAgentGoal:
    def test_simple_goal_no_enrichment(self):
        """Single agent techtree task gets no additions."""
        result = build_agent_goal(
            {"type": "techtree", "agent_count": 1},
            "andy", 0, "Build shears", ["andy"],
        )
        assert result == "Build shears"

    def test_cooking_two_agents_not_hells_kitchen(self):
        result = build_agent_goal(
            {"type": "cooking", "agent_count": 2},
            "andy", 0, "Cook food", ["andy", "jill"],
        )
        assert "all the food items should be given to one single bot" in result

    def test_cooking_hells_kitchen_no_append(self):
        result = build_agent_goal(
            {"type": "cooking", "agent_count": 2, "task_id": "test_hells_kitchen"},
            "andy", 0, "Cook food", ["andy", "jill"],
        )
        assert "all the food items should be given to one single bot" not in result

    def test_cooking_three_agents_andy(self):
        result = build_agent_goal(
            {"type": "cooking", "agent_count": 3},
            "andy", 0, "Cook food", ["andy", "jill", "bob"],
        )
        assert "all the food items should be given to you" in result

    def test_cooking_three_agents_non_andy(self):
        result = build_agent_goal(
            {"type": "cooking", "agent_count": 3},
            "jill", 1, "Cook food", ["andy", "jill", "bob"],
        )
        assert "given to one single bot whose name starts with andy" in result

    def test_techtree_three_agents(self):
        result = build_agent_goal(
            {"type": "techtree", "agent_count": 3},
            "andy", 0, "Build", ["andy", "jill", "bob"],
        )
        assert "share resources among all agents" in result

    def test_techtree_two_agents_no_share_text(self):
        result = build_agent_goal(
            {"type": "techtree", "agent_count": 2},
            "andy", 0, "Build", ["andy", "jill"],
        )
        assert "share resources" not in result

    def test_construction_blueprint_explanation(self):
        bp = {"levels": [{"level": 0, "coordinates": [5, -60, 10], "placement": [["stone"]]}]}
        result = build_agent_goal(
            {"type": "construction", "agent_count": 1, "blueprint": bp},
            "andy", 0, "Build it", ["andy"],
        )
        assert "Level 0" in result
        assert "X: 5" in result
        assert "lower levels" in result

    def test_multi_agent_collaboration_notice(self):
        result = build_agent_goal(
            {"type": "techtree", "agent_count": 2},
            "andy", 0, "Build", ["andy", "jill"],
        )
        assert "collaborate with other agents/bots" in result
        assert "jill" in result

    def test_multi_agent_collaboration_excludes_self(self):
        result = build_agent_goal(
            {"type": "techtree", "agent_count": 3},
            "jill", 1, "Build", ["andy", "jill", "bob"],
        )
        assert "andy" in result
        assert "bob" in result
        # Should not list jill as someone to collaborate with
        assert "namely jill" not in result

    def test_human_count_triggers_collaboration(self):
        result = build_agent_goal(
            {"type": "techtree", "agent_count": 1, "human_count": 1},
            "andy", 0, "Build", ["andy"],
        )
        # human_count + agent_count > 1 but no other agent names, so no text
        assert "collaborate" not in result

    def test_enriched_goals_in_extract(self):
        """Verify _extract_agent_data passes through build_agent_goal."""
        task_def = {
            "goal": "Cook food",
            "type": "cooking",
            "agent_count": 2,
        }
        agents = _extract_agent_data(task_def, 2)
        # Both agents should have the cooking append
        assert "all the food items should be given to one single bot" in agents[0].goal
        assert "all the food items should be given to one single bot" in agents[1].goal


class TestDefaultAgentNames:
    def test_length(self):
        assert len(DEFAULT_AGENT_NAMES) == 10

    def test_first_two(self):
        assert DEFAULT_AGENT_NAMES[0] == "andy"
        assert DEFAULT_AGENT_NAMES[1] == "jill"
