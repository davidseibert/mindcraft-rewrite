"""Tests for the static command registry."""

from mindcraft_brain.tools.commands import (
    ACTIONS,
    ALL_COMMANDS,
    QUERIES,
    CommandDef,
    ParamDef,
)


def test_action_count():
    assert len(ACTIONS) == 41


def test_query_count():
    assert len(QUERIES) == 14


def test_all_commands_is_union():
    assert len(ALL_COMMANDS) == len(ACTIONS) + len(QUERIES)
    assert ALL_COMMANDS == ACTIONS + QUERIES


def test_no_duplicate_names():
    names = [cmd.name for cmd in ALL_COMMANDS]
    assert len(names) == len(set(names)), f"Duplicate names: {[n for n in names if names.count(n) > 1]}"


def test_names_are_valid_identifiers():
    for cmd in ALL_COMMANDS:
        assert cmd.name.isidentifier(), f"Invalid command name: {cmd.name}"
        assert not cmd.name.startswith("!"), f"Name should not have ! prefix: {cmd.name}"


def test_actions_are_actions():
    for cmd in ACTIONS:
        assert cmd.is_action is True, f"{cmd.name} should be an action"


def test_queries_are_not_actions():
    for cmd in QUERIES:
        assert cmd.is_action is False, f"{cmd.name} should not be an action"


def test_all_have_descriptions():
    for cmd in ALL_COMMANDS:
        assert cmd.description, f"{cmd.name} has empty description"


def test_param_types_are_valid():
    valid_types = {"str", "int", "float", "bool"}
    for cmd in ALL_COMMANDS:
        for param_name, param_def in cmd.params.items():
            assert param_def.type in valid_types, (
                f"{cmd.name}.{param_name} has invalid type: {param_def.type}"
            )


def test_known_actions_present():
    names = {cmd.name for cmd in ACTIONS}
    expected = {
        "newAction", "stop", "stfu", "restart", "clearChat",
        "goToPlayer", "followPlayer", "goToCoordinates",
        "searchForBlock", "searchForEntity", "moveAway",
        "rememberHere", "goToRememberedPlace", "givePlayer",
        "consume", "equip", "putInChest", "takeFromChest",
        "viewChest", "discard", "collectBlocks", "craftRecipe",
        "smeltItem", "clearFurnace", "placeHere", "attack",
        "attackPlayer", "goToBed", "stay", "setMode", "goal",
        "endGoal", "showVillagerTrades", "tradeWithVillager",
        "startConversation", "endConversation", "lookAtPlayer",
        "lookAtPosition", "digDown", "goToSurface", "useOn",
    }
    assert names == expected, f"Missing: {expected - names}, Extra: {names - expected}"


def test_known_queries_present():
    names = {cmd.name for cmd in QUERIES}
    expected = {
        "stats", "inventory", "nearbyBlocks", "craftable",
        "entities", "modes", "savedPlaces", "checkBlueprintLevel",
        "checkBlueprint", "getBlueprint", "getBlueprintLevel",
        "getCraftingPlan", "searchWiki", "help",
    }
    assert names == expected, f"Missing: {expected - names}, Extra: {names - expected}"


def test_goToPlayer_params():
    cmd = next(c for c in ACTIONS if c.name == "goToPlayer")
    assert "player_name" in cmd.params
    assert "closeness" in cmd.params
    assert cmd.params["player_name"].type == "str"
    assert cmd.params["closeness"].type == "float"


def test_getCraftingPlan_optional_param():
    cmd = next(c for c in QUERIES if c.name == "getCraftingPlan")
    assert "quantity" in cmd.params
    assert cmd.params["quantity"].optional is True
    assert cmd.params["targetItem"].optional is False
