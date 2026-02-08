"""Tests for the tool builder."""

import asyncio

import pytest

from mindcraft_brain.tools.commands import ALL_COMMANDS, CommandDef, ParamDef
from mindcraft_brain.tools.tool_builder import (
    build_json_schema,
    build_tools,
    filter_commands,
)


# --- build_json_schema ---


def test_schema_empty_params():
    cmd = CommandDef("stop", "Stop everything.", True)
    schema = build_json_schema(cmd)
    assert schema["type"] == "object"
    assert schema["properties"] == {}
    assert "required" not in schema or schema.get("required") == []


def test_schema_string_param():
    cmd = CommandDef("test", "Test", True, {"name": ParamDef("str", "A name")})
    schema = build_json_schema(cmd)
    assert schema["properties"]["name"]["type"] == "string"
    assert "name" in schema["required"]


def test_schema_int_param():
    cmd = CommandDef("test", "Test", True, {"count": ParamDef("int", "A count")})
    schema = build_json_schema(cmd)
    assert schema["properties"]["count"]["type"] == "integer"


def test_schema_float_param():
    cmd = CommandDef("test", "Test", True, {"dist": ParamDef("float", "A distance")})
    schema = build_json_schema(cmd)
    assert schema["properties"]["dist"]["type"] == "number"


def test_schema_bool_param():
    cmd = CommandDef("test", "Test", True, {"flag": ParamDef("bool", "A flag")})
    schema = build_json_schema(cmd)
    assert schema["properties"]["flag"]["type"] == "boolean"


def test_schema_optional_param():
    cmd = CommandDef(
        "test", "Test", False,
        {
            "required_p": ParamDef("str", "Required"),
            "optional_p": ParamDef("int", "Optional", optional=True),
        },
    )
    schema = build_json_schema(cmd)
    assert "required_p" in schema["required"]
    assert "optional_p" not in schema["required"]


def test_schema_additional_properties_false():
    cmd = CommandDef("test", "Test", True, {"x": ParamDef("int", "X")})
    schema = build_json_schema(cmd)
    assert schema["additionalProperties"] is False


# --- filter_commands ---


def test_filter_none():
    result = filter_commands(ALL_COMMANDS, None)
    assert len(result) == len(ALL_COMMANDS)


def test_filter_empty():
    result = filter_commands(ALL_COMMANDS, [])
    assert len(result) == len(ALL_COMMANDS)


def test_filter_blocks_specific():
    result = filter_commands(ALL_COMMANDS, ["newAction", "stop"])
    names = {cmd.name for cmd in result}
    assert "newAction" not in names
    assert "stop" not in names
    assert len(result) == len(ALL_COMMANDS) - 2


def test_filter_nonexistent():
    result = filter_commands(ALL_COMMANDS, ["nonexistent_command"])
    assert len(result) == len(ALL_COMMANDS)


# --- build_tools ---


@pytest.mark.asyncio
async def test_build_tools_creates_correct_count():
    async def mock_execute(name: str, args: dict) -> str | None:
        return f"executed {name}"

    tools = build_tools(ALL_COMMANDS, mock_execute)
    assert len(tools) == len(ALL_COMMANDS)


@pytest.mark.asyncio
async def test_build_tools_names():
    async def mock_execute(name: str, args: dict) -> str | None:
        return None

    tools = build_tools(ALL_COMMANDS, mock_execute)
    tool_names = {t.name for t in tools}
    cmd_names = {c.name for c in ALL_COMMANDS}
    assert tool_names == cmd_names


@pytest.mark.asyncio
async def test_tool_calls_execute():
    """Verify that calling a tool invokes the execute callback with structured args."""
    called_with: list[tuple[str, dict]] = []

    async def mock_execute(name: str, args: dict) -> str | None:
        called_with.append((name, args))
        return "done"

    cmds = [CommandDef("testCmd", "A test", True, {"arg": ParamDef("str", "An arg")})]
    tools = build_tools(cmds, mock_execute)
    assert len(tools) == 1

    # Call the underlying function directly
    result = await tools[0].function(arg="hello")
    assert result == "done"
    assert len(called_with) == 1
    assert called_with[0] == ("testCmd", {"arg": "hello"})


@pytest.mark.asyncio
async def test_tool_returns_default_on_none():
    async def mock_execute(name: str, args: dict) -> str | None:
        return None

    cmds = [CommandDef("testCmd", "A test", True)]
    tools = build_tools(cmds, mock_execute)
    result = await tools[0].function()
    assert result == "Command executed."


@pytest.mark.asyncio
async def test_tool_fills_defaults_for_optional_params():
    """Verify that optional params with defaults are filled in when LLM omits them."""
    called_with: list[tuple[str, dict]] = []

    async def mock_execute(name: str, args: dict) -> str | None:
        called_with.append((name, args))
        return "done"

    cmds = [CommandDef(
        "getCraftingPlan", "Get a crafting plan", False,
        {
            "targetItem": ParamDef("str", "Target item"),
            "quantity": ParamDef("int", "Quantity", optional=True, default=1),
        },
    )]
    tools = build_tools(cmds, mock_execute)
    result = await tools[0].function(targetItem="iron_sword")
    assert result == "done"
    assert called_with[0] == ("getCraftingPlan", {"targetItem": "iron_sword", "quantity": 1})
