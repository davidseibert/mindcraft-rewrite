"""Convert CommandDef → PydanticAI Tool.

Each command becomes a native PydanticAI tool that, when called by the LLM,
sends structured args to JS for execution via a provided callback.
"""

from __future__ import annotations

import logfire
from typing import Any, Callable, Coroutine

from pydantic_ai import Tool

from brain.tools.commands import CommandDef, ParamDef

log = logfire.with_tags("tools")

ExecuteFn = Callable[[str, dict[str, Any]], Coroutine[Any, Any, str | None]]

MAX_SAME_TOOL_CALLS = 3


class ToolLoopError(Exception):
    """Raised when the model is stuck calling the same tool repeatedly."""
    pass

# Mapping from our type strings to JSON Schema types
_TYPE_MAP: dict[str, str] = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
}


def build_json_schema(cmd: CommandDef) -> dict[str, Any]:
    """Build a JSON Schema ``parameters`` object for a CommandDef."""
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param_def in cmd.params.items():
        json_type = _TYPE_MAP.get(param_def.type, "string")
        properties[param_name] = {
            "type": json_type,
            "description": param_def.description,
        }
        if not param_def.optional:
            required.append(param_name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    # additionalProperties false to prevent hallucinated params
    schema["additionalProperties"] = False
    return schema


def filter_commands(
    commands: list[CommandDef], blocked: list[str] | None = None
) -> list[CommandDef]:
    """Return commands excluding any whose name is in *blocked*."""
    if not blocked:
        return list(commands)
    blocked_set = set(blocked)
    return [cmd for cmd in commands if cmd.name not in blocked_set]


class ToolCallTracker:
    """Tracks consecutive same-tool calls within a single agent.run()."""

    def __init__(self) -> None:
        self.last_tool: str | None = None
        self.consecutive_count: int = 0

    def record(self, tool_name: str) -> None:
        if tool_name == self.last_tool:
            self.consecutive_count += 1
        else:
            self.last_tool = tool_name
            self.consecutive_count = 1

    def reset(self) -> None:
        self.last_tool = None
        self.consecutive_count = 0


def _make_tool_fn(
    cmd: CommandDef, execute_fn: ExecuteFn, tracker: ToolCallTracker | None = None,
) -> Callable[..., Coroutine[Any, Any, str]]:
    """Create the async function that PydanticAI will call for this tool."""
    cmd_name = cmd.name
    cmd_params = cmd.params

    async def tool_fn(**kwargs: Any) -> str:
        if tracker:
            tracker.record(cmd_name)
            if tracker.consecutive_count > MAX_SAME_TOOL_CALLS:
                log.warn(
                    "Tool {tool} called {n} times in a row, ending step",
                    tool=cmd_name, n=tracker.consecutive_count,
                )
                raise ToolLoopError(
                    f"{cmd_name} called {tracker.consecutive_count} times in a row"
                )
        # Fill in defaults for optional params the LLM omitted
        for param_name, param_def in cmd_params.items():
            if param_name not in kwargs and param_def.default is not None:
                kwargs[param_name] = param_def.default
        log.info("Executing tool {cmd_name}({kwargs})", cmd_name=cmd_name, kwargs=kwargs)
        result = await execute_fn(cmd_name, kwargs)
        return result or "Command executed."

    tool_fn.__name__ = cmd_name
    tool_fn.__doc__ = cmd.description
    return tool_fn


def build_tools(
    commands: list[CommandDef], execute_fn: ExecuteFn,
    tracker: ToolCallTracker | None = None,
) -> list[Tool]:
    """Convert a list of CommandDefs into PydanticAI Tools.

    Each tool uses ``Tool.from_schema()`` so we have full control over
    the JSON schema (matching the JS parameter definitions exactly).
    """
    tools: list[Tool] = []
    for cmd in commands:
        fn = _make_tool_fn(cmd, execute_fn, tracker=tracker)
        schema = build_json_schema(cmd)

        tool = Tool.from_schema(
            function=fn,
            name=cmd.name,
            description=cmd.description,
            json_schema=schema,
        )
        tools.append(tool)

    return tools
