"""Convert CommandDef → PydanticAI Tool.

Each command becomes a native PydanticAI tool that, when called by the LLM,
formats the command text (e.g. ``!goToPlayer("steve", 3.0)``) and sends it
to JS for execution via a provided callback.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Coroutine

from pydantic_ai import Tool

from mindcraft_brain.tools.commands import CommandDef, ParamDef

logger = logging.getLogger(__name__)

ExecuteFn = Callable[[str, str], Coroutine[Any, Any, str | None]]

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


def format_command_text(
    name: str,
    kwargs: dict[str, Any],
    param_order: list[str],
    param_defs: dict[str, ParamDef] | None = None,
) -> str:
    """Reconstruct ``!goToPlayer("steve", 3.0)`` from name + kwargs.

    Args:
        name: Command name without ``!`` prefix (e.g. ``"goToPlayer"``).
        kwargs: Parameter values keyed by name.
        param_order: Ordered list of parameter names matching the JS definition.
        param_defs: Optional param definitions, used to fill defaults for
            optional params the LLM omitted.

    Returns:
        Formatted command string like ``!goToPlayer("steve", 3.0)``.
    """
    args: list[str] = []
    for param_name in param_order:
        if param_name in kwargs:
            value = kwargs[param_name]
        elif param_defs and param_name in param_defs and param_defs[param_name].default is not None:
            value = param_defs[param_name].default
        else:
            continue
        if isinstance(value, str):
            args.append(json.dumps(value))  # adds quotes + escaping
        elif isinstance(value, bool):
            args.append("true" if value else "false")
        else:
            args.append(str(value))

    if args:
        return f"!{name}({', '.join(args)})"
    return f"!{name}"


def filter_commands(
    commands: list[CommandDef], blocked: list[str] | None = None
) -> list[CommandDef]:
    """Return commands excluding any whose name is in *blocked*."""
    if not blocked:
        return list(commands)
    blocked_set = set(blocked)
    return [cmd for cmd in commands if cmd.name not in blocked_set]


def _make_tool_fn(
    cmd: CommandDef, execute_fn: ExecuteFn
) -> Callable[..., Coroutine[Any, Any, str]]:
    """Create the async function that PydanticAI will call for this tool."""
    param_order = list(cmd.params.keys())
    cmd_name = cmd.name
    cmd_params = cmd.params

    async def tool_fn(**kwargs: Any) -> str:
        formatted = format_command_text(cmd_name, kwargs, param_order, cmd_params)
        logger.info("Executing tool %s → %s", cmd_name, formatted)
        result = await execute_fn(cmd_name, formatted)
        return result or "Command executed."

    tool_fn.__name__ = cmd_name
    tool_fn.__doc__ = cmd.description
    return tool_fn


def build_tools(
    commands: list[CommandDef], execute_fn: ExecuteFn
) -> list[Tool]:
    """Convert a list of CommandDefs into PydanticAI Tools.

    Each tool uses ``Tool.from_schema()`` so we have full control over
    the JSON schema (matching the JS parameter definitions exactly).
    """
    tools: list[Tool] = []
    for cmd in commands:
        fn = _make_tool_fn(cmd, execute_fn)
        schema = build_json_schema(cmd)

        tool = Tool.from_schema(
            function=fn,
            name=cmd.name,
            description=cmd.description,
            json_schema=schema,
        )
        tools.append(tool)

    return tools
