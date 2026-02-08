"""Command detection and validation utilities.

Ported from src/agent/commands/index.js — regex-based command parsing.
"""

from __future__ import annotations

import re

from mindcraft_brain.models.protocol import CommandInfo

COMMAND_REGEX = re.compile(
    r'!(\w+)(?:\(((?:-?\d+(?:\.\d+)?|true|false|"[^"]*")'
    r'(?:\s*,\s*(?:-?\d+(?:\.\d+)?|true|false|"[^"]*"))*)\))?'
)


def contains_command(message: str) -> str | None:
    """Return the command name (e.g. '!commandName') if found, else None."""
    match = COMMAND_REGEX.search(message)
    if match:
        return "!" + match.group(1)
    return None


def trunc_command_message(message: str) -> str:
    """Truncate message after the command (trailing text is ignored)."""
    match = COMMAND_REGEX.search(message)
    if match:
        return message[: match.end()]
    return message


def command_exists(name: str, command_list: list[CommandInfo]) -> bool:
    """Check if the command name exists in the command list."""
    if not name.startswith("!"):
        name = "!" + name
    return any(cmd.name == name for cmd in command_list)


def is_action(name: str, command_list: list[CommandInfo]) -> bool:
    """Check if the command is an action (vs a query)."""
    if not name.startswith("!"):
        name = "!" + name
    return any(cmd.name == name and cmd.is_action for cmd in command_list)
