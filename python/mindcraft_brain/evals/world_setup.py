"""World reset and task setup routines for eval environments.

Sends Minecraft server commands via the bridge to reset world state
between evaluation tasks and set up task-specific resources.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mindcraft_brain.bridge.client import MindcraftBridge

logger = logging.getLogger(__name__)


async def _cmd(
    bridge: MindcraftBridge, agent_name: str, command: str, wait: bool,
) -> None:
    """Send a server command, optionally waiting for the result."""
    await bridge.send_server_command(agent_name, command, wait=wait)


async def reset_world(
    bridge: MindcraftBridge, agent_names: list[str], *, wait: bool = True,
) -> None:
    """Reset world state between evaluation tasks.

    Clears each agent's inventory, effects, health, hunger, and position,
    then removes non-player entities and resets the terrain near spawn
    back to a flat surface.

    Set *wait=False* when the caller is not the registered brain (e.g.
    the ``setup`` subcommand) so commands are fire-and-forget.
    """
    # Use the first agent to send shared world commands
    cmd_agent = agent_names[0]

    for name in agent_names:
        await _cmd(bridge, name, f"/clear {name}", wait)
        await _cmd(bridge, name, f"/tp {name} 0 -57 0", wait)
        await _cmd(bridge, name, f"/effect clear {name}", wait)
        await _cmd(bridge, name, f"/heal {name}", wait)
        await _cmd(bridge, name, f"/feed {name}", wait)

    # Lock time to morning, disable day/night cycle
    await _cmd(bridge, cmd_agent, "/gamerule doDaylightCycle false", wait)
    await _cmd(bridge, cmd_agent, "/time set day", wait)

    # Kill non-player entities near spawn (items, mobs, dropped blocks)
    await _cmd(bridge, cmd_agent, "/kill @e[type=!player,distance=..200]", wait)

    # Clear a 100x100 area back to flat (stone base + dirt + grass top + air above)
    await _cmd(bridge, cmd_agent, "/fill -50 -60 -50 50 -60 50 stone", wait)
    await _cmd(bridge, cmd_agent, "/fill -50 -59 -50 50 -59 50 dirt", wait)
    await _cmd(bridge, cmd_agent, "/fill -50 -58 -50 50 -58 50 grass_block", wait)
    await _cmd(bridge, cmd_agent, "/fill -50 -57 -50 50 20 50 air", wait)

    await asyncio.sleep(1)  # let server process


async def setup_task(
    bridge: MindcraftBridge,
    agent_name: str,
    task: dict[str, Any],
    *,
    wait: bool = True,
) -> None:
    """Run setup commands for a specific task.

    Gives the agent their initial inventory and executes any
    ``setup_commands`` defined in the task (placing blocks, etc.).
    """
    # Inventory
    for item, count in task.get("initial_inventory", {}).items():
        await _cmd(bridge, agent_name, f"/give {agent_name} {item} {count}", wait)
        await asyncio.sleep(0.1)

    # World setup commands (resource piles, structures, etc.)
    for cmd in task.get("setup_commands", []):
        await _cmd(bridge, agent_name, cmd, wait)
        await asyncio.sleep(0.1)
