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


async def reset_world(
    bridge: MindcraftBridge,
    agent_names: list[str],
    *,
    wait: bool = True,
) -> None:
    """Reset world state between evaluation tasks.

    Args:
        wait: Set *False* when the caller is not the registered brain
            (e.g. the ``setup`` subcommand) so commands are fire-and-forget.
    """
    # Phase 1: fast commands (player state + time + entity cleanup)
    fast_cmds: list[str] = []
    for name in agent_names:
        fast_cmds.append(f"/clear {name}")
        fast_cmds.append(f"/tp {name} 0 -57 0")
        fast_cmds.append(f"/effect clear {name}")
        fast_cmds.append(f"/heal {name}")
        fast_cmds.append(f"/feed {name}")
    fast_cmds.append("/gamerule doDaylightCycle false")
    fast_cmds.append("/time set day")
    fast_cmds.append("/kill @e[type=!player,distance=..200]")

    if fast_cmds:
        await bridge.send_server_commands(fast_cmds, wait=wait)

    # Phase 2: terrain fills — 3 surface layers + 1 air clear.
    fill_cmds: list[str] = [
        "/fill -50 -60 -50 50 -60 50 stone",
        "/fill -50 -59 -50 50 -59 50 dirt",
        "/fill -50 -58 -50 50 -58 50 grass_block",
        "/fill -50 -57 -50 50 20 50 air",
    ]

    await bridge.send_server_commands(
        fill_cmds, wait=wait, timeout=120.0,
    )
    await asyncio.sleep(1)  # let server finish processing


async def setup_task(
    bridge: MindcraftBridge,
    agent_name: str,
    task: dict[str, Any],
    *,
    wait: bool = True,
) -> None:
    """Run setup commands for a specific task.

    Builds a single batch of commands and sends them in one round-trip.
    """
    cmds: list[str] = []

    for item, count in task.get("initial_inventory", {}).items():
        cmds.append(f"/give {agent_name} {item} {count}")

    for cmd in task.get("setup_commands", []):
        cmds.append(cmd)

    if cmds:
        await bridge.send_server_commands(cmds, wait=wait)
