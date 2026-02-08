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
    cmd_agent: str | None = None,
    wait: bool = True,
) -> None:
    """Reset world state between evaluation tasks.

    Args:
        cmd_agent: Agent to route commands through.
            Defaults to ``agent_names[0]``.  Pass ``"mod"`` to use the
            persistent mod bot instead.
        wait: Set *False* when the caller is not the registered brain
            (e.g. the ``setup`` subcommand) so commands are fire-and-forget.
    """
    cmd_agent = cmd_agent or agent_names[0]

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
        await bridge.send_server_commands(cmd_agent, fast_cmds, wait=wait)

    # Phase 2: terrain fills — chunked into 25-wide strips to stay under
    # the server's 32768-block fill limit per command.
    fill_cmds: list[str] = []
    for x_start in range(-50, 51, 25):
        x_end = min(x_start + 24, 50)
        fill_cmds.append(f"/fill {x_start} -60 -50 {x_end} -60 50 stone")
        fill_cmds.append(f"/fill {x_start} -59 -50 {x_end} -59 50 dirt")
        fill_cmds.append(f"/fill {x_start} -58 -50 {x_end} -58 50 grass_block")
        # Air from y=-57 to y=20 in 10-layer chunks
        y = -57
        while y <= 20:
            y_top = min(y + 9, 20)
            fill_cmds.append(f"/fill {x_start} {y} -50 {x_end} {y_top} 50 air")
            y = y_top + 1

    await bridge.send_server_commands(
        cmd_agent, fill_cmds, wait=wait, timeout=120.0,
    )
    await asyncio.sleep(1)  # let server finish processing


async def setup_task(
    bridge: MindcraftBridge,
    agent_name: str,
    task: dict[str, Any],
    *,
    cmd_agent: str | None = None,
    wait: bool = True,
) -> None:
    """Run setup commands for a specific task.

    Builds a single batch of commands and sends them in one round-trip.

    Args:
        cmd_agent: Agent to route commands through. Defaults to *agent_name*.
    """
    cmd_agent = cmd_agent or agent_name

    cmds: list[str] = []

    for item, count in task.get("initial_inventory", {}).items():
        cmds.append(f"/give {agent_name} {item} {count}")

    for cmd in task.get("setup_commands", []):
        cmds.append(cmd)

    if cmds:
        await bridge.send_server_commands(cmd_agent, cmds, wait=wait)
