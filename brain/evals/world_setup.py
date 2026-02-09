"""World reset and task setup routines for eval environments.

Sends Minecraft server commands via the bridge to reset world state
between evaluation tasks and set up task-specific resources.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from brain.bridge.client import MindcraftBridge

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Region placement helpers (non-overlapping)
# ---------------------------------------------------------------------------

def _is_overlapping(
    x_min: int, x_max: int, z_min: int, z_max: int,
    occupied: list[dict[str, int]],
) -> bool:
    for r in occupied:
        if x_min < r["x_max"] and x_max > r["x_min"] and \
           z_min < r["z_max"] and z_max > r["z_min"]:
            return True
    return False


def _find_valid_position(
    width: int, depth: int,
    center_x: float, center_z: float,
    occupied: list[dict[str, int]],
    *,
    max_attempts: int = 10_000,
) -> tuple[int, int]:
    min_x = int(center_x - 25)
    max_x = int(center_x + 25 - width)
    min_z = int(center_z - 25)
    max_z = int(center_z + 25 - depth)

    for _ in range(max_attempts):
        xs = random.randint(min_x, max_x)
        zs = random.randint(min_z, max_z)
        if not _is_overlapping(xs, xs + width - 1, zs, zs + depth - 1, occupied):
            return xs, zs
    raise RuntimeError("Failed to find non-overlapping position")


# ---------------------------------------------------------------------------
# Command generators for cooking world features
# ---------------------------------------------------------------------------

def _plant_crops_cmds(
    x_start: int, z_start: int, y: int,
    crop_and_age: str, *, till: bool = True,
) -> list[str]:
    cmds: list[str] = []
    for i in range(6):
        for j in range(6):
            x, z = x_start + i, z_start + j
            if till:
                cmds.append(f"/setblock {x} {y - 1} {z} farmland")
            cmds.append(f"/setblock {x} {y} {z} {crop_and_age}")
    return cmds


def _plant_mushrooms_cmds(x_start: int, z_start: int, y: int) -> list[str]:
    cmds: list[str] = []
    for i in range(4):
        for j in range(5):
            x, z = x_start + i, z_start + j
            cmds.append(f"/setblock {x} {y - 1} {z} mycelium")
            mtype = "red_mushroom" if (i + j) % 2 == 0 else "brown_mushroom"
            cmds.append(f"/setblock {x} {y} {z} {mtype}")
    return cmds


def _plant_sugar_cane_cmds(
    patches: list[dict[str, int]], y: int,
) -> list[str]:
    cmds: list[str] = []
    for patch in patches:
        cx = patch["x_start"] + 1
        cz = patch["z_start"] + 1
        cmds.append(f"/setblock {cx} {y - 1} {cz} water")
        for dx, dz in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            cmds.append(f"/setblock {cx + dx} {y} {cz + dz} sugar_cane[age=15]")
    return cmds


def _build_house_cmds(x_start: int, z_start: int, y: int) -> list[str]:
    cmds: list[str] = []
    width, depth, height = 10, 10, 5

    for x in range(x_start, x_start + depth + 1):
        for wy in range(y, y + height + 1):
            for z in range(z_start, z_start + width + 1):
                if wy == y:
                    if not (x == x_start + depth - 1 and z == z_start + width // 2):
                        cmds.append(f"/setblock {x} {wy} {z} stone_bricks")
                    continue

                is_wall = (
                    x == x_start or x == x_start + depth or
                    z == z_start or z == z_start + width or
                    wy == y + height
                )
                if is_wall:
                    is_window = (
                        (x == x_start or x == x_start + depth) and
                        (z == z_start + 3 or z == z_start + width - 3) and
                        (wy == y + 2 or wy == y + 3)
                    ) or (
                        (z == z_start or z == z_start + width) and
                        (x == x_start + 3 or x == x_start + depth - 3) and
                        (wy == y + 2 or wy == y + 3)
                    )
                    is_door = (
                        x == x_start + depth and
                        z == z_start + width // 2 and
                        (wy == y + 1 or wy == y + 2)
                    )
                    if not is_window and not is_door:
                        cmds.append(f"/setblock {x} {wy} {z} stone_bricks")

    # Entrance
    door_z = z_start + width // 2
    cmds.append(f"/setblock {x_start + depth - 1} {y} {door_z} stone_brick_stairs[facing=west]")
    cmds.append(f"/setblock {x_start + depth} {y} {door_z} air")

    # Roof
    for i in range(3):
        for x in range(x_start + i, x_start + depth - i + 1):
            for z in range(z_start + i, z_start + width - i + 1):
                if (x == x_start + i or x == x_start + depth - i or
                        z == z_start + i or z == z_start + width - i):
                    cmds.append(f"/setblock {x} {y + height + i} {z} cobblestone")

    # Interior items
    cmds.append(f"/setblock {x_start + 4} {y + 1} {z_start + 3} crafting_table")
    cmds.append(f"/setblock {x_start + 4} {y + 1} {z_start + 5} furnace")
    cmds.append(
        f'/data merge block {x_start + 4} {y + 1} {z_start + 5} '
        '{Items:[{Slot:1b,id:"minecraft:coal",Count:64b}]}'
    )
    cmds.append(f"/setblock {x_start + 4} {y + 1} {z_start + 7} smoker")
    cmds.append(
        f'/data merge block {x_start + 4} {y + 1} {z_start + 7} '
        '{Items:[{Slot:1b,id:"minecraft:coal",Count:64b}]}'
    )
    cmds.append(f"/setblock {x_start + depth - 3} {y + 1} {z_start + 2} bed")

    return cmds


def _kill_entities_cmds(entities: list[str]) -> list[str]:
    return [f"/kill @e[type={e},distance=..200]" for e in entities]


def _summon_animals_cmds(
    animals: list[str], amount: int, center_x: float, center_z: float, y: int,
) -> list[str]:
    cmds: list[str] = []
    for animal in animals:
        for _ in range(amount):
            x = int(center_x - 25 + random.random() * 50)
            z = int(center_z - 25 + random.random() * 50)
            cmds.append(f"/summon {animal} {x} {y} {z}")
    return cmds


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


async def setup_cooking_world(
    bridge: MindcraftBridge,
    agent_name: str,
    *,
    wait: bool = True,
) -> None:
    """Set up a cooking eval world (crops, house, animals).

    Mirrors JS ``CookingTaskInitiator.init()``.  Requires the agent to be
    in-game so its position can be read from ``bridge.agent_states``.
    """
    state = bridge.agent_states.get(agent_name)
    if not state:
        raise RuntimeError(f"No state for agent {agent_name}")

    pos = state.gameplay.position
    bot_x = math.floor(pos.x)
    bot_z = math.floor(pos.z)
    y = int(pos.y)

    # --- Clear base area ---
    clear_cmds = [
        f"/fill {bot_x} {y - 1} {bot_z} {bot_x + 50} {y - 3} {bot_z + 50} grass_block",
        f"/fill {bot_x} {y - 1} {bot_z} {bot_x - 50} {y - 3} {bot_z + 50} grass_block",
        f"/fill {bot_x} {y - 1} {bot_z} {bot_x - 50} {y - 3} {bot_z - 50} grass_block",
        f"/fill {bot_x} {y - 1} {bot_z} {bot_x + 50} {y - 3} {bot_z - 50} grass_block",
        f"/fill {bot_x} {y} {bot_z} {bot_x + 50} {y + 10} {bot_z + 50} air",
        f"/fill {bot_x} {y} {bot_z} {bot_x - 50} {y + 10} {bot_z + 50} air",
        f"/fill {bot_x} {y} {bot_z} {bot_x - 50} {y + 10} {bot_z - 50} air",
        f"/fill {bot_x} {y} {bot_z} {bot_x + 50} {y + 10} {bot_z - 50} air",
    ]
    await bridge.send_server_commands(clear_cmds, wait=wait, timeout=120.0)

    # --- Region placement ---
    regions_to_place = [
        {"type": "wheat",      "width": 3 + 4, "depth": 3 + 4},
        {"type": "beetroots",  "width": 3 + 4, "depth": 3 + 4},
        {"type": "mushrooms",  "width": 3 + 4, "depth": 3 + 4},
        {"type": "potatoes",   "width": 3 + 4, "depth": 3 + 4},
        {"type": "carrots",    "width": 3 + 4, "depth": 3 + 4},
        {"type": "sugar_cane", "width": 3 + 4, "depth": 3 + 4},
        {"type": "sugar_cane", "width": 3 + 4, "depth": 3 + 4},
        {"type": "pumpkins",   "width": 5 + 4, "depth": 1 + 4},
        {"type": "house",      "width": 11 + 4, "depth": 11 + 4},
    ]

    occupied: list[dict[str, int]] = [
        {"x_min": bot_x - 1, "x_max": bot_x + 1,
         "z_min": bot_z - 1, "z_max": bot_z + 1},
    ]
    positions: dict[str, Any] = {}

    for region in regions_to_place:
        xs, zs = _find_valid_position(
            region["width"], region["depth"], pos.x, pos.z, occupied,
        )
        occupied.append({
            "x_min": xs, "x_max": xs + region["width"] - 1,
            "z_min": zs, "z_max": zs + region["depth"] - 1,
        })
        rtype = region["type"]
        if rtype == "sugar_cane":
            positions.setdefault("sugar_cane", []).append(
                {"x_start": xs, "z_start": zs},
            )
        else:
            positions[rtype] = {"x_start": xs, "z_start": zs}

    # --- Build commands ---
    cmds: list[str] = []
    cmds.extend(_plant_crops_cmds(
        positions["wheat"]["x_start"], positions["wheat"]["z_start"], y,
        "wheat[age=7]", till=True,
    ))
    cmds.extend(_plant_crops_cmds(
        positions["beetroots"]["x_start"], positions["beetroots"]["z_start"], y,
        "beetroots[age=3]", till=True,
    ))
    cmds.extend(_plant_mushrooms_cmds(
        positions["mushrooms"]["x_start"], positions["mushrooms"]["z_start"], y,
    ))
    cmds.extend(_plant_crops_cmds(
        positions["potatoes"]["x_start"], positions["potatoes"]["z_start"], y,
        "potatoes[age=7]", till=True,
    ))
    cmds.extend(_plant_crops_cmds(
        positions["carrots"]["x_start"], positions["carrots"]["z_start"], y,
        "carrots[age=7]", till=True,
    ))
    cmds.extend(_plant_crops_cmds(
        positions["pumpkins"]["x_start"], positions["pumpkins"]["z_start"], y,
        "pumpkin", till=False,
    ))
    cmds.extend(_plant_sugar_cane_cmds(positions["sugar_cane"], y))
    cmds.extend(_build_house_cmds(
        positions["house"]["x_start"], positions["house"]["z_start"], y,
    ))

    animals = ["chicken", "cow", "llama", "mooshroom", "pig", "rabbit", "sheep"]
    cmds.extend(_kill_entities_cmds(["item"]))
    cmds.extend(_kill_entities_cmds(animals))
    cmds.extend(_kill_entities_cmds(["item"]))
    cmds.extend(_summon_animals_cmds(animals, 8, pos.x, pos.z, y))

    # Send in batches to avoid overwhelming the server
    batch_size = 100
    for i in range(0, len(cmds), batch_size):
        await bridge.send_server_commands(cmds[i : i + batch_size], wait=wait)
    await asyncio.sleep(1)


# ---------------------------------------------------------------------------
# Construction world setup
# ---------------------------------------------------------------------------

def generate_blueprint_clear_commands(
    blueprint: dict[str, Any],
) -> tuple[list[str], dict[str, int]]:
    """Generate /setblock air commands to clear a blueprint area.

    Mirrors JS ``Blueprint.autoDelete()``.

    Returns:
        A tuple of (commands, nearby_position) where *nearby_position* is a
        dict with keys ``x``, ``y``, ``z`` — a safe spot near the blueprint.
    """
    commands: list[str] = []
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")

    for level in blueprint.get("levels", []):
        bx, by, bz = level["coordinates"]
        placement = level["placement"]

        min_x = min(min_x, bx)
        max_x = max(max_x, bx + len(placement[0]) - 1)
        min_y = min(min_y, by)
        max_y = max(max_y, by)
        min_z = min(min_z, bz)
        max_z = max(max_z, bz + len(placement) - 1)

        for z_off, row in enumerate(placement):
            for x_off, block in enumerate(row):
                if block and block != "air":
                    commands.append(f"/setblock {bx + x_off} {by} {bz + z_off} air")

    nearby = {
        "x": int(max_x) + 5,
        "y": int(min_y),
        "z": int(min_z),
    }
    return commands, nearby


async def setup_construction_world(
    bridge: MindcraftBridge,
    agent_names: list[str],
    blueprint: dict[str, Any],
    *,
    wait: bool = True,
) -> None:
    """Clear the blueprint area and teleport agents to the build site.

    Mirrors JS ``Task.teleportBots()`` construction branch +
    ``Blueprint.autoDelete()``.
    """
    commands, nearby = generate_blueprint_clear_commands(blueprint)

    # Teleport all agents to the first level coordinates
    first_coord = blueprint["levels"][0]["coordinates"]
    tp_cmds = [
        f"/tp {name} {first_coord[0]} {first_coord[1]} {first_coord[2]}"
        for name in agent_names
    ]
    await bridge.send_server_commands(tp_cmds + commands, wait=wait)
