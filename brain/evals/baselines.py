"""Predefined baseline tasks for smoke-testing the agent."""

from __future__ import annotations

from typing import Any

BASELINES: dict[str, tuple[dict[str, Any], str]] = {
    "break-logs": (
        {
            "goal": "Break 4 nearby oak logs.",
            "initial_inventory": {},
            "setup_commands": [
                "/setblock 3 -57 3 oak_log",
                "/setblock 3 -56 3 oak_log",
                "/setblock 3 -55 3 oak_log",
                "/setblock 3 -54 3 oak_log",
            ],
            "target": "oak_log",
            "number_of_target": 4,
            "timeout": 120,
            "request_limit": 5,
        },
        "Break 4 nearby oak logs (no tools needed).",
    ),
    "craft-planks": (
        {
            "goal": "Craft oak planks from the log in your inventory.",
            "initial_inventory": {"oak_log": 1},
            "setup_commands": [],
            "target": "oak_planks",
            "number_of_target": 4,
            "timeout": 60,
            "request_limit": 20,
        },
        "Craft planks from 1 oak log (inventory-only).",
    ),
    "craft-table": (
        {
            "goal": "Craft a crafting table from the planks in your inventory.",
            "initial_inventory": {"oak_planks": 4},
            "setup_commands": [],
            "target": "crafting_table",
            "number_of_target": 1,
            "timeout": 60,
            "request_limit": 8,
        },
        "Craft a crafting table from 4 planks (inventory-only).",
    ),
    "craft-sticks": (
        {
            "goal": "Craft sticks from the planks in your inventory.",
            "initial_inventory": {"oak_planks": 2},
            "setup_commands": [],
            "target": "stick",
            "number_of_target": 4,
            "timeout": 60,
            "request_limit": 8,
        },
        "Craft sticks from 2 planks (inventory-only).",
    ),
    "craft-pickaxe": (
        {
            "goal": "Craft a wooden pickaxe. There is a crafting table nearby.",
            "initial_inventory": {"oak_planks": 3, "stick": 2},
            "setup_commands": [
                "/setblock 2 -57 2 crafting_table",
            ],
            "target": "wooden_pickaxe",
            "number_of_target": 1,
            "timeout": 90,
            "request_limit": 8,
        },
        "Craft a wooden pickaxe (planks + sticks + nearby table).",
    ),
    "craft-table-from-logs": (
        {
            "goal": "Collect the nearby oak logs and craft a crafting table.",
            "initial_inventory": {},
            "setup_commands": [
                "/setblock 3 -57 3 oak_log",
                "/setblock 3 -56 3 oak_log",
            ],
            "target": "crafting_table",
            "number_of_target": 1,
            "timeout": 300,
            "request_limit": 20,
        },
        "Gather logs + craft a crafting table (compound task).",
    ),
    "craft-shears": (
        {
            "goal": "Craft shears from the iron ingots in your inventory. There is a crafting table nearby.",
            "initial_inventory": {"iron_ingot": 2},
            "setup_commands": [
                "/setblock 2 -57 2 crafting_table",
            ],
            "target": "shears",
            "number_of_target": 1,
            "timeout": 60,
            "request_limit": 40,
        },
        "Craft shears from 2 iron ingots (nearby table).",
    ),
}
