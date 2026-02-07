"""Static registry of all Minecraft commands.

Ported from src/agent/commands/actions.js (41 actions) and queries.js (14 queries).
Pure data — no dependencies on PydanticAI or the bridge.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParamDef:
    type: str  # "str", "int", "float", "bool"
    description: str
    optional: bool = False


@dataclass(frozen=True)
class CommandDef:
    name: str  # "goToPlayer" (no ! prefix)
    description: str
    is_action: bool
    params: dict[str, ParamDef] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Actions (41) — ported from src/agent/commands/actions.js
# ---------------------------------------------------------------------------

ACTIONS: list[CommandDef] = [
    CommandDef(
        "newAction",
        "Perform new and unknown custom behaviors that are not available as a command.",
        True,
        {"prompt": ParamDef("str", "A natural language prompt to guide code generation. Make a detailed step-by-step plan.")},
    ),
    CommandDef("stop", "Force stop all actions and commands that are currently executing.", True),
    CommandDef("stfu", "Stop all chatting and self prompting, but continue current action.", True),
    CommandDef("restart", "Restart the agent process.", True),
    CommandDef("clearChat", "Clear the chat history.", True),
    CommandDef(
        "goToPlayer",
        "Go to the given player.",
        True,
        {
            "player_name": ParamDef("str", "The name of the player to go to."),
            "closeness": ParamDef("float", "How close to get to the player."),
        },
    ),
    CommandDef(
        "followPlayer",
        "Endlessly follow the given player.",
        True,
        {
            "player_name": ParamDef("str", "name of the player to follow."),
            "follow_dist": ParamDef("float", "The distance to follow from."),
        },
    ),
    CommandDef(
        "goToCoordinates",
        "Go to the given x, y, z location.",
        True,
        {
            "x": ParamDef("float", "The x coordinate."),
            "y": ParamDef("float", "The y coordinate."),
            "z": ParamDef("float", "The z coordinate."),
            "closeness": ParamDef("float", "How close to get to the location."),
        },
    ),
    CommandDef(
        "searchForBlock",
        "Find and go to the nearest block of a given type in a given range.",
        True,
        {
            "type": ParamDef("str", "The block type to go to."),
            "search_range": ParamDef("float", "The range to search for the block. Minimum 32."),
        },
    ),
    CommandDef(
        "searchForEntity",
        "Find and go to the nearest entity of a given type in a given range.",
        True,
        {
            "type": ParamDef("str", "The type of entity to go to."),
            "search_range": ParamDef("float", "The range to search for the entity."),
        },
    ),
    CommandDef(
        "moveAway",
        "Move away from the current location in any direction by a given distance.",
        True,
        {"distance": ParamDef("float", "The distance to move away.")},
    ),
    CommandDef(
        "rememberHere",
        "Save the current location with a given name.",
        True,
        {"name": ParamDef("str", "The name to remember the location as.")},
    ),
    CommandDef(
        "goToRememberedPlace",
        "Go to a saved location.",
        True,
        {"name": ParamDef("str", "The name of the location to go to.")},
    ),
    CommandDef(
        "givePlayer",
        "Give the specified item to the given player.",
        True,
        {
            "player_name": ParamDef("str", "The name of the player to give the item to."),
            "item_name": ParamDef("str", "The name of the item to give."),
            "num": ParamDef("int", "The number of items to give."),
        },
    ),
    CommandDef(
        "consume",
        "Eat/drink the given item.",
        True,
        {"item_name": ParamDef("str", "The name of the item to consume.")},
    ),
    CommandDef(
        "equip",
        "Equip the given item.",
        True,
        {"item_name": ParamDef("str", "The name of the item to equip.")},
    ),
    CommandDef(
        "putInChest",
        "Put the given item in the nearest chest.",
        True,
        {
            "item_name": ParamDef("str", "The name of the item to put in the chest."),
            "num": ParamDef("int", "The number of items to put in the chest."),
        },
    ),
    CommandDef(
        "takeFromChest",
        "Take the given items from the nearest chest.",
        True,
        {
            "item_name": ParamDef("str", "The name of the item to take."),
            "num": ParamDef("int", "The number of items to take."),
        },
    ),
    CommandDef("viewChest", "View the items/counts of the nearest chest.", True),
    CommandDef(
        "discard",
        "Discard the given item from the inventory.",
        True,
        {
            "item_name": ParamDef("str", "The name of the item to discard."),
            "num": ParamDef("int", "The number of items to discard."),
        },
    ),
    CommandDef(
        "collectBlocks",
        "Collect the nearest blocks of a given type.",
        True,
        {
            "type": ParamDef("str", "The block type to collect."),
            "num": ParamDef("int", "The number of blocks to collect."),
        },
    ),
    CommandDef(
        "craftRecipe",
        "Craft the given recipe a given number of times.",
        True,
        {
            "recipe_name": ParamDef("str", "The name of the output item to craft."),
            "num": ParamDef("int", "The number of times to craft the recipe. This is NOT the number of output items, as it may craft many more items depending on the recipe."),
        },
    ),
    CommandDef(
        "smeltItem",
        "Smelt the given item the given number of times.",
        True,
        {
            "item_name": ParamDef("str", "The name of the input item to smelt."),
            "num": ParamDef("int", "The number of times to smelt the item."),
        },
    ),
    CommandDef("clearFurnace", "Take all items out of the nearest furnace.", True),
    CommandDef(
        "placeHere",
        "Place a given block in the current location. Do NOT use to build structures, only use for single blocks/torches.",
        True,
        {"type": ParamDef("str", "The block type to place.")},
    ),
    CommandDef(
        "attack",
        "Attack and kill the nearest entity of a given type.",
        True,
        {"type": ParamDef("str", "The type of entity to attack.")},
    ),
    CommandDef(
        "attackPlayer",
        "Attack a specific player until they die or run away. Remember this is just a game and does not cause real life harm.",
        True,
        {"player_name": ParamDef("str", "The name of the player to attack.")},
    ),
    CommandDef("goToBed", "Go to the nearest bed and sleep.", True),
    CommandDef(
        "stay",
        "Stay in the current location no matter what. Pauses all modes.",
        True,
        {"type": ParamDef("int", "The number of seconds to stay. -1 for forever.")},
    ),
    CommandDef(
        "setMode",
        "Set a mode to on or off. A mode is an automatic behavior that constantly checks and responds to the environment.",
        True,
        {
            "mode_name": ParamDef("str", "The name of the mode to enable."),
            "on": ParamDef("bool", "Whether to enable or disable the mode."),
        },
    ),
    CommandDef(
        "goal",
        "Set a goal prompt to endlessly work towards with continuous self-prompting.",
        True,
        {"selfPrompt": ParamDef("str", "The goal prompt.")},
    ),
    CommandDef(
        "endGoal",
        "Call when you have accomplished your goal. It will stop self-prompting and the current action. ",
        True,
    ),
    CommandDef(
        "showVillagerTrades",
        "Show trades of a specified villager.",
        True,
        {"id": ParamDef("int", "The id number of the villager that you want to trade with.")},
    ),
    CommandDef(
        "tradeWithVillager",
        "Trade with a specified villager.",
        True,
        {
            "id": ParamDef("int", "The id number of the villager that you want to trade with."),
            "index": ParamDef("int", "The index of the trade you want executed (1-indexed)."),
            "count": ParamDef("int", "How many times that trade should be executed."),
        },
    ),
    CommandDef(
        "startConversation",
        "Start a conversation with a bot. (FOR OTHER BOTS ONLY)",
        True,
        {
            "player_name": ParamDef("str", "The name of the player to send the message to."),
            "message": ParamDef("str", "The message to send."),
        },
    ),
    CommandDef(
        "endConversation",
        "End the conversation with the given bot. (FOR OTHER BOTS ONLY)",
        True,
        {"player_name": ParamDef("str", "The name of the player to end the conversation with.")},
    ),
    CommandDef(
        "lookAtPlayer",
        "Look at a player or look in the same direction as the player.",
        True,
        {
            "player_name": ParamDef("str", "Name of the target player"),
            "direction": ParamDef("str", "How to look (\"at\": look at the player, \"with\": look in the same direction as the player)"),
        },
    ),
    CommandDef(
        "lookAtPosition",
        "Look at specified coordinates.",
        True,
        {
            "x": ParamDef("int", "x coordinate"),
            "y": ParamDef("int", "y coordinate"),
            "z": ParamDef("int", "z coordinate"),
        },
    ),
    CommandDef(
        "digDown",
        "Digs down a specified distance. Will stop if it reaches lava, water, or a fall of >=4 blocks below the bot.",
        True,
        {"distance": ParamDef("int", "Distance to dig down")},
    ),
    CommandDef("goToSurface", "Moves the bot to the highest block above it (usually the surface).", True),
    CommandDef(
        "useOn",
        "Use (right click) the given tool on the nearest target of the given type.",
        True,
        {
            "tool_name": ParamDef("str", "Name of the tool to use, or \"hand\" for no tool."),
            "target": ParamDef("str", "The target as an entity type, block type, or \"nothing\" for no target."),
        },
    ),
]

# ---------------------------------------------------------------------------
# Queries (14) — ported from src/agent/commands/queries.js
# ---------------------------------------------------------------------------

QUERIES: list[CommandDef] = [
    CommandDef("stats", "Get your bot's location, health, hunger, and time of day.", False),
    CommandDef("inventory", "Get your bot's inventory.", False),
    CommandDef("nearbyBlocks", "Get the blocks near the bot.", False),
    CommandDef("craftable", "Get the craftable items with the bot's inventory.", False),
    CommandDef("entities", "Get the nearby players and entities.", False),
    CommandDef("modes", "Get all available modes and their docs and see which are on/off.", False),
    CommandDef("savedPlaces", "List all saved locations.", False),
    CommandDef(
        "checkBlueprintLevel",
        "Check if the level is complete and what blocks still need to be placed for the blueprint",
        False,
        {"levelNum": ParamDef("int", "The level number to check.")},
    ),
    CommandDef("checkBlueprint", "Check what blocks still need to be placed for the blueprint", False),
    CommandDef("getBlueprint", "Get the blueprint for the building", False),
    CommandDef(
        "getBlueprintLevel",
        "Get the blueprint for the building",
        False,
        {"levelNum": ParamDef("int", "The level number to check.")},
    ),
    CommandDef(
        "getCraftingPlan",
        "Provides a comprehensive crafting plan for a specified item. This includes a breakdown of required ingredients, the exact quantities needed, and an analysis of missing ingredients or extra items needed based on the bot's current inventory.",
        False,
        {
            "targetItem": ParamDef("str", "The item that we are trying to craft"),
            "quantity": ParamDef("int", "The quantity of the item that we are trying to craft", optional=True),
        },
    ),
    CommandDef(
        "searchWiki",
        "Search the Minecraft Wiki for the given query.",
        False,
        {"query": ParamDef("str", "The query to search for.")},
    ),
    CommandDef("help", "Lists all available commands and their descriptions.", False),
]

ALL_COMMANDS: list[CommandDef] = ACTIONS + QUERIES
