"""Pure string formatting functions for rendering the system prompt from AgentFullState.

Mirrors the JS output of ``!stats``, ``!inventory``, ``!entities``, and
``!nearbyBlocks`` queries so that the LLM sees an identical system prompt
regardless of whether it was rendered by JS or Python.
"""

from __future__ import annotations

from mindcraft_brain.models.state import AgentFullState


def format_stats(state: AgentFullState) -> str:
    """Render the STATS section (matches JS ``!stats`` output)."""
    gp = state.gameplay
    pos = gp.position
    lines = [
        "STATS",
        f"- Position: x: {pos.x:.2f}, y: {pos.y:.2f}, z: {pos.z:.2f}",
        f"- Gamemode: {gp.gamemode}",
        f"- Health: {gp.health} / 20",
        f"- Hunger: {gp.hunger} / 20",
        f"- Biome: {gp.biome}",
        f"- Weather: {gp.weather}",
        f"- Time: {gp.timeLabel}",
    ]

    # JS has a missing \n before "- Current Action" (line 52: `\-` instead of `\n-`)
    # We replicate the intended format with the newline.
    lines.append(f"- Current Action: {state.action.current}")

    players = state.nearby.humanPlayers
    bots = state.nearby.botPlayers
    lines.append(
        "- Nearby Human Players: " + (", ".join(players) if players else "None.")
    )
    lines.append(
        "- Nearby Bot Players: " + (", ".join(bots) if bots else "None.")
    )

    lines.append(state.modes.summary)
    return "\n".join(lines)


def format_entities(state: AgentFullState) -> str:
    """Render the NEARBY_ENTITIES section (matches JS ``!entities`` output)."""
    parts: list[str] = ["NEARBY_ENTITIES"]

    for player in state.nearby.humanPlayers:
        parts.append(f"- Human player: {player}")
    for bot in state.nearby.botPlayers:
        parts.append(f"- Bot player: {bot}")

    entity_counts = state.nearby.entityCounts
    for entity_type, count in entity_counts.items():
        parts.append(f"- entities: {count} {entity_type}(s)")

    if len(parts) == 1:
        return "NEARBY_ENTITIES: none"

    return "\n".join(parts)


def format_nearby_blocks(state: AgentFullState) -> str:
    """Render the NEARBY_BLOCKS section (matches JS ``!nearbyBlocks`` output)."""
    block_types = state.nearby.blockTypes
    surr = state.surroundings

    if not block_types:
        return "NEARBY_BLOCKS: none"

    parts = ["NEARBY_BLOCKS"]
    for bt in block_types:
        parts.append(f"- {bt}")

    # Surrounding blocks (same as JS getSurroundingBlocks)
    parts.append(f"- Block Below: {surr.below}")
    parts.append(f"- Block at Legs: {surr.legs}")
    parts.append(f"- Block at Head: {surr.head}")
    if surr.firstBlockAboveHead is not None:
        parts.append(f"- First Solid Block Above Head: {surr.firstBlockAboveHead}")

    return "\n".join(parts)


def format_inventory(state: AgentFullState) -> str:
    """Render the INVENTORY section (matches JS ``!inventory`` output)."""
    inv = state.inventory
    counts = inv.counts

    parts = ["INVENTORY"]
    has_items = False
    for item, count in counts.items():
        if count > 0:
            parts.append(f"- {item}: {count}")
            has_items = True

    if not has_items:
        parts = ["INVENTORY: Nothing"]

    if has_items and state.gameplay.gamemode == "creative":
        parts.append(
            "(You have infinite items in creative mode. You do not need to gather resources!!)"
        )

    # Equipment
    eq = inv.equipment
    parts.append("WEARING: ")
    has_wearing = False
    if eq.helmet:
        parts.append(f"Head: {eq.helmet}")
        has_wearing = True
    if eq.chestplate:
        parts.append(f"Torso: {eq.chestplate}")
        has_wearing = True
    if eq.leggings:
        parts.append(f"Legs: {eq.leggings}")
        has_wearing = True
    if eq.boots:
        parts.append(f"Feet: {eq.boots}")
        has_wearing = True
    if not has_wearing:
        parts.append("Nothing")

    return "\n".join(parts)


def render_system_prompt(
    template: str,
    state: AgentFullState,
    agent_name: str,
    memory: str = "",
    goal: str | None = None,
    code_docs: str = "",
) -> str:
    """Replace all ``$VARIABLE`` placeholders in the template.

    Produces the same result as the JS ``replaceStrings()`` in prompter.js,
    using data from *state* instead of querying JS.
    """
    # Build the $STATS block: stats + entities + nearby blocks (same as JS)
    stats_block = (
        format_stats(state)
        + "\n"
        + format_entities(state)
        + "\n"
        + format_nearby_blocks(state)
    )

    self_prompt = ""
    if goal:
        self_prompt = f'YOUR CURRENT ASSIGNED GOAL: "{goal}"\n'

    prompt = template
    prompt = prompt.replace("$NAME", agent_name)
    prompt = prompt.replace("$STATS", stats_block)
    prompt = prompt.replace("$INVENTORY", format_inventory(state))
    prompt = prompt.replace("$MEMORY", memory)
    prompt = prompt.replace("$SELF_PROMPT", self_prompt)
    prompt = prompt.replace("$ACTION", state.action.current)
    prompt = prompt.replace("$CODE_DOCS", code_docs)

    return prompt
