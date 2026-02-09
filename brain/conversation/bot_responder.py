"""LLM-based decision: should the agent respond to another bot right now?

Ports the ``promptShouldRespondToBot`` logic from ``prompter.js``.
Uses the ``bot_responder`` template from ``_default.json``.
"""

from __future__ import annotations

import logfire

from pydantic_ai import Agent

log = logfire.with_tags("conversation")

BOT_RESPONDER_TEMPLATE = (
    "You are a minecraft bot named $NAME that is currently in conversation "
    "with another AI bot. Both of you can take actions with the !command syntax, "
    "and actions take time to complete. You are currently busy with the following "
    "action: '$ACTION' but have received a new message. Decide whether to "
    "'respond' immediately or 'ignore' it and wait for your current action to "
    "finish. Be conservative and only respond when necessary, like when you need "
    "to change/stop your action, or convey necessary information. "
    "Example 1: You:Building a house! !newAction('Build a house.').\n"
    "Other Bot: 'Come here!'\n"
    "Your decision: ignore\n"
    "Example 2: You:Collecting dirt !collectBlocks('dirt',10).\n"
    "Other Bot: 'No, collect some wood instead.'\n"
    "Your decision: respond\n"
    "Example 3: You:Coming to you now. !goToPlayer('billy',3).\n"
    "Other Bot: 'What biome are you in?'\n"
    "Your decision: respond\n"
    "Actual Conversation: $TO_SUMMARIZE\n"
    "Decide by outputting ONLY 'respond' or 'ignore', nothing else. Your decision:"
)


async def should_respond_to_bot(
    model: str,
    agent_name: str,
    current_action: str,
    new_message: str,
) -> bool:
    """Ask the LLM whether the agent should respond to a bot message now.

    Returns True if the LLM outputs "respond", False otherwise.
    """
    prompt = BOT_RESPONDER_TEMPLATE.replace("$NAME", agent_name)
    prompt = prompt.replace("$ACTION", current_action)
    prompt = prompt.replace("$TO_SUMMARIZE", new_message)

    agent = Agent(model)
    try:
        result = await agent.run(prompt)
        decision = result.output.strip().lower()
        log.info("Bot responder decision for {agent_name}: {decision}", agent_name=agent_name, decision=decision)
        return decision == "respond"
    except Exception:
        log.exception("Bot responder LLM call failed, defaulting to respond")
        return True
