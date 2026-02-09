"""Bot-to-bot conversation management.

Ports the core logic from ``conversation.js``: message queuing, response
scheduling with timing delays, conversation lifecycle (start/end), and
the monitor loop that detects disconnected partners.
"""

from __future__ import annotations

import asyncio
import logfire
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Coroutine

from brain.conversation.bot_responder import should_respond_to_bot

if TYPE_CHECKING:
    from brain.bridge.client import MindcraftBridge

log = logfire.with_tags("conversation")

FAST_DELAY = 0.2  # seconds
LONG_DELAY = 5.0  # seconds
WAIT_TIME_START = 30.0  # seconds — timeout before nudging
MONITOR_INTERVAL = 1.0  # seconds
DISCONNECT_TIMEOUT = 10.0  # seconds

# Actions that allow responding even when busy
TALK_OVER_ACTIONS = ("stay", "followPlayer", "mode:")

# Type for the callback that processes a compiled message
HandleMessageFn = Callable[[str, str], Coroutine[Any, Any, str]]


@dataclass
class _QueuedMessage:
    """A single queued incoming message from another bot."""
    message: str
    start: bool = False
    end: bool = False


@dataclass
class _Conversation:
    """Tracks one conversation with another bot."""
    name: str
    active: bool = False
    ignore_until_start: bool = False
    in_queue: list[_QueuedMessage] = field(default_factory=list)
    _timer_task: asyncio.Task[None] | None = field(default=None, repr=False)

    def reset(self) -> None:
        self.active = False
        self.ignore_until_start = False
        self.in_queue = []
        self._cancel_timer()

    def end(self) -> None:
        self.active = False
        self.ignore_until_start = True
        self._cancel_timer()

    def queue(self, msg: _QueuedMessage) -> None:
        self.in_queue.append(msg)

    def _cancel_timer(self) -> None:
        if self._timer_task and not self._timer_task.done():
            self._timer_task.cancel()
        self._timer_task = None


class ConversationManager:
    """Manages bot-to-bot conversations for a single agent."""

    def __init__(
        self,
        bridge: MindcraftBridge,
        agent_name: str,
        model: str,
        command_lock: asyncio.Lock,
        handle_message_fn: HandleMessageFn,
        pause_self_prompter_fn: Callable[[], Coroutine[Any, Any, None]],
        resume_self_prompter_fn: Callable[[], Coroutine[Any, Any, None]],
        is_self_prompter_paused_fn: Callable[[], bool],
    ) -> None:
        self.bridge = bridge
        self.agent_name = agent_name
        self.model = model
        self._command_lock = command_lock
        self._handle_message_fn = handle_message_fn
        self._pause_self_prompter = pause_self_prompter_fn
        self._resume_self_prompter = resume_self_prompter_fn
        self._is_self_prompter_paused = is_self_prompter_paused_fn

        self._convos: dict[str, _Conversation] = {}
        self._active_conversation: _Conversation | None = None
        self._awaiting_response = False
        self._monitor_task: asyncio.Task[None] | None = None
        self._wait_time_limit = WAIT_TIME_START

    # --- Public API ---

    def is_other_agent(self, name: str) -> bool:
        """Check if *name* is another known agent (from bridge status list)."""
        return any(s.name == name for s in self.bridge.agent_statuses)

    def _other_agent_in_game(self, name: str) -> bool:
        return any(s.name == name and s.in_game for s in self.bridge.agent_statuses)

    def in_conversation(self, other: str | None = None) -> bool:
        """Check if we're in an active conversation (optionally with *other*)."""
        if other:
            convo = self._convos.get(other)
            return convo.active if convo else False
        return any(c.active for c in self._convos.values())

    def get_active_partner(self) -> str | None:
        """Return the name of the active conversation partner, if any."""
        return self._active_conversation.name if self._active_conversation else None

    async def start_conversation(self, target: str, message: str) -> str:
        """Initiate a conversation with another bot. Returns status string."""
        if not self.is_other_agent(target):
            return f"{target} is not a known bot."

        convo = self._get_convo(target)
        convo.reset()

        # Pause self-prompter for conversation
        if self._is_self_prompter_paused is not None:
            await self._pause_self_prompter()

        if convo.active:
            return f"Already in conversation with {target}."

        convo.active = True
        self._active_conversation = convo
        self._start_monitor()
        await self.send_to_bot(target, message, start=True)
        return f"Started conversation with {target}."

    async def end_conversation(self, name: str) -> None:
        """End conversation with the named bot."""
        convo = self._convos.get(name)
        if not convo:
            return

        # Compile remaining queued messages into history
        compiled = self._compile_in_messages(convo)
        if compiled and compiled.message.strip():
            # Let the agent know the conversation ended via handle_message
            log.info("Flushing {char_count} chars of queued messages from {name}", char_count=len(compiled.message), name=name)

        convo.end()

        if self._active_conversation and self._active_conversation.name == name:
            self._stop_monitor()
            self._active_conversation = None
            if self._is_self_prompter_paused() and not self.in_conversation():
                await self._schedule_resume_self_prompter()

    async def end_all_conversations(self) -> None:
        """End all active conversations."""
        for name in list(self._convos):
            await self.end_conversation(name)
        if self._is_self_prompter_paused():
            await self._schedule_resume_self_prompter()

    async def receive_from_bot(
        self, sender: str, message: str, start: bool, end: bool
    ) -> None:
        """Handle an incoming bot-to-bot message. Schedules a response."""
        convo = self._get_convo(sender)

        if convo.ignore_until_start and not start:
            return

        # Check if we're in a different conversation
        if self.in_conversation() and not self.in_conversation(sender):
            await self.send_to_bot(
                sender,
                f"I'm talking to someone else, try again later. !endConversation(\"{sender}\")",
                open_chat=False,
            )
            await self.end_conversation(sender)
            return

        if start:
            convo.reset()
            self._start_conversation_from_other(sender)

        self._awaiting_response = False
        convo.queue(_QueuedMessage(message=message, start=start, end=end))

        # Pause self-prompter for incoming conversations
        await self._pause_self_prompter()

        await self._schedule_process_in_message(sender, message, convo)

    async def send_to_bot(
        self, target: str, message: str, start: bool = False, open_chat: bool = True
    ) -> None:
        """Send a message to another bot via bridge."""
        if not self.is_other_agent(target):
            log.warn("{agent_name} tried to send bot message to non-bot {target}", agent_name=self.agent_name, target=target)
            return

        convo = self._get_convo(target)

        if open_chat:
            await self.bridge.send_chat_output(
                self.agent_name, f"(To {target}) {message}", "system"
            )

        if convo.ignore_until_start:
            return

        convo.active = True
        end = "!endConversation" in message

        self._awaiting_response = True
        await self.bridge.send_bot_chat(
            self.agent_name, target, message, start=start, end=end,
        )

    # --- Internals ---

    def _get_convo(self, name: str) -> _Conversation:
        if name not in self._convos:
            self._convos[name] = _Conversation(name=name)
        return self._convos[name]

    def _start_conversation_from_other(self, name: str) -> None:
        """Start tracking a conversation initiated by another bot."""
        convo = self._get_convo(name)
        convo.active = True
        self._active_conversation = convo
        self._start_monitor()

    def _is_busy(self) -> bool:
        """Check if our agent is currently executing a command."""
        return self._command_lock.locked()

    def _is_other_busy(self, name: str) -> bool:
        """Check if the other agent is currently executing an action."""
        state = self.bridge.agent_states.get(name)
        if state is None:
            return False
        return not state.action.isIdle

    def _get_current_action(self) -> str:
        """Get the current action label for this agent."""
        state = self.bridge.agent_states.get(self.agent_name)
        if state is None:
            return "Idle"
        return state.action.current

    def _can_talk_over(self) -> bool:
        """Check if our current action allows talking over it."""
        action = self._get_current_action()
        return any(a in action for a in TALK_OVER_ACTIONS)

    async def _schedule_process_in_message(
        self, sender: str, message: str, convo: _Conversation
    ) -> None:
        """Schedule response with delay based on busy state (ports JS logic)."""
        convo._cancel_timer()

        i_busy = self._is_busy()
        other_busy = self._is_other_busy(sender)

        if i_busy and other_busy:
            # Both busy — only respond if we can talk over
            if self._can_talk_over():
                convo._timer_task = asyncio.create_task(
                    self._delayed_process(sender, FAST_DELAY)
                )
            # else don't respond
        elif other_busy:
            # Other busy, I'm idle — long delay
            convo._timer_task = asyncio.create_task(
                self._delayed_process(sender, LONG_DELAY)
            )
        elif i_busy:
            # I'm busy, other idle
            if self._can_talk_over():
                convo._timer_task = asyncio.create_task(
                    self._delayed_process(sender, FAST_DELAY)
                )
            else:
                # Ask LLM whether to respond
                should = await should_respond_to_bot(
                    self.model, self.agent_name, self._get_current_action(), message,
                )
                log.info(
                    "{agent_name} decided to {decision} to {sender}",
                    agent_name=self.agent_name, decision="respond" if should else "not respond", sender=sender,
                )
                if should:
                    convo._timer_task = asyncio.create_task(
                        self._delayed_process(sender, FAST_DELAY)
                    )
        else:
            # Neither busy — fast response
            convo._timer_task = asyncio.create_task(
                self._delayed_process(sender, FAST_DELAY)
            )

    async def _delayed_process(self, sender: str, delay: float) -> None:
        """Wait *delay* seconds then process the message queue."""
        await asyncio.sleep(delay)
        await self._process_in_message_queue(sender)

    async def _process_in_message_queue(self, sender: str) -> None:
        """Compile queued messages and handle the full message."""
        convo = self._get_convo(sender)
        compiled = self._compile_in_messages(convo)
        if compiled is None:
            return
        await self._handle_full_in_message(sender, compiled)

    @staticmethod
    def _compile_in_messages(convo: _Conversation) -> _QueuedMessage | None:
        """Merge all queued messages into one."""
        if not convo.in_queue:
            return None
        full_message = ""
        last: _QueuedMessage | None = None
        while convo.in_queue:
            last = convo.in_queue.pop(0)
            full_message += last.message
        # Return a merged message with flags from the last item
        return _QueuedMessage(message=full_message, start=last.start if last else False, end=last.end if last else False)

    async def _handle_full_in_message(
        self, sender: str, received: _QueuedMessage
    ) -> None:
        """Process a compiled incoming message from another bot."""
        log.info("{agent_name} responding to '{message}' from {sender}", agent_name=self.agent_name, message=received.message[:80], sender=sender)

        convo = self._get_convo(sender)
        convo.active = True

        message = f"(FROM OTHER BOT){received.message}"

        if received.end:
            await self.end_conversation(sender)
            message = f"Conversation with {sender} ended with message: \"{message}\""
            # Process as system message (bot won't route response back)
            response = await self._handle_message_fn("system", message)
            return

        convo._timer_task = None

        # Handle message from the other bot
        response = await self._handle_message_fn(sender, message)

        # Route response back to the sender bot
        if response and response.strip() and response.strip() != "\t":
            await self.send_to_bot(sender, response)

    # --- Monitor loop ---

    def _start_monitor(self) -> None:
        """Start the connection monitor loop."""
        self._stop_monitor()
        self._wait_time_limit = WAIT_TIME_START
        self._monitor_task = asyncio.create_task(self._monitor_loop())

    def _stop_monitor(self) -> None:
        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()
        self._monitor_task = None
        self._awaiting_response = False

    async def _monitor_loop(self) -> None:
        """Monitor active conversation for timeouts and disconnections."""
        wait_time = 0.0
        try:
            while self._active_conversation:
                await asyncio.sleep(MONITOR_INTERVAL)

                if not self._active_conversation:
                    break

                partner = self._active_conversation.name

                # Check for response timeout
                if self._awaiting_response and not self._is_busy():
                    wait_time += MONITOR_INTERVAL
                    if wait_time > self._wait_time_limit:
                        msg = (
                            f"{partner} hasn't responded in "
                            f"{self._wait_time_limit:.0f} seconds, "
                            f"respond with a message to them or your own action."
                        )
                        await self._handle_message_fn("system", msg)
                        wait_time = 0
                        self._wait_time_limit *= 2
                elif not self._awaiting_response:
                    self._wait_time_limit = WAIT_TIME_START
                    wait_time = 0

                # Check for partner disconnection
                if not self._other_agent_in_game(partner):
                    await asyncio.sleep(DISCONNECT_TIMEOUT)
                    if not self._other_agent_in_game(partner):
                        if not self._is_self_prompter_paused():
                            await self._handle_message_fn(
                                "system",
                                f"{partner} disconnected, conversation has ended.",
                            )
                        await self.end_conversation(partner)
                        break

        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Monitor loop error")

    async def _schedule_resume_self_prompter(self) -> None:
        """Resume self-prompter after a delay (matches JS 5s delay)."""
        await asyncio.sleep(5.0)
        if self._is_self_prompter_paused() and not self.in_conversation():
            await self._resume_self_prompter()
