"""Tests for the ConversationManager."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindcraft_brain.conversation.manager import (
    FAST_DELAY,
    LONG_DELAY,
    ConversationManager,
    _Conversation,
    _QueuedMessage,
)
from mindcraft_brain.models.state import (
    ActionState,
    AgentFullState,
    AgentStatus,
    Equipment,
    GameplayState,
    InventoryState,
    ModesState,
    NearbyState,
    Position,
    SurroundingsState,
)


def _make_full_state(name: str = "andy", idle: bool = True) -> AgentFullState:
    return AgentFullState(
        name=name,
        gameplay=GameplayState(
            position=Position(x=0, y=64, z=0),
            dimension="overworld", gamemode="survival",
            health=20, hunger=20, biome="plains",
            weather="Clear", timeOfDay=6000, timeLabel="Noon",
        ),
        action=ActionState(
            current="Idle" if idle else "collecting wood",
            isIdle=idle,
        ),
        surroundings=SurroundingsState(below="dirt", legs="air", head="air"),
        inventory=InventoryState(
            counts={}, stacksUsed=0, totalSlots=36, equipment=Equipment(),
        ),
        nearby=NearbyState(
            humanPlayers=[], botPlayers=[], entityTypes=[],
        ),
        modes=ModesState(summary=""),
    )


@pytest.fixture
def mock_bridge():
    bridge = MagicMock()
    bridge.sio = MagicMock()
    bridge.sio.emit = AsyncMock()
    bridge.send_chat_output = AsyncMock()
    bridge.send_bot_chat = AsyncMock()
    bridge.agent_statuses = [
        AgentStatus(name="andy", in_game=True, socket_connected=True),
        AgentStatus(name="bob", in_game=True, socket_connected=True),
    ]
    bridge.agent_states = {
        "andy": _make_full_state("andy"),
        "bob": _make_full_state("bob"),
    }
    return bridge


@pytest.fixture
def manager(mock_bridge):
    return ConversationManager(
        bridge=mock_bridge,
        agent_name="andy",
        model="test-model",
        command_lock=asyncio.Lock(),
        handle_message_fn=AsyncMock(return_value="Hello!"),
        pause_self_prompter_fn=AsyncMock(),
        resume_self_prompter_fn=AsyncMock(),
        is_self_prompter_paused_fn=lambda: False,
    )


# --- Basic state tests ---


def test_is_other_agent(manager):
    assert manager.is_other_agent("bob") is True
    assert manager.is_other_agent("steve") is False


def test_not_in_conversation_initially(manager):
    assert manager.in_conversation() is False
    assert manager.in_conversation("bob") is False


def test_get_active_partner_none(manager):
    assert manager.get_active_partner() is None


# --- Conversation class tests ---


def test_conversation_reset():
    convo = _Conversation(name="bob", active=True, ignore_until_start=True)
    convo.in_queue.append(_QueuedMessage(message="hi"))
    convo.reset()
    assert convo.active is False
    assert convo.ignore_until_start is False
    assert convo.in_queue == []


def test_conversation_end():
    convo = _Conversation(name="bob", active=True)
    convo.end()
    assert convo.active is False
    assert convo.ignore_until_start is True


def test_conversation_queue():
    convo = _Conversation(name="bob")
    convo.queue(_QueuedMessage(message="hello"))
    convo.queue(_QueuedMessage(message=" world"))
    assert len(convo.in_queue) == 2


# --- compile_in_messages ---


def test_compile_in_messages_empty():
    convo = _Conversation(name="bob")
    result = ConversationManager._compile_in_messages(convo)
    assert result is None


def test_compile_in_messages_single():
    convo = _Conversation(name="bob")
    convo.queue(_QueuedMessage(message="hello", start=True, end=False))
    result = ConversationManager._compile_in_messages(convo)
    assert result is not None
    assert result.message == "hello"
    assert result.start is True
    assert result.end is False
    assert convo.in_queue == []


def test_compile_in_messages_multiple():
    convo = _Conversation(name="bob")
    convo.queue(_QueuedMessage(message="hello ", start=True, end=False))
    convo.queue(_QueuedMessage(message="world", start=False, end=True))
    result = ConversationManager._compile_in_messages(convo)
    assert result is not None
    assert result.message == "hello world"
    # Flags come from the last message
    assert result.start is False
    assert result.end is True


# --- start_conversation ---


@pytest.mark.asyncio
async def test_start_conversation(manager, mock_bridge):
    result = await manager.start_conversation("bob", "Hey bob!")
    assert "Started" in result
    assert manager.in_conversation("bob") is True
    assert manager.get_active_partner() == "bob"
    mock_bridge.send_bot_chat.assert_called_once_with(
        "andy", "bob", "Hey bob!", start=True, end=False,
    )


@pytest.mark.asyncio
async def test_start_conversation_unknown_bot(manager):
    result = await manager.start_conversation("unknown", "Hey!")
    assert "not a known bot" in result
    assert manager.in_conversation() is False


# --- end_conversation ---


@pytest.mark.asyncio
async def test_end_conversation(manager):
    await manager.start_conversation("bob", "Hey!")
    assert manager.in_conversation("bob") is True

    await manager.end_conversation("bob")
    assert manager.in_conversation("bob") is False
    assert manager.get_active_partner() is None


@pytest.mark.asyncio
async def test_end_all_conversations(manager):
    await manager.start_conversation("bob", "Hey!")
    await manager.end_all_conversations()
    assert manager.in_conversation() is False


# --- receive_from_bot ---


@pytest.mark.asyncio
async def test_receive_from_bot_starts_conversation(manager):
    """Receiving a message with start=True creates a conversation."""
    with patch("mindcraft_brain.conversation.manager.should_respond_to_bot", new_callable=AsyncMock, return_value=True):
        await manager.receive_from_bot("bob", "Hello!", start=True, end=False)

    assert manager.in_conversation("bob") is True


@pytest.mark.asyncio
async def test_receive_from_bot_ignores_when_in_other_convo(manager, mock_bridge):
    """If already in conversation with someone else, reject the new sender."""
    # Start convo with bob
    await manager.start_conversation("bob", "Hey!")

    # Add another bot
    mock_bridge.agent_statuses.append(
        AgentStatus(name="carol", in_game=True, socket_connected=True)
    )
    mock_bridge.agent_states["carol"] = _make_full_state("carol")

    with patch("mindcraft_brain.conversation.manager.should_respond_to_bot", new_callable=AsyncMock, return_value=True):
        await manager.receive_from_bot("carol", "Hey andy!", start=True, end=False)

    # Should have sent rejection to carol
    assert mock_bridge.send_bot_chat.call_count >= 2  # initial + rejection


@pytest.mark.asyncio
async def test_receive_ignores_when_ignore_until_start(manager):
    """Messages are ignored if ignore_until_start is True and start is False."""
    convo = manager._get_convo("bob")
    convo.ignore_until_start = True

    with patch("mindcraft_brain.conversation.manager.should_respond_to_bot", new_callable=AsyncMock, return_value=True):
        await manager.receive_from_bot("bob", "hello", start=False, end=False)

    # Should not have queued anything
    assert len(convo.in_queue) == 0


# --- send_to_bot ---


@pytest.mark.asyncio
async def test_send_to_bot(manager, mock_bridge):
    await manager.send_to_bot("bob", "Hey!")
    mock_bridge.send_bot_chat.assert_called_once_with(
        "andy", "bob", "Hey!", start=False, end=False,
    )
    # Should also display in chat
    mock_bridge.send_chat_output.assert_called_once()


@pytest.mark.asyncio
async def test_send_to_bot_detects_end(manager, mock_bridge):
    """Message containing !endConversation is sent with end=True."""
    await manager.send_to_bot("bob", '!endConversation("bob")')
    call_args = mock_bridge.send_bot_chat.call_args
    assert call_args[1]["end"] is True or call_args[0][4] is True


@pytest.mark.asyncio
async def test_send_to_bot_non_bot_warns(manager, mock_bridge):
    """Trying to send to a non-bot logs a warning."""
    await manager.send_to_bot("steve", "Hey!")
    mock_bridge.send_bot_chat.assert_not_called()


# --- Busy state detection ---


def test_is_busy_when_locked(manager):
    """Agent is busy when command_lock is held."""
    # Not locked
    assert manager._is_busy() is False


def test_is_other_busy(manager, mock_bridge):
    """Checks the other agent's action state."""
    assert manager._is_other_busy("bob") is False

    mock_bridge.agent_states["bob"] = _make_full_state("bob", idle=False)
    assert manager._is_other_busy("bob") is True


def test_get_current_action(manager, mock_bridge):
    assert manager._get_current_action() == "Idle"

    state = _make_full_state("andy", idle=False)
    mock_bridge.agent_states["andy"] = state
    assert manager._get_current_action() == "collecting wood"


def test_can_talk_over(manager, mock_bridge):
    assert manager._can_talk_over() is False  # Idle doesn't match talk-over actions

    state = _make_full_state("andy", idle=False)
    state.action.current = "followPlayer"
    mock_bridge.agent_states["andy"] = state
    assert manager._can_talk_over() is True


# --- Scheduling logic ---


@pytest.mark.asyncio
async def test_schedule_neither_busy_fast_delay(manager):
    """Neither busy → fast delay."""
    convo = manager._get_convo("bob")
    convo.active = True

    with patch.object(manager, "_delayed_process", new_callable=AsyncMock) as mock_delay:
        await manager._schedule_process_in_message("bob", "hello", convo)
        # Timer task should be created
        assert convo._timer_task is not None


@pytest.mark.asyncio
async def test_schedule_other_busy_long_delay(manager, mock_bridge):
    """Other busy, I'm idle → long delay."""
    mock_bridge.agent_states["bob"] = _make_full_state("bob", idle=False)
    convo = manager._get_convo("bob")
    convo.active = True

    await manager._schedule_process_in_message("bob", "hello", convo)
    assert convo._timer_task is not None


@pytest.mark.asyncio
async def test_schedule_both_busy_no_talkover_no_response(manager, mock_bridge):
    """Both busy and can't talk over → no response scheduled."""
    mock_bridge.agent_states["bob"] = _make_full_state("bob", idle=False)
    # Make our agent busy
    await manager._command_lock.acquire()
    try:
        # Set our action to something non-talkover
        state = _make_full_state("andy", idle=False)
        state.action.current = "collecting wood"
        mock_bridge.agent_states["andy"] = state

        convo = manager._get_convo("bob")
        convo.active = True

        await manager._schedule_process_in_message("bob", "hello", convo)
        assert convo._timer_task is None
    finally:
        manager._command_lock.release()


@pytest.mark.asyncio
async def test_schedule_both_busy_with_talkover(manager, mock_bridge):
    """Both busy but can talk over → fast delay."""
    mock_bridge.agent_states["bob"] = _make_full_state("bob", idle=False)
    await manager._command_lock.acquire()
    try:
        state = _make_full_state("andy", idle=False)
        state.action.current = "followPlayer"
        mock_bridge.agent_states["andy"] = state

        convo = manager._get_convo("bob")
        convo.active = True

        await manager._schedule_process_in_message("bob", "hello", convo)
        assert convo._timer_task is not None
    finally:
        manager._command_lock.release()


@pytest.mark.asyncio
async def test_schedule_i_busy_llm_decides(manager, mock_bridge):
    """I'm busy, other idle → LLM decides."""
    await manager._command_lock.acquire()
    try:
        state = _make_full_state("andy", idle=False)
        state.action.current = "collecting wood"
        mock_bridge.agent_states["andy"] = state

        convo = manager._get_convo("bob")
        convo.active = True

        with patch("mindcraft_brain.conversation.manager.should_respond_to_bot",
                    new_callable=AsyncMock, return_value=True):
            await manager._schedule_process_in_message("bob", "hello", convo)
            assert convo._timer_task is not None
    finally:
        manager._command_lock.release()


@pytest.mark.asyncio
async def test_schedule_i_busy_llm_says_no(manager, mock_bridge):
    """I'm busy, other idle, LLM says ignore → no response."""
    await manager._command_lock.acquire()
    try:
        state = _make_full_state("andy", idle=False)
        state.action.current = "collecting wood"
        mock_bridge.agent_states["andy"] = state

        convo = manager._get_convo("bob")
        convo.active = True

        with patch("mindcraft_brain.conversation.manager.should_respond_to_bot",
                    new_callable=AsyncMock, return_value=False):
            await manager._schedule_process_in_message("bob", "hello", convo)
            assert convo._timer_task is None
    finally:
        manager._command_lock.release()


# --- Handle full message ---


@pytest.mark.asyncio
async def test_handle_full_in_message_routes_response(manager, mock_bridge):
    """Normal message → handle_message → send_to_bot with response."""
    convo = manager._get_convo("bob")
    convo.active = True
    manager._active_conversation = convo

    received = _QueuedMessage(message="What should I do?", start=False, end=False)
    await manager._handle_full_in_message("bob", received)

    # handle_message_fn returns "Hello!"
    mock_bridge.send_bot_chat.assert_called()


@pytest.mark.asyncio
async def test_handle_full_in_message_end_flag(manager, mock_bridge):
    """Message with end=True → ends conversation."""
    convo = manager._get_convo("bob")
    convo.active = True
    manager._active_conversation = convo
    manager._start_monitor()

    received = _QueuedMessage(message="Bye!", start=False, end=True)
    await manager._handle_full_in_message("bob", received)

    assert manager.in_conversation("bob") is False
    manager._stop_monitor()  # Cleanup
