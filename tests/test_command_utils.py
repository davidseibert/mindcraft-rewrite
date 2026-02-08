"""Tests for command_utils — command regex detection and validation."""

from mindcraft_brain.loop.command_utils import (
    command_exists,
    contains_command,
    is_action,
    trunc_command_message,
)
from mindcraft_brain.models.protocol import CommandInfo

SAMPLE_COMMANDS = [
    CommandInfo(name="!goToPlayer", is_action=True),
    CommandInfo(name="!attack", is_action=True),
    CommandInfo(name="!stats", is_action=False),
    CommandInfo(name="!inventory", is_action=False),
    CommandInfo(name="!newAction", is_action=True),
    CommandInfo(name="!stop", is_action=True),
]


class TestContainsCommand:
    def test_simple_command(self):
        assert contains_command("Let me check !stats") == "!stats"

    def test_command_with_args(self):
        assert contains_command('I will !goToPlayer("steve", 10)') == "!goToPlayer"

    def test_command_with_numeric_args(self):
        assert contains_command("!attack(-3.5, true)") == "!attack"

    def test_no_command(self):
        assert contains_command("Hello, how are you?") is None

    def test_command_at_start(self):
        assert contains_command("!stop") == "!stop"

    def test_command_with_no_args_parens(self):
        assert contains_command("Let me !stats and check") == "!stats"

    def test_command_with_string_args(self):
        assert contains_command('!newAction("build a house")') == "!newAction"

    def test_empty_message(self):
        assert contains_command("") is None


class TestTruncCommandMessage:
    def test_truncates_after_command(self):
        msg = "Let me !stats and then do something else"
        assert trunc_command_message(msg) == "Let me !stats"

    def test_truncates_after_command_with_args(self):
        msg = '!goToPlayer("steve", 10) I will go now'
        assert trunc_command_message(msg) == '!goToPlayer("steve", 10)'

    def test_no_command_returns_full(self):
        msg = "Hello world"
        assert trunc_command_message(msg) == "Hello world"

    def test_preserves_prefix_text(self):
        msg = 'Sure, I will go there. !goToPlayer("steve", 10) extra'
        assert trunc_command_message(msg) == 'Sure, I will go there. !goToPlayer("steve", 10)'


class TestCommandExists:
    def test_exists(self):
        assert command_exists("!stats", SAMPLE_COMMANDS) is True

    def test_exists_without_prefix(self):
        assert command_exists("stats", SAMPLE_COMMANDS) is True

    def test_not_exists(self):
        assert command_exists("!fly", SAMPLE_COMMANDS) is False

    def test_empty_list(self):
        assert command_exists("!stats", []) is False


class TestIsAction:
    def test_action(self):
        assert is_action("!goToPlayer", SAMPLE_COMMANDS) is True

    def test_query(self):
        assert is_action("!stats", SAMPLE_COMMANDS) is False

    def test_not_found(self):
        assert is_action("!fly", SAMPLE_COMMANDS) is False

    def test_without_prefix(self):
        assert is_action("attack", SAMPLE_COMMANDS) is True
