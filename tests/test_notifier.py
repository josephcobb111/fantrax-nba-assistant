"""Tests for iMessage, Twilio SMS, and Console notification backends."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from fantrax_nba_assistant.config import NotificationConfig
from fantrax_nba_assistant.notifier import (
    ConsoleNotifier,
    IMessageNotifier,
    NotificationError,
    TwilioSMSNotifier,
    build_notifier,
)


def test_imessage_notifier_invokes_osascript_safely():
    fake_runner = MagicMock()
    fake_runner.return_value = MagicMock(returncode=0, stdout="", stderr="")

    with patch("fantrax_nba_assistant.notifier.platform.system", return_value="Darwin"):
        notifier = IMessageNotifier("+15551234567", runner=fake_runner)
        notifier.send('Bench alert: start "Maxey" tonight!')

    args = fake_runner.call_args[0][0]
    assert args[0] == "osascript"
    assert args[-3:] == ["--", "+15551234567", 'Bench alert: start "Maxey" tonight!']


def test_imessage_notifier_raises_on_error():
    fake_runner = MagicMock()
    fake_runner.return_value = MagicMock(returncode=1, stdout="", stderr="Not authorized")

    with patch("fantrax_nba_assistant.notifier.platform.system", return_value="Darwin"):
        notifier = IMessageNotifier("+15551234567", runner=fake_runner)
        with pytest.raises(NotificationError, match="Automation permission"):
            notifier.send("hi")


def test_twilio_notifier_posts_to_rest_api():
    session = MagicMock()
    session.post.return_value = MagicMock(ok=True, status_code=201, text="{}")

    notifier = TwilioSMSNotifier(
        account_sid="AC123",
        auth_token="secret",
        from_number="+15550001111",
        to_number="+15552223333",
        session=session,
    )
    notifier.send("Injury alert!")

    session.post.assert_called_once()
    url = session.post.call_args[0][0]
    kwargs = session.post.call_args[1]
    assert "AC123/Messages.json" in url
    assert kwargs["auth"] == ("AC123", "secret")
    assert kwargs["data"]["Body"] == "Injury alert!"


def test_build_notifier_dry_run_uses_console():
    cfg = NotificationConfig(channel="imessage", imessage_recipient="")
    assert isinstance(build_notifier(cfg, dry_run=True), ConsoleNotifier)
