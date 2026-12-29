"""Tests for iMessage, SMTP Email, Twilio SMS, and Console notification backends."""

from __future__ import annotations

import smtplib
from unittest.mock import MagicMock, patch

import pytest

from fantrax_nba_assistant.config import NotificationConfig
from fantrax_nba_assistant.notifier import (
    ConsoleNotifier,
    EmailNotifier,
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


def test_email_notifier_starttls_sends_message_and_defaults_to_self():
    fake_server = MagicMock()
    fake_factory = MagicMock()
    fake_factory.return_value.__enter__.return_value = fake_server

    notifier = EmailNotifier(
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        username="user@gmail.com",
        password="app-password",
        smtp_factory=fake_factory,
    )
    notifier.send("Fantrax NBA Injury Alert (1 update)\n- Anthony Edwards (MIN): OUT")

    fake_factory.assert_called_once_with("smtp.gmail.com", 587, timeout=20)
    fake_server.starttls.assert_called_once()
    fake_server.login.assert_called_once_with("user@gmail.com", "app-password")
    fake_server.send_message.assert_called_once()

    sent_msg = fake_server.send_message.call_args[0][0]
    assert sent_msg["Subject"] == "[Fantrax NBA] Fantrax NBA Injury Alert (1 update)"
    assert sent_msg["From"] == "user@gmail.com"
    assert sent_msg["To"] == "user@gmail.com"
    assert "Anthony Edwards" in sent_msg.get_content()


def test_email_notifier_ssl_port_465_and_auth_error():
    fake_server = MagicMock()
    fake_ssl_factory = MagicMock()
    fake_ssl_factory.return_value.__enter__.return_value = fake_server

    notifier = EmailNotifier(
        smtp_host="smtp.gmail.com",
        smtp_port=465,
        username="user@gmail.com",
        password="app-password",
        recipients="a@example.com, b@example.com",
        smtp_ssl_factory=fake_ssl_factory,
    )
    notifier.send("Lineup clear")
    fake_ssl_factory.assert_called_once()
    sent_msg = fake_server.send_message.call_args[0][0]
    assert sent_msg["To"] == "a@example.com, b@example.com"

    fake_server.login.side_effect = smtplib.SMTPAuthenticationError(535, b"Bad credentials")
    with pytest.raises(NotificationError, match="App Password"):
        notifier.send("Lineup clear")


def test_email_notifier_missing_config_raises():
    with pytest.raises(NotificationError, match="SMTP_PASSWORD"):
        EmailNotifier(smtp_host="smtp.gmail.com", smtp_port=587, username="user@gmail.com", password="")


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


def test_build_notifier_selects_email_and_dry_run_console():
    email_cfg = NotificationConfig(
        channel="email",
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="user@gmail.com",
        smtp_password="secret",
    )
    assert isinstance(build_notifier(email_cfg), EmailNotifier)
    assert isinstance(build_notifier(email_cfg, dry_run=True), ConsoleNotifier)
