"""Notification backends: macOS iMessage (AppleScript), SMTP Email, Twilio SMS, and Console."""

from __future__ import annotations

import platform
import smtplib
import ssl
import subprocess
from abc import ABC, abstractmethod
from email.message import EmailMessage
from typing import Any, Callable

import requests

from fantrax_nba_assistant.config import NotificationConfig

IMESSAGE_APPLESCRIPT = """
on run {targetRecipient, messageText}
    tell application "Messages"
        set iMessageService to 1st account whose service type = iMessage
        set targetParticipant to participant targetRecipient of iMessageService
        send messageText to targetParticipant
    end tell
end run
""".strip()


class NotificationError(RuntimeError):
    """Raised when sending a notification fails."""


class Notifier(ABC):
    """Abstract interface for alert notification backends."""

    @abstractmethod
    def send(self, message: str) -> None:
        """Deliver a text alert message."""


class ConsoleNotifier(Notifier):
    """Prints alerts to stdout (ideal for dry runs and local testing)."""

    def send(self, message: str) -> None:
        print(message)


class IMessageNotifier(Notifier):
    """Sends an iMessage via macOS Messages.app using osascript."""

    def __init__(self, recipient: str, runner: Callable[..., Any] = subprocess.run) -> None:
        if not recipient:
            raise NotificationError("IMESSAGE_RECIPIENT is not set. Provide a phone number (+15551234567) or Apple ID email in .env.")
        self.recipient = recipient
        self._runner = runner

    def send(self, message: str) -> None:
        if platform.system() != "Darwin":
            raise NotificationError("iMessage notifications require macOS. Switch NOTIFY_CHANNEL=email, twilio, or console.")

        result = self._runner(
            ["osascript", "-e", IMESSAGE_APPLESCRIPT, "--", self.recipient, message],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            err = (result.stderr or result.stdout or "").strip()
            raise NotificationError(
                f"Failed to send iMessage via Messages.app: {err}. "
                "Make sure Messages is signed in and Terminal has Automation permission "
                "(System Settings -> Privacy & Security -> Automation)."
            )


class EmailNotifier(Notifier):
    """Sends plain-text email alerts over SMTP (supports Gmail App Passwords, STARTTLS, and SSL)."""

    def __init__(
        self,
        *,
        smtp_host: str,
        smtp_port: int,
        username: str,
        password: str,
        sender: str = "",
        recipients: str = "",
        subject_prefix: str = "[Fantrax NBA]",
        timeout: int = 20,
        smtp_factory: Callable[..., Any] = smtplib.SMTP,
        smtp_ssl_factory: Callable[..., Any] = smtplib.SMTP_SSL,
    ) -> None:
        sender_addr = (sender or username).strip()
        recipient_list = [addr.strip() for addr in (recipients or username).split(",") if addr.strip()]
        missing = [
            name
            for name, val in [
                ("SMTP_HOST", smtp_host),
                ("SMTP_USERNAME", username),
                ("SMTP_PASSWORD", password),
                ("EMAIL_TO", recipient_list),
            ]
            if not val
        ]
        if missing:
            raise NotificationError(f"Missing Email/SMTP configuration: {', '.join(missing)}")

        self.smtp_host = smtp_host.strip()
        self.smtp_port = int(smtp_port)
        self.username = username.strip()
        self.password = password
        self.sender = sender_addr
        self.recipients = recipient_list
        self.subject_prefix = subject_prefix.strip()
        self.timeout = timeout
        self._smtp_factory = smtp_factory
        self._smtp_ssl_factory = smtp_ssl_factory

    def _build_subject(self, message: str) -> str:
        first_line = next((line.strip() for line in message.splitlines() if line.strip()), "Notification")
        if len(first_line) > 90:
            first_line = first_line[:87].rstrip() + "..."
        if self.subject_prefix:
            return f"{self.subject_prefix} {first_line}"
        return first_line

    def send(self, message: str) -> None:
        email_msg = EmailMessage()
        email_msg["Subject"] = self._build_subject(message)
        email_msg["From"] = self.sender
        email_msg["To"] = ", ".join(self.recipients)
        email_msg.set_content(message)

        context = ssl.create_default_context()
        try:
            if self.smtp_port == 465:
                with self._smtp_ssl_factory(self.smtp_host, self.smtp_port, timeout=self.timeout, context=context) as server:
                    server.login(self.username, self.password)
                    server.send_message(email_msg)
            else:
                with self._smtp_factory(self.smtp_host, self.smtp_port, timeout=self.timeout) as server:
                    server.ehlo()
                    server.starttls(context=context)
                    server.ehlo()
                    server.login(self.username, self.password)
                    server.send_message(email_msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise NotificationError(
                f"SMTP authentication failed for '{self.username}' on {self.smtp_host}:{self.smtp_port}. "
                "For Gmail, enable 2-Step Verification and use a 16-character App Password."
            ) from exc
        except (smtplib.SMTPException, OSError) as exc:
            raise NotificationError(f"Failed to send email via {self.smtp_host}:{self.smtp_port}: {exc}") from exc


class TwilioSMSNotifier(Notifier):
    """Sends an SMS directly through Twilio's REST API without needing the Twilio SDK."""

    def __init__(
        self,
        account_sid: str,
        auth_token: str,
        from_number: str,
        to_number: str,
        session: requests.Session | None = None,
        timeout: int = 15,
    ) -> None:
        missing = [
            name
            for name, val in [
                ("TWILIO_ACCOUNT_SID", account_sid),
                ("TWILIO_AUTH_TOKEN", auth_token),
                ("TWILIO_FROM_NUMBER", from_number),
                ("TWILIO_TO_NUMBER", to_number),
            ]
            if not val
        ]
        if missing:
            raise NotificationError(f"Missing Twilio configuration: {', '.join(missing)}")

        self.account_sid = account_sid
        self.auth_token = auth_token
        self.from_number = from_number
        self.to_number = to_number
        self.session = session or requests.Session()
        self.timeout = timeout

    def send(self, message: str) -> None:
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.account_sid}/Messages.json"
        try:
            resp = self.session.post(
                url,
                auth=(self.account_sid, self.auth_token),
                data={
                    "From": self.from_number,
                    "To": self.to_number,
                    "Body": message,
                },
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise NotificationError(f"Network error sending Twilio SMS: {exc}") from exc

        if not resp.ok:
            raise NotificationError(f"Twilio SMS failed (HTTP {resp.status_code}): {resp.text[:250]}")


def build_notifier(config: NotificationConfig, *, dry_run: bool = False) -> Notifier:
    """Instantiate the configured notifier backend."""
    if dry_run or config.channel == "console":
        return ConsoleNotifier()
    if config.channel == "imessage":
        return IMessageNotifier(recipient=config.imessage_recipient)
    if config.channel == "email":
        return EmailNotifier(
            smtp_host=config.smtp_host,
            smtp_port=config.smtp_port,
            username=config.smtp_username,
            password=config.smtp_password,
            sender=config.email_from,
            recipients=config.email_to,
            subject_prefix=config.email_subject_prefix,
        )
    if config.channel == "twilio":
        return TwilioSMSNotifier(
            account_sid=config.twilio_account_sid,
            auth_token=config.twilio_auth_token,
            from_number=config.twilio_from_number,
            to_number=config.twilio_to_number,
        )
    raise NotificationError(f"Unsupported NOTIFY_CHANNEL '{config.channel}'. Use 'imessage', 'email', 'twilio', or 'console'.")
