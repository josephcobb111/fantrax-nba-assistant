"""Notification backends: macOS iMessage (AppleScript), Twilio SMS, and Console."""

from __future__ import annotations

import platform
import subprocess
from abc import ABC, abstractmethod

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
    @abstractmethod
    def send(self, message: str) -> None:
        """Deliver a text alert message."""


class ConsoleNotifier(Notifier):
    """Prints alerts to stdout (ideal for dry runs and local testing)."""

    def send(self, message: str) -> None:
        print(message)


class IMessageNotifier(Notifier):
    """Sends an iMessage via macOS Messages.app using osascript."""

    def __init__(self, recipient: str, runner=subprocess.run) -> None:
        if not recipient:
            raise NotificationError(
                "IMESSAGE_RECIPIENT is not set. Provide a phone number (+15551234567) "
                "or Apple ID email in .env."
            )
        self.recipient = recipient
        self._runner = runner

    def send(self, message: str) -> None:
        if platform.system() != "Darwin":
            raise NotificationError(
                "iMessage notifications require macOS. Switch NOTIFY_CHANNEL=twilio or console."
            )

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
        url = (
            f"https://api.twilio.com/2010-04-01/Accounts/"
            f"{self.account_sid}/Messages.json"
        )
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
            raise NotificationError(
                f"Twilio SMS failed (HTTP {resp.status_code}): {resp.text[:250]}"
            )


def build_notifier(config: NotificationConfig, *, dry_run: bool = False) -> Notifier:
    """Instantiate the configured notifier backend."""
    if dry_run or config.channel == "console":
        return ConsoleNotifier()
    if config.channel == "imessage":
        return IMessageNotifier(recipient=config.imessage_recipient)
    if config.channel == "twilio":
        return TwilioSMSNotifier(
            account_sid=config.twilio_account_sid,
            auth_token=config.twilio_auth_token,
            from_number=config.twilio_from_number,
            to_number=config.twilio_to_number,
        )
    raise NotificationError(
        f"Unsupported NOTIFY_CHANNEL '{config.channel}'. Use 'imessage', 'twilio', or 'console'."
    )
