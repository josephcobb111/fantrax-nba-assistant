"""Persistent JSON state store for diffing NBA injury statuses without alert spam."""

from __future__ import annotations

import json
from pathlib import Path

from fantrax_nba_assistant.models import InjuryChange, InjuryReport, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name

HEALTHY_STATUS = "Healthy"
_OUT_STATUSES = {"out", "o"}
_DTD_STATUSES = {"day-to-day", "dtd", "questionable", "gtd"}


def _norm_comment(text: str) -> str:
    return " ".join(text.split()).strip().lower()


class InjuryStateStore:
    """Tracks each rostered player's last-seen injury status on disk."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, dict[str, str]]:
        """Load the saved injury state dictionary from disk."""
        if not self.path.exists():
            return {}
        with self.path.open("r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
        return data if isinstance(data, dict) else {}

    def save(self, state: dict[str, dict[str, str]]) -> None:
        """Persist the injury state dictionary to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file_handle:
            json.dump(state, file_handle, indent=2, sort_keys=True)

    def detect_changes(
        self,
        roster: TeamRoster,
        injuries_by_name: dict[str, InjuryReport],
        *,
        alert_on_first_run: bool = False,
        persist: bool = True,
    ) -> list[InjuryChange]:
        """Compare current injuries for `roster` against saved state and return changes."""
        previous_state = self.load()
        is_first_run = len(previous_state) == 0
        next_state: dict[str, dict[str, str]] = {}
        changes: list[InjuryChange] = []

        for entry in roster.entries:
            key = entry.player_id or normalize_player_name(entry.name)
            injury = injuries_by_name.get(normalize_player_name(entry.name))
            current_status = injury.status if injury else HEALTHY_STATUS
            current_comment = injury.comment if injury else ""

            next_state[key] = {
                "name": entry.name,
                "status": current_status,
                "comment": current_comment,
            }

            if is_first_run:
                # On initial seed, alert only on injured ACTIVE starters unless alert_on_first_run
                if injury is not None and (alert_on_first_run or entry.roster_status == RosterStatus.ACTIVE):
                    changes.append(
                        InjuryChange(
                            player_name=entry.name,
                            nba_team=entry.nba_team or injury.nba_team,
                            roster_status=entry.roster_status,
                            previous_status=HEALTHY_STATUS,
                            current_status=current_status,
                            comment=current_comment,
                            return_date=injury.return_date,
                        )
                    )
                continue

            prev = previous_state.get(key)
            prev_status = prev.get("status", HEALTHY_STATUS) if prev else HEALTHY_STATUS
            prev_comment = prev.get("comment", "") if prev else ""
            prev_norm = prev_status.strip().lower()
            curr_norm = current_status.strip().lower()
            if prev_norm != curr_norm:
                # Suppress ESPN's automatic post-game Out -> Day-To-Day tag revert when the blurb text is unchanged
                same_blurb_revert = (
                    prev_norm in _OUT_STATUSES
                    and curr_norm in _DTD_STATUSES
                    and bool(_norm_comment(current_comment))
                    and _norm_comment(current_comment) == _norm_comment(prev_comment)
                )
                if same_blurb_revert:
                    continue
                changes.append(
                    InjuryChange(
                        player_name=entry.name,
                        nba_team=entry.nba_team or (injury.nba_team if injury else ""),
                        roster_status=entry.roster_status,
                        previous_status=prev_status,
                        current_status=current_status,
                        comment=current_comment,
                        return_date=injury.return_date if injury else None,
                    )
                )

        if persist:
            self.save(next_state)

        return changes


def format_injury_alert(team_name: str, changes: list[InjuryChange]) -> str:
    """Format injury status changes with full injury details and readable spacing."""
    blocks = [f"NBA Injury Update ({team_name}):"]
    for change in changes:
        slot_tag = {
            RosterStatus.ACTIVE: "STARTER",
            RosterStatus.RESERVE: "BENCH",
            RosterStatus.INJURED_RESERVE: "IR",
        }.get(change.roster_status, change.roster_status.value)

        line = f"- [{slot_tag}] {change.player_name} ({change.nba_team}): {change.previous_status} -> {change.current_status}"
        if change.return_date:
            line += f" (est. return {change.return_date})"
        if change.comment:
            line += f"\n  {change.comment}"
        blocks.append(line)
    return "\n\n".join(blocks)


class AuthAlertState:
    """Deduplicates auth-expiry notifications so an expired cookie alerts once until recovered."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def has_alerted(self) -> bool:
        """Return True if an auth-expiry alert was already sent since the last successful run."""
        if not self.path.exists():
            return False
        try:
            with self.path.open("r", encoding="utf-8") as file_handle:
                data = json.load(file_handle)
            return bool(isinstance(data, dict) and data.get("alerted"))
        except (OSError, ValueError):
            return False

    def mark_alerted(self, reason: str) -> None:
        """Record that an auth-expiry alert has been sent."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file_handle:
            json.dump({"alerted": True, "reason": reason}, file_handle, indent=2)

    def clear(self) -> None:
        """Clear the auth-expiry alert flag after a successful Fantrax call."""
        if self.path.exists():
            self.path.unlink()
