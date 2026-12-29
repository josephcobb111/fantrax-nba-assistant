"""NBA injury report fetcher using ESPN's public NBA injuries JSON endpoint."""

from __future__ import annotations

from typing import Any

import requests

from fantrax_nba_assistant.models import InjuryReport
from fantrax_nba_assistant.normalize import normalize_player_name, normalize_team_abbrev

ESPN_NBA_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"


class InjuryClient:
    """Fetches current league-wide NBA injuries from ESPN's unauthenticated JSON feed."""

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "fantrax-nba-assistant/0.1")

    def get_nba_injuries(self) -> dict[str, InjuryReport]:
        """Return active NBA injuries keyed by normalized player name."""
        resp = self.session.get(ESPN_NBA_INJURIES_URL, timeout=self.timeout)
        resp.raise_for_status()
        return self.parse_espn_injuries(resp.json())

    @staticmethod
    def parse_espn_injuries(payload: dict[str, Any]) -> dict[str, InjuryReport]:
        """Parse ESPN's NBA injuries JSON (handles both `injuries` and `groups` shapes)."""
        reports: dict[str, InjuryReport] = {}

        # ESPN returns team groups under either top-level "injuries" or "groups"
        team_groups = payload.get("injuries") or payload.get("groups") or []
        for group in team_groups:
            if not isinstance(group, dict):
                continue
            group_team = normalize_team_abbrev(
                (group.get("team") or {}).get("abbreviation") or group.get("abbreviation")
            )
            items = group.get("injuries") or []

            for item in items:
                if not isinstance(item, dict):
                    continue
                athlete = item.get("athlete") or {}
                player_name = str(
                    athlete.get("displayName") or athlete.get("fullName") or ""
                ).strip()
                if not player_name:
                    continue

                team_abbrev = (
                    normalize_team_abbrev((athlete.get("team") or {}).get("abbreviation"))
                    or normalize_team_abbrev((item.get("team") or {}).get("abbreviation"))
                    or group_team
                )

                # Injury details may be top-level on `item` or nested under `item["injury"]`
                nested = item.get("injury") if isinstance(item.get("injury"), dict) else {}
                details = item.get("details") or nested.get("details") or {}

                status = str(
                    item.get("status")
                    or details.get("fantasyStatus")
                    or nested.get("type")
                    or "Unknown"
                ).strip()
                comment = str(
                    item.get("shortComment")
                    or nested.get("shortComment")
                    or item.get("longComment")
                    or nested.get("longComment")
                    or ""
                ).strip()
                return_date = details.get("returnDate")
                injury_type = details.get("type")
                updated_at = item.get("date")

                key = normalize_player_name(player_name)
                reports[key] = InjuryReport(
                    player_name=player_name,
                    nba_team=team_abbrev,
                    status=status,
                    comment=comment,
                    return_date=str(return_date) if return_date else None,
                    injury_type=str(injury_type) if injury_type else None,
                    updated_at=str(updated_at) if updated_at else None,
                )

        return reports
