"""Client for Fantrax public/beta REST API (fxea/general) with optional cookie auth."""

from __future__ import annotations

from typing import Any

import requests

from fantrax_nba_assistant.models import PlayerInfo, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import format_display_name, normalize_team_abbrev, parse_positions

FANTRAX_BASE_URL = "https://www.fantrax.com/fxea/general"


class FantraxAPIError(RuntimeError):
    """Raised when Fantrax returns an HTTP or API-level error."""


class FantraxAuthError(FantraxAPIError):
    """Raised when Fantrax requires an API key or logged-in session cookies."""


class FantraxClient:
    """Read-only Fantrax API client for NBA fantasy leagues."""

    def __init__(
        self,
        api_key: str = "",
        cookie: str = "",
        timeout: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("Accept", "application/json")
        self.session.headers.setdefault("User-Agent", "fantrax-nba-assistant/0.1")
        if cookie:
            self.session.headers["Cookie"] = cookie

    def _get(self, endpoint: str, params: dict[str, Any]) -> Any:
        url = f"{FANTRAX_BASE_URL}/{endpoint}"
        request_params = dict(params)
        if self.api_key:
            request_params["apiKey"] = self.api_key

        try:
            if self.api_key:
                resp = self.session.post(url, json=request_params, timeout=self.timeout)
            else:
                resp = self.session.get(url, params=request_params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise FantraxAPIError(f"Network error calling Fantrax {endpoint}: {exc}") from exc

        if resp.status_code in {401, 403}:
            raise FantraxAuthError(
                f"Fantrax denied access (HTTP {resp.status_code}). "
                "Check FANTRAX_API_KEY (from https://www.fantrax.com/developer) or FANTRAX_COOKIE."
            )

        if not resp.ok:
            raise FantraxAPIError(f"Fantrax {endpoint} returned HTTP {resp.status_code}: {resp.text[:250]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            text_preview = resp.text[:200].lower()
            if "login" in text_preview or "sign in" in text_preview:
                raise FantraxAuthError(
                    "Fantrax returned a login page instead of JSON. This league is likely private; set FANTRAX_COOKIE or make it public."
                ) from exc
            raise FantraxAPIError(f"Fantrax {endpoint} returned non-JSON response: {resp.text[:200]}") from exc

        if isinstance(payload, dict):
            raw_error = payload.get("error") or payload.get("pageError") or payload.get("message")
            if raw_error:
                if isinstance(raw_error, dict):
                    error_msg = str(raw_error.get("message") or raw_error.get("title") or raw_error)
                else:
                    error_msg = str(raw_error)
                lower_err = error_msg.lower()
                if any(tok in lower_err for tok in ("api key", "not logged in", "notloggedin", "private", "unauthorized", "permission")):
                    raise FantraxAuthError(f"Fantrax authentication required: {error_msg}")
                raise FantraxAPIError(f"Fantrax API error: {error_msg}")

        return payload

    def get_nba_players(self) -> dict[str, PlayerInfo]:
        """Fetch master NBA player directory keyed by Fantrax player ID."""
        payload = self._get("getPlayerIds", {"sport": "NBA"})
        raw_players = payload.get("players", payload) if isinstance(payload, dict) else {}
        players: dict[str, PlayerInfo] = {}

        if isinstance(raw_players, dict):
            for key, item in raw_players.items():
                if not isinstance(item, dict):
                    continue
                fantrax_id = str(item.get("fantraxId") or key)
                raw_name = str(item.get("name") or "")
                players[fantrax_id] = PlayerInfo(
                    fantrax_id=fantrax_id,
                    name=format_display_name(raw_name),
                    team=normalize_team_abbrev(item.get("team")),
                    positions=parse_positions(item.get("position")),
                    rotowire_id=_safe_int(item.get("rotowireId")),
                    stats_inc_id=_safe_int(item.get("statsIncId")),
                )

        return players

    def get_league_info(self, league_id: str) -> dict[str, Any]:
        """Fetch league configuration, team metadata, and schedules."""
        payload = self._get("getLeagueInfo", {"leagueId": league_id})
        return payload if isinstance(payload, dict) else {}

    def get_team_rosters(
        self,
        league_id: str,
        period: int | None = None,
        players_by_id: dict[str, PlayerInfo] | None = None,
    ) -> dict[str, TeamRoster]:
        """Fetch rosters for all teams in the league, enriched with player names and teams."""
        params: dict[str, Any] = {"leagueId": league_id}
        if period is not None:
            params["period"] = period

        payload = self._get("getTeamRosters", params)
        if players_by_id is None:
            players_by_id = self.get_nba_players()

        resolved_period = _safe_int(payload.get("period") or payload.get("periodNumber"))
        raw_rosters = payload.get("rosters") or {}
        team_rosters: dict[str, TeamRoster] = {}

        for team_id, team_data in raw_rosters.items():
            if not isinstance(team_data, dict):
                continue
            team_name = str(team_data.get("teamName") or (team_data.get("team") or {}).get("name") or team_id)
            raw_items = team_data.get("rosterItems") or team_data.get("rosterRows") or []
            entries: list[RosterEntry] = []

            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("id") or item.get("playerId") or "")
                info = players_by_id.get(pid)
                name = format_display_name(str(item["name"])) if item.get("name") else (info.name if info else f"Unknown ({pid})")
                nba_team = normalize_team_abbrev(item.get("team")) if item.get("team") else (info.team if info else "")
                slot_pos = str(item.get("position") or item.get("slotId") or "").strip().upper()
                eligible = info.positions if (info and info.positions) else parse_positions(slot_pos)
                status = RosterStatus.from_raw(item.get("status"))
                salary = _safe_float(item.get("salary"))

                entries.append(
                    RosterEntry(
                        player_id=pid,
                        name=name,
                        nba_team=nba_team,
                        slot_position=slot_pos,
                        eligible_positions=eligible,
                        roster_status=status,
                        salary=salary,
                    )
                )

            team_rosters[str(team_id)] = TeamRoster(
                team_id=str(team_id),
                team_name=team_name,
                period=resolved_period,
                entries=entries,
            )

        return team_rosters

    def find_team_roster(
        self,
        league_id: str,
        team_id: str = "",
        team_name: str = "",
        period: int | None = None,
    ) -> TeamRoster:
        """Locate a single team's roster by exact team_id or case-insensitive team_name match."""
        rosters = self.get_team_rosters(league_id=league_id, period=period)
        if not rosters:
            raise FantraxAPIError(f"No rosters returned for league '{league_id}'.")

        if team_id:
            if team_id in rosters:
                return rosters[team_id]
            available = ", ".join(f"{r.team_name} ({r.team_id})" for r in rosters.values())
            raise FantraxAPIError(f"Team ID '{team_id}' not found in league '{league_id}'. Available: {available}")

        if team_name:
            needle = team_name.strip().lower()
            matches = [r for r in rosters.values() if needle in r.team_name.lower()]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                names = ", ".join(f"{r.team_name} ({r.team_id})" for r in matches)
                raise FantraxAPIError(f"Team name '{team_name}' matched multiple teams: {names}. " "Set FANTRAX_TEAM_ID instead.")
            available = ", ".join(f"{r.team_name} ({r.team_id})" for r in rosters.values())
            raise FantraxAPIError(f"Team name '{team_name}' not found. Available teams: {available}")

        available = ", ".join(f"{r.team_name} ({r.team_id})" for r in rosters.values())
        raise FantraxAPIError(f"Neither FANTRAX_TEAM_ID nor FANTRAX_TEAM_NAME is set. Available teams: {available}")


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
