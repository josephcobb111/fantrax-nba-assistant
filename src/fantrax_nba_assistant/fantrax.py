"""Client for Fantrax API supporting both developer API keys (fxea) and web cookies (fxpa)."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

import requests

from fantrax_nba_assistant.config import SCORING_KEY_ALIASES
from fantrax_nba_assistant.models import PlayerInfo, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import format_display_name, normalize_team_abbrev, parse_positions

FANTRAX_BASE_URL = "https://www.fantrax.com/fxea/general"
FANTRAX_FXPA_URL = "https://www.fantrax.com/fxpa/req"

_DEFAULT_STATUS_ID_MAP: dict[str, RosterStatus] = {
    "1": RosterStatus.ACTIVE,
    "2": RosterStatus.RESERVE,
    "3": RosterStatus.INJURED_RESERVE,
    "4": RosterStatus.MINORS,
}

_FXPA_INJURY_ICON_MAP: dict[str, str] = {
    "30": "Out",
    "2": "IR",
    "6": "Suspended",
    "1": "Day-To-Day",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PERIOD_LABEL_RE = re.compile(r"^\s*(\d+)\s*\((.+)\)\s*$")


class FantraxAPIError(RuntimeError):
    """Raised when Fantrax returns an HTTP or API-level error."""


class FantraxAuthError(FantraxAPIError):
    """Raised when Fantrax requires an API key or logged-in session cookies."""


class FantraxClient:
    """Read-only Fantrax API client for NBA fantasy leagues.

    Uses the official ``fxea/general`` API when ``api_key`` is configured, and
    automatically falls back to Fantrax's web-app ``fxpa/req`` endpoint (using
    ``cookie`` for private leagues) when no developer API key is provided.
    """

    def __init__(
        self,
        api_key: str = "",
        cookie: str = "",
        timeout: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.cookie = cookie.strip()
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("Accept", "application/json")
        self.session.headers.setdefault("User-Agent", "fantrax-nba-assistant/0.1")
        if self.cookie:
            self.session.headers["Cookie"] = self.cookie

    @property
    def uses_web_api(self) -> bool:
        """Return True when using Fantrax's internal fxpa/req endpoint instead of an API key."""
        return not bool(self.api_key)

    # ------------------------------------------------------------------
    # Official Developer API (fxea/general)
    # ------------------------------------------------------------------

    def _get(self, endpoint: str, params: dict[str, Any]) -> Any:
        url = f"{FANTRAX_BASE_URL}/{endpoint}"
        request_params = dict(params)
        if self.api_key:
            request_params["apiKey"] = self.api_key

        try:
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

    # ------------------------------------------------------------------
    # Web App RPC API (fxpa/req) — no developer API key required
    # ------------------------------------------------------------------

    def _fxpa_request(self, league_id: str, methods: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Send one or more RPC method calls to Fantrax's /fxpa/req endpoint."""
        msgs = []
        for method_spec in methods:
            data: dict[str, Any] = {"leagueId": league_id}
            for key, val in (method_spec.get("data") or {}).items():
                if val is not None:
                    data[key] = str(val) if not isinstance(val, bool) else val
            msgs.append({"method": method_spec["method"], "data": data})

        try:
            resp = self.session.post(
                FANTRAX_FXPA_URL,
                params={"leagueId": league_id},
                json={"msgs": msgs},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise FantraxAPIError(f"Network error calling Fantrax fxpa/req: {exc}") from exc

        if resp.status_code in {401, 403}:
            raise FantraxAuthError(f"Fantrax denied access (HTTP {resp.status_code}). Refresh FANTRAX_COOKIE in .env.")
        if not resp.ok:
            raise FantraxAPIError(f"Fantrax fxpa/req returned HTTP {resp.status_code}: {resp.text[:250]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise FantraxAPIError(f"Fantrax fxpa/req returned non-JSON response: {resp.text[:200]}") from exc

        if isinstance(payload, dict) and payload.get("pageError"):
            self._raise_fxpa_page_error(payload["pageError"])

        responses = payload.get("responses") if isinstance(payload, dict) else None
        if not isinstance(responses, list) or len(responses) < len(methods):
            raise FantraxAPIError(f"Unexpected Fantrax fxpa/req response shape: {str(payload)[:250]}")

        results: list[dict[str, Any]] = []
        for item in responses:
            if isinstance(item, dict) and item.get("pageError"):
                self._raise_fxpa_page_error(item["pageError"])
            data_obj = item.get("data") if isinstance(item, dict) else None
            results.append(data_obj if isinstance(data_obj, dict) else {})
        return results

    @staticmethod
    def _raise_fxpa_page_error(page_error: Any) -> None:
        if isinstance(page_error, dict):
            code = str(page_error.get("code") or "").upper()
            title = str(page_error.get("title") or page_error.get("message") or code or page_error)
            if code in {"WARNING_NOT_LOGGED_IN", "NOT_LOGGED_IN"}:
                raise FantraxAuthError(
                    "Fantrax reports WARNING_NOT_LOGGED_IN: this league is private. "
                    "Set FANTRAX_COOKIE in .env from a logged-in fantrax.com browser session."
                )
            if code == "NOT_MEMBER_OF_LEAGUE":
                raise FantraxAuthError("Fantrax reports NOT_MEMBER_OF_LEAGUE: the logged-in FANTRAX_COOKIE account is not in this league.")
            raise FantraxAPIError(f"Fantrax fxpa/req error ({code}): {title}")
        raise FantraxAPIError(f"Fantrax fxpa/req error: {page_error}")

    # ------------------------------------------------------------------
    # High-level League & Roster Operations
    # ------------------------------------------------------------------

    def get_nba_players(self) -> dict[str, PlayerInfo]:
        """Fetch master NBA player directory keyed by Fantrax player ID (fxea API)."""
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
        if self.uses_web_api:
            return self._fxpa_request(league_id, [{"method": "getFantasyLeagueInfo"}])[0]
        payload = self._get("getLeagueInfo", {"leagueId": league_id})
        return payload if isinstance(payload, dict) else {}

    def get_league_scoring_weights(self, league_id: str) -> dict[str, float]:
        """Extract official points-league scoring weights from fxea getLeagueInfo."""
        if self.uses_web_api:
            return {}
        info = self.get_league_info(league_id)
        return parse_fxea_scoring_weights(info)

    def get_standings(self, league_id: str) -> list[dict[str, Any]]:
        """Fetch current league standings (W-L-T, rank, points for, games back) via fxea API."""
        if self.uses_web_api:
            raise FantraxAPIError("League standings require FANTRAX_API_KEY (official developer API).")
        payload = self._get("getStandings", {"leagueId": league_id})
        if not isinstance(payload, list):
            return []
        cleaned: list[dict[str, Any]] = []
        for row in payload:
            if not isinstance(row, dict):
                continue
            item = dict(row)
            if "teamName" in item and isinstance(item["teamName"], str):
                item["teamName"] = _fix_mojibake(item["teamName"])
            cleaned.append(item)
        return cleaned

    def get_claim_history(self, league_id: str, max_pages: int = 10) -> list[dict[str, Any]]:
        """Fetch executed waiver/FA claim transactions via Fantrax's fxpa/req endpoint.

        Requires a valid browser session cookie (`self.cookie`).
        """
        if not self.cookie:
            raise FantraxAuthError("Transaction history requires FANTRAX_COOKIE in .env.")

        claims: list[dict[str, Any]] = []
        page = 1
        while page <= max_pages:
            resp = self._fxpa_request(
                league_id,
                [
                    {
                        "method": "getTransactionDetailsHistory",
                        "data": {
                            "view": "CLAIM_DROP",
                            "maxResultsPerPage": "500",
                            "page": str(page),
                        },
                    }
                ],
            )[0]
            rows = (resp.get("table") or {}).get("rows") or []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                if row.get("deleted") or not row.get("executed"):
                    continue
                tx_type = str(row.get("transactionType") or "").strip().upper()
                if tx_type != "CLAIM":
                    continue

                team_id = ""
                team_name = ""
                date_str = ""
                roster_period: int | None = None
                for cell in row.get("cells") or []:
                    if not isinstance(cell, dict):
                        continue
                    key = str(cell.get("key") or "").lower()
                    if key == "team":
                        team_id = str(cell.get("teamId") or "").strip()
                        team_name = str(cell.get("content") or "").strip()
                    elif key == "date":
                        date_str = str(cell.get("content") or "").strip()
                    elif key == "week":
                        roster_period = _safe_int(cell.get("content"))

                scorer = row.get("scorer") or {}
                player_name = str(scorer.get("name") or scorer.get("shortName") or "").strip()
                claims.append(
                    {
                        "team_id": team_id,
                        "team_name": team_name,
                        "player_name": player_name,
                        "claim_type": str(row.get("claimType") or "").strip(),
                        "date": date_str,
                        "roster_period": roster_period,
                    }
                )

            pag = resp.get("paginatedResultSet") or {}
            total_pages = _safe_int(pag.get("totalNumPages")) or 1
            if page >= total_pages:
                break
            page += 1

        return claims

    def get_available_roster_trends(self, league_id: str, max_results: int = 200) -> dict[str, dict[str, Any]]:
        """Fetch Fantrax %Ros and +/- %Ros trend for available free agents via fxpa/req.

        Batches two `getPlayerStats` queries (sorted by +/- %Ros and by %Ros) in a single
        RPC call to capture both surging sleepers and widely-rostered available players.
        Requires a valid browser session cookie (`self.cookie`).
        """
        if not self.cookie:
            raise FantraxAuthError("Fantrax roster-percentage trends require FANTRAX_COOKIE in .env.")

        from fantrax_nba_assistant.normalize import normalize_player_name

        responses = self._fxpa_request(
            league_id,
            [
                {
                    "method": "getPlayerStats",
                    "data": {
                        "statusOrTeamFilter": "ALL_AVAILABLE",
                        "sortType": "OVERVIEW_PLUS_MINUS_PERCENT_OWNED_2",
                        "maxResultsPerPage": str(max_results),
                        "view": "STATS",
                    },
                },
                {
                    "method": "getPlayerStats",
                    "data": {
                        "statusOrTeamFilter": "ALL_AVAILABLE",
                        "sortType": "OVERVIEW_PERCENT_OWNED_2",
                        "maxResultsPerPage": str(max_results),
                        "view": "STATS",
                    },
                },
            ],
        )

        trends: dict[str, dict[str, Any]] = {}
        for resp in responses:
            header_cells = (resp.get("tableHeader") or {}).get("cells") or []
            ros_idx: int | None = None
            pm_idx: int | None = None
            fppg_idx: int | None = None
            for idx, hc in enumerate(header_cells):
                if not isinstance(hc, dict):
                    continue
                sort_key = str(hc.get("sortKey") or "").upper()
                short = str(hc.get("shortName") or "").upper()
                if sort_key == "OVERVIEW_PERCENT_OWNED_2" or short == "ROS":
                    ros_idx = idx
                elif sort_key == "OVERVIEW_PLUS_MINUS_PERCENT_OWNED_2" or short == "+/-":
                    pm_idx = idx
                elif sort_key == "FPTS_PER_GAME" or short == "FP/G":
                    fppg_idx = idx

            for row in resp.get("statsTable") or []:
                if not isinstance(row, dict):
                    continue
                scorer = row.get("scorer") or {}
                raw_name = str(scorer.get("name") or scorer.get("shortName") or "").strip()
                if not raw_name:
                    continue
                key = normalize_player_name(raw_name)
                if not key or key in trends:
                    continue

                cells = row.get("cells") or []
                ros_val = _parse_percent_cell(cells[ros_idx]) if (ros_idx is not None and ros_idx < len(cells)) else None
                pm_val = _parse_percent_cell(cells[pm_idx]) if (pm_idx is not None and pm_idx < len(cells)) else None
                fppg_val = (
                    _safe_float(str((cells[fppg_idx] or {}).get("content") or "").replace(",", "").strip())
                    if (fppg_idx is not None and fppg_idx < len(cells) and isinstance(cells[fppg_idx], dict))
                    else None
                )
                trends[key] = {
                    "name": raw_name,
                    "nba_team": normalize_team_abbrev(scorer.get("teamShortName") or scorer.get("teamName")),
                    "positions": parse_positions(scorer.get("posShortNames")),
                    "roster_pct": ros_val,
                    "roster_pct_change": pm_val,
                    "fantrax_fppg": fppg_val,
                }

        return trends

    def get_team_claim_budget(self, league_id: str, team_id: str) -> dict[str, Any]:
        """Fetch weekly claims remaining and pending waiver/FA transactions via fxpa/req.

        Batches `getTeamRosterInfo` (which exposes `Claims Remaining (Week)`) and
        `getPendingTransactions` in a single RPC request. Requires `self.cookie`.
        """
        if not self.cookie:
            raise FantraxAuthError("Weekly claim budget and pending claims require FANTRAX_COOKIE in .env.")

        responses = self._fxpa_request(
            league_id,
            [
                {"method": "getTeamRosterInfo", "data": {"teamId": team_id}},
                {"method": "getPendingTransactions", "data": {"teamId": team_id}},
            ],
        )
        roster_resp = responses[0] if len(responses) > 0 and isinstance(responses[0], dict) else {}
        pending_resp = responses[1] if len(responses) > 1 and isinstance(responses[1], dict) else {}
        return parse_fxpa_claim_budget(roster_resp, pending_resp)

    def list_teams(self, league_id: str) -> list[tuple[str, str]]:
        """Return a list of (team_id, team_name) tuples for all teams in the league."""
        if self.uses_web_api:
            roster_info = self._fxpa_request(
                league_id,
                [{"method": "getTeamRosterInfo", "data": {"view": "STATS"}}],
            )[0]
            return _extract_fxpa_teams(roster_info)

        rosters = self.get_team_rosters(league_id=league_id)
        return [(team.team_id, team.team_name) for team in rosters.values()]

    def get_team_rosters(
        self,
        league_id: str,
        period: int | None = None,
        players_by_id: dict[str, PlayerInfo] | None = None,
        league_info: dict[str, Any] | None = None,
    ) -> dict[str, TeamRoster]:
        """Fetch rosters for all teams in the league."""
        if self.uses_web_api:
            teams = self.list_teams(league_id)
            return {
                tid: self.get_team_roster_fxpa(league_id=league_id, team_id=tid, team_name=tname, period=period) for tid, tname in teams
            }

        params: dict[str, Any] = {"leagueId": league_id}
        if period is not None:
            params["period"] = period

        payload = self._get("getTeamRosters", params)
        if players_by_id is None:
            players_by_id = self.get_nba_players()

        resolved_period = _safe_int(payload.get("period") or payload.get("periodNumber")) or period
        period_dates = _parse_fxea_period_dates(league_info) if league_info else {}
        period_date = period_dates.get(resolved_period) if resolved_period is not None else None
        period_label = f"{period_date.strftime('%a %b')} {period_date.day}" if period_date is not None else ""
        player_info_map = (league_info.get("playerInfo") or {}) if isinstance(league_info, dict) else {}
        pos_constraints = ((league_info.get("rosterInfo") or {}).get("positionConstraints") or {}) if isinstance(league_info, dict) else {}

        raw_rosters = payload.get("rosters") or {}
        team_rosters: dict[str, TeamRoster] = {}

        for team_id, team_data in raw_rosters.items():
            if not isinstance(team_data, dict):
                continue
            team_name = _fix_mojibake(str(team_data.get("teamName") or (team_data.get("team") or {}).get("name") or team_id))
            raw_items = team_data.get("rosterItems") or team_data.get("rosterRows") or []
            entries: list[RosterEntry] = []
            active_counts_by_pos: dict[str, int] = {}

            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("id") or item.get("playerId") or "")
                info = players_by_id.get(pid)
                league_player = player_info_map.get(pid) if isinstance(player_info_map, dict) else None
                name = format_display_name(str(item["name"])) if item.get("name") else (info.name if info else f"Unknown ({pid})")
                nba_team = normalize_team_abbrev(item.get("team")) if item.get("team") else (info.team if info else "")
                slot_pos = str(item.get("position") or item.get("slotId") or "").strip().upper()

                if isinstance(league_player, dict) and league_player.get("eligiblePos"):
                    eligible = parse_positions(league_player.get("eligiblePos"))
                elif info and info.positions:
                    eligible = info.positions
                else:
                    eligible = parse_positions(slot_pos)

                status = RosterStatus.from_raw(item.get("status"))
                if status == RosterStatus.ACTIVE and slot_pos:
                    active_counts_by_pos[slot_pos] = active_counts_by_pos.get(slot_pos, 0) + 1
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

            empty_slots: list[str] = []
            for pos_name, constraint in pos_constraints.items():
                if not isinstance(constraint, dict):
                    continue
                max_active = _safe_int(constraint.get("maxActive")) or 0
                pos_key = str(pos_name).strip().upper()
                missing = max(0, max_active - active_counts_by_pos.get(pos_key, 0))
                empty_slots.extend([pos_key] * missing)

            team_rosters[str(team_id)] = TeamRoster(
                team_id=str(team_id),
                team_name=team_name,
                period=resolved_period,
                period_label=period_label,
                period_date=period_date,
                entries=entries,
                empty_active_slots=tuple(empty_slots),
            )

        return team_rosters

    def get_team_roster_fxpa(
        self,
        league_id: str,
        team_id: str,
        team_name: str = "",
        period: int | None = None,
    ) -> TeamRoster:
        """Fetch a single team's roster via Fantrax's /fxpa/req web endpoint."""
        roster_data_args: dict[str, Any] = {"teamId": team_id, "view": "STATS"}
        if period is not None:
            roster_data_args["period"] = period

        league_info, status_ref, roster_info = self._fxpa_request(
            league_id,
            [
                {"method": "getFantasyLeagueInfo"},
                {"method": "getRefObject", "data": {"type": "FantasyItemStatus"}},
                {"method": "getTeamRosterInfo", "data": roster_data_args},
            ],
        )

        position_map = _build_fxpa_position_map(league_info)
        status_map = _build_fxpa_status_map(status_ref)
        period_labels = _parse_fxpa_period_labels(roster_info)
        return _parse_fxpa_team_roster(
            team_id=team_id,
            team_name=team_name,
            roster_info=roster_info,
            position_map=position_map,
            status_map=status_map,
            period_labels=period_labels,
            fallback_period=period,
        )

    def get_multi_day_rosters(
        self,
        league_id: str,
        team_id: str = "",
        team_name: str = "",
        *,
        start_period: int | None = None,
        days: int = 7,
    ) -> list[TeamRoster]:
        """Fetch a team's daily rosters for `days` consecutive scoring periods."""
        days = max(1, days)
        if self.uses_web_api:
            teams = self.list_teams(league_id)
            if not teams:
                raise FantraxAPIError(f"No teams returned for league '{league_id}'.")
            resolved_id, resolved_name = _resolve_team_choice(teams, league_id, team_id=team_id, team_name=team_name)

            first_args: dict[str, Any] = {"teamId": resolved_id, "view": "STATS"}
            if start_period is not None:
                first_args["period"] = start_period

            league_info, status_ref, first_info = self._fxpa_request(
                league_id,
                [
                    {"method": "getFantasyLeagueInfo"},
                    {"method": "getRefObject", "data": {"type": "FantasyItemStatus"}},
                    {"method": "getTeamRosterInfo", "data": first_args},
                ],
            )
            position_map = _build_fxpa_position_map(league_info)
            status_map = _build_fxpa_status_map(status_ref)
            period_labels = _parse_fxpa_period_labels(first_info)

            first_roster = _parse_fxpa_team_roster(
                team_id=resolved_id,
                team_name=resolved_name,
                roster_info=first_info,
                position_map=position_map,
                status_map=status_map,
                period_labels=period_labels,
                fallback_period=start_period,
            )
            rosters = [first_roster]

            base_period = first_roster.period
            if base_period is None or days <= 1:
                return rosters

            max_known_period = max(period_labels.keys()) if period_labels else (base_period + days - 1)
            next_periods = [p for p in range(base_period + 1, base_period + days) if p <= max_known_period]
            if not next_periods:
                return rosters

            batch_methods = [
                {"method": "getTeamRosterInfo", "data": {"teamId": resolved_id, "period": p, "view": "STATS"}} for p in next_periods
            ]
            responses = self._fxpa_request(league_id, batch_methods)
            for p_num, r_info in zip(next_periods, responses):
                rosters.append(
                    _parse_fxpa_team_roster(
                        team_id=resolved_id,
                        team_name=resolved_name,
                        roster_info=r_info,
                        position_map=position_map,
                        status_map=status_map,
                        period_labels=period_labels,
                        fallback_period=p_num,
                    )
                )
            return rosters

        # Official fxea API path: fetch league_info and players_by_id ONCE across all days
        league_info = self.get_league_info(league_id)
        players_by_id = self.get_nba_players()

        first_rosters = self.get_team_rosters(
            league_id=league_id,
            period=start_period,
            players_by_id=players_by_id,
            league_info=league_info,
        )
        if not first_rosters:
            raise FantraxAPIError(f"No rosters returned for league '{league_id}'.")
        teams = [(r.team_id, r.team_name) for r in first_rosters.values()]
        resolved_id, _ = _resolve_team_choice(teams, league_id, team_id=team_id, team_name=team_name)
        first_roster = first_rosters[resolved_id]

        rosters = [first_roster]
        if first_roster.period is None or days <= 1:
            return rosters

        period_dates = _parse_fxea_period_dates(league_info)
        max_known_period = max(period_dates.keys()) if period_dates else (first_roster.period + days - 1)
        for offset in range(1, days):
            next_period = first_roster.period + offset
            if next_period > max_known_period:
                break
            day_rosters = self.get_team_rosters(
                league_id=league_id,
                period=next_period,
                players_by_id=players_by_id,
                league_info=league_info,
            )
            if resolved_id in day_rosters:
                rosters.append(day_rosters[resolved_id])
        return rosters

    def find_team_roster(
        self,
        league_id: str,
        team_id: str = "",
        team_name: str = "",
        period: int | None = None,
    ) -> TeamRoster:
        """Locate a single team's roster by exact team_id or case-insensitive team_name match."""
        if self.uses_web_api:
            teams = self.list_teams(league_id)
            if not teams:
                raise FantraxAPIError(f"No teams returned for league '{league_id}'.")
            resolved_id, resolved_name = _resolve_team_choice(teams, league_id, team_id=team_id, team_name=team_name)
            return self.get_team_roster_fxpa(
                league_id=league_id,
                team_id=resolved_id,
                team_name=resolved_name,
                period=period,
            )

        rosters = self.get_team_rosters(league_id=league_id, period=period)
        if not rosters:
            raise FantraxAPIError(f"No rosters returned for league '{league_id}'.")
        teams = [(r.team_id, r.team_name) for r in rosters.values()]
        resolved_id, _ = _resolve_team_choice(teams, league_id, team_id=team_id, team_name=team_name)
        return rosters[resolved_id]


def _extract_fxpa_teams(roster_info: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract (team_id, team_name) pairs from a Fantrax fxpa fantasyTeams structure."""
    raw_teams = roster_info.get("fantasyTeams") or roster_info.get("fantasyTeamInfo") or []
    teams: list[tuple[str, str]] = []
    if isinstance(raw_teams, list):
        for item in raw_teams:
            if isinstance(item, dict) and item.get("id"):
                teams.append((str(item["id"]), str(item.get("name") or item["id"])))
    elif isinstance(raw_teams, dict):
        for tid, item in raw_teams.items():
            if isinstance(item, dict):
                teams.append((str(item.get("id") or tid), str(item.get("name") or tid)))
    return teams


def _resolve_team_choice(
    teams: list[tuple[str, str]],
    league_id: str,
    *,
    team_id: str,
    team_name: str,
) -> tuple[str, str]:
    available = ", ".join(f"{name} ({tid})" for tid, name in teams)
    if team_id:
        for tid, name in teams:
            if tid == team_id:
                return tid, name
        raise FantraxAPIError(f"Team ID '{team_id}' not found in league '{league_id}'. Available: {available}")

    if team_name:
        needle = team_name.strip().lower()
        matches = [(tid, name) for tid, name in teams if needle in name.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(f"{name} ({tid})" for tid, name in matches)
            raise FantraxAPIError(f"Team name '{team_name}' matched multiple teams: {names}. Set FANTRAX_TEAM_ID instead.")
        raise FantraxAPIError(f"Team name '{team_name}' not found. Available teams: {available}")

    raise FantraxAPIError(f"Neither FANTRAX_TEAM_ID nor FANTRAX_TEAM_NAME is set. Available teams: {available}")


def _build_fxpa_position_map(league_info: dict[str, Any]) -> dict[str, str]:
    position_map: dict[str, str] = {}
    for pos_id, pos_obj in (league_info.get("positionMap") or {}).items():
        if isinstance(pos_obj, dict):
            short = str(pos_obj.get("shortName") or pos_obj.get("name") or pos_id).strip().upper()
            position_map[str(pos_id)] = short
    return position_map


def _build_fxpa_status_map(status_ref: dict[str, Any]) -> dict[str, RosterStatus]:
    status_map: dict[str, RosterStatus] = dict(_DEFAULT_STATUS_ID_MAP)
    for status_id, status_obj in (status_ref.get("allObjs") or {}).items():
        if isinstance(status_obj, dict) and status_obj.get("name"):
            parsed_status = RosterStatus.from_raw(str(status_obj["name"]))
            if parsed_status != RosterStatus.UNKNOWN:
                status_map[str(status_id)] = parsed_status
    return status_map


def _parse_fxpa_period_labels(roster_info: dict[str, Any]) -> dict[int, str]:
    labels: dict[int, str] = {}
    period_list = (roster_info.get("displayedLists") or {}).get("periodList") or []
    for item in period_list:
        match = _PERIOD_LABEL_RE.match(str(item))
        if match:
            labels[int(match.group(1))] = match.group(2).strip()
    return labels


def _extract_fxpa_injury_status(scorer: dict[str, Any]) -> str | None:
    icons = scorer.get("icons") or []
    if not isinstance(icons, list):
        return None
    # Prioritize Out/IR/Suspended over Day-To-Day if multiple icons exist
    priority = ("30", "2", "6", "1")
    seen_ids = {str(icon.get("typeId") or "") for icon in icons if isinstance(icon, dict)}
    for icon_id in priority:
        if icon_id in seen_ids:
            return _FXPA_INJURY_ICON_MAP[icon_id]
    return None


def _parse_fxpa_team_roster(
    *,
    team_id: str,
    team_name: str,
    roster_info: dict[str, Any],
    position_map: dict[str, str],
    status_map: dict[str, RosterStatus],
    period_labels: dict[int, str],
    fallback_period: int | None,
) -> TeamRoster:
    resolved_name = team_name
    if not resolved_name:
        teams_lookup = dict(_extract_fxpa_teams(roster_info))
        resolved_name = teams_lookup.get(team_id, team_id)

    displayed = roster_info.get("displayedSelections") or {}
    resolved_period = _safe_int(displayed.get("displayedPeriod")) or fallback_period
    period_label = period_labels.get(resolved_period, "") if resolved_period is not None else ""

    entries: list[RosterEntry] = []
    empty_active_slots: list[str] = []
    for table in roster_info.get("tables") or []:
        if not isinstance(table, dict):
            continue
        header_cells = (table.get("header") or {}).get("cells") or []
        for row in table.get("rows") or []:
            if not isinstance(row, dict):
                continue
            pos_id = str(row.get("posId") or "")
            slot_pos = position_map.get(pos_id, str(row.get("pos") or pos_id).strip().upper())
            status_id = str(row.get("statusId") or "")
            row_status = status_map.get(status_id, RosterStatus.from_raw(row.get("status")))

            scorer = row.get("scorer")
            if not isinstance(scorer, dict):
                if row_status == RosterStatus.ACTIVE and slot_pos:
                    empty_active_slots.append(slot_pos)
                continue

            fantrax_fppg, fantrax_total_fpts, fantrax_gp, opponent = _extract_fxpa_row_cells(header_cells, row.get("cells") or [])

            pid = str(scorer.get("scorerId") or row.get("rowId") or "")
            raw_name = str(scorer.get("name") or "")
            name = format_display_name(raw_name) if raw_name else f"Unknown ({pid})"
            nba_team = normalize_team_abbrev(scorer.get("teamShortName") or scorer.get("teamName"))

            raw_pos_short = scorer.get("posShortNames") or scorer.get("posCode")
            eligible = parse_positions(raw_pos_short)
            if not eligible and isinstance(scorer.get("posIdsNoFlex"), list):
                eligible = tuple(position_map[str(p)] for p in scorer["posIdsNoFlex"] if str(p) in position_map)

            roster_status = row_status
            if roster_status == RosterStatus.UNKNOWN:
                if slot_pos in {"RES", "BENCH", "BN"}:
                    roster_status = RosterStatus.RESERVE
                elif slot_pos in {"IR", "IL", "INJ"}:
                    roster_status = RosterStatus.INJURED_RESERVE
                else:
                    roster_status = RosterStatus.ACTIVE

            has_game: bool | None = bool(opponent) if header_cells else None
            fantrax_injury = _extract_fxpa_injury_status(scorer)

            entries.append(
                RosterEntry(
                    player_id=pid,
                    name=name,
                    nba_team=nba_team,
                    slot_position=slot_pos,
                    eligible_positions=eligible,
                    roster_status=roster_status,
                    fantrax_fppg=fantrax_fppg,
                    fantrax_total_fpts=fantrax_total_fpts,
                    fantrax_gp=fantrax_gp,
                    opponent=opponent,
                    has_game=has_game,
                    fantrax_injury_status=fantrax_injury,
                )
            )

    return TeamRoster(
        team_id=team_id,
        team_name=resolved_name,
        period=resolved_period,
        period_label=period_label,
        entries=entries,
        empty_active_slots=tuple(empty_active_slots),
    )


def _extract_fxpa_row_cells(
    header_cells: list[dict[str, Any]],
    row_cells: list[dict[str, Any]],
) -> tuple[float | None, float | None, int | None, str]:
    """Extract (fantrax_fppg, fantrax_total_fpts, fantrax_gp, opponent) from a Fantrax roster row."""
    fppg: float | None = None
    total_fpts: float | None = None
    games_played: int | None = None
    opponent = ""
    for header, cell in zip(header_cells, row_cells):
        if not isinstance(header, dict) or not isinstance(cell, dict):
            continue
        raw_content = str(cell.get("content") or "").strip()
        sort_key = str(header.get("sortKey") or "").upper()
        short_name = str(header.get("shortName") or "").upper()
        if short_name == "OPP":
            cleaned = _HTML_TAG_RE.sub(" ", raw_content)
            opponent = " ".join(cleaned.split())
            continue
        content = raw_content.replace(",", "").strip()
        if not content or content in {"-", "N/A"}:
            continue
        if sort_key == "FPTS_PER_GAME" or short_name == "FP/G":
            fppg = _safe_float(content)
        elif sort_key == "SCORE" or short_name == "FPTS":
            total_fpts = _safe_float(content)
        elif short_name == "GP":
            games_played = _safe_int(content)
    return fppg, total_fpts, games_played, opponent


def _fix_mojibake(text: str) -> str:
    """Repair UTF-8 bytes mis-decoded as Latin-1 by Fantrax's fxea API (e.g. team emojis)."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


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


def _parse_percent_cell(cell: Any) -> float | None:
    """Parse a Fantrax percentage cell like '98%', '+6%', or '-2%' into a float."""
    if not isinstance(cell, dict):
        return None
    raw = str(cell.get("content") or "").replace("%", "").replace(",", "").strip()
    if not raw or raw in {"-", "N/A"}:
        return None
    return _safe_float(raw)


def parse_fxea_scoring_weights(league_info: dict[str, Any]) -> dict[str, float]:
    """Parse official Fantrax points-league weights from getLeagueInfo['scoringSystem']."""
    scoring_sys = league_info.get("scoringSystem") or {}
    categories = (scoring_sys.get("scoringCategories") or {}).get("PLAYER") or {}
    weights: dict[str, float] = {}
    if not isinstance(categories, dict):
        return weights

    for raw_cat, value_map in categories.items():
        if not isinstance(value_map, dict):
            continue
        raw_val = value_map.get("Default") or next(iter(value_map.values()), None)
        if not raw_val:
            continue
        text = str(raw_val).strip()
        if text.lower().startswith("points"):
            num = _safe_float(text[6:].strip())
            if num is not None:
                key = SCORING_KEY_ALIASES.get(str(raw_cat).upper(), str(raw_cat).upper())
                weights[key] = num
    return weights


def _parse_fxea_period_dates(league_info: dict[str, Any]) -> dict[int, date]:
    """Map Fantrax rosterPeriod numbers to exact calendar dates."""
    dates: dict[int, date] = {}
    for item in league_info.get("rosterPeriods") or []:
        if not isinstance(item, dict):
            continue
        num = _safe_int(item.get("number"))
        start_str = str(item.get("startDate") or "")
        if num is None or len(start_str) < 10:
            continue
        try:
            dates[num] = datetime.strptime(start_str[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
    return dates


def parse_fxea_scoring_periods(league_info: dict[str, Any]) -> dict[int, tuple[date, date]]:
    """Map Fantrax matchup scoringPeriod numbers to (start_date, end_date_exclusive) dates."""
    periods: dict[int, tuple[date, date]] = {}
    for item in league_info.get("scoringPeriods") or []:
        if not isinstance(item, dict):
            continue
        num = _safe_int(item.get("number"))
        start_str = str(item.get("startDate") or "")
        end_str = str(item.get("endDate") or "")
        if num is None or len(start_str) < 10 or len(end_str) < 10:
            continue
        try:
            start_d = datetime.strptime(start_str[:10], "%Y-%m-%d").date()
            end_d = datetime.strptime(end_str[:10], "%Y-%m-%d").date()
            periods[num] = (start_d, end_d)
        except ValueError:
            continue
    return periods


def parse_fxea_matchups(
    league_info: dict[str, Any],
) -> tuple[dict[int, list[tuple[str, str]]], bool, int | None]:
    """Parse regular-season H2H matchups, league-median flag, and lastRegularSeasonPeriod."""
    playoffs = league_info.get("playoffs") or {}
    last_reg = _safe_int(playoffs.get("lastRegularSeasonPeriod")) if isinstance(playoffs, dict) else None

    matchups_by_period: dict[int, list[tuple[str, str]]] = {}
    has_league_median = False

    for block in league_info.get("matchups") or []:
        if not isinstance(block, dict):
            continue
        period_num = _safe_int(block.get("period"))
        if period_num is None:
            continue
        if last_reg is not None and period_num > last_reg:
            continue

        pairs: list[tuple[str, str]] = []
        for entry in block.get("matchupList") or []:
            if not isinstance(entry, dict):
                continue
            away = entry.get("away") or {}
            home = entry.get("home") or {}
            if not isinstance(away, dict) or not isinstance(home, dict):
                continue
            if away.get("TBD") or home.get("TBD"):
                continue
            away_id = str(away.get("id") or "").strip()
            home_id = str(home.get("id") or "").strip()
            if away_id and home_id:
                pairs.append((away_id, home_id))
            elif away_id and not home_id:
                has_league_median = True
        if pairs:
            matchups_by_period[period_num] = pairs

    return matchups_by_period, has_league_median, last_reg


def parse_fxpa_claim_budget(
    roster_resp: dict[str, Any],
    pending_resp: dict[str, Any],
) -> dict[str, Any]:
    """Parse weekly claims remaining and pending claims from Fantrax fxpa responses.

    Returns a dictionary containing:
      - `claims_remaining`: `int | None` from `Claims Remaining (Week)` (or None if unlimited/missing)
      - `pending_claim_slots`: `int` number of distinct claim slots reserved by pending transactions
      - `pending_claims`: list of dicts (`claim_name`, `drop_name`, `claim_type`, `group`, `date_submitted`)
      - `pending_claim_names`: list of player names currently being claimed
      - `pending_drop_names`: list of player names slated to be dropped by pending claims
    """
    claims_remaining: int | None = None
    misc = roster_resp.get("miscData") if isinstance(roster_resp, dict) else None
    tx_info = misc.get("transactionInfo") if isinstance(misc, dict) else None
    info_rows = tx_info.get("info") if isinstance(tx_info, dict) else None
    if isinstance(info_rows, list):
        for row in info_rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip().lower()
            desc = str(row.get("description") or "").strip().lower()
            if "claims remaining" in name and ("week" in name or "period" in name or "week" in desc):
                val = _safe_int(row.get("value"))
                if val is not None:
                    claims_remaining = val
                    break
        if claims_remaining is None:
            for row in info_rows:
                if not isinstance(row, dict):
                    continue
                name = str(row.get("name") or "").strip().lower()
                if "claims remaining" in name:
                    val = _safe_int(row.get("value"))
                    if val is not None:
                        claims_remaining = val
                        break

    pending_claims: list[dict[str, Any]] = []
    pending_claim_names: list[str] = []
    pending_drop_names: list[str] = []
    distinct_slot_keys: set[str] = set()

    tables = pending_resp.get("tables") if isinstance(pending_resp, dict) else None
    if isinstance(tables, list):
        for table in tables:
            if not isinstance(table, dict):
                continue
            claim_type = str(table.get("claimTypeShort") or table.get("claimType") or "CLAIM").strip()
            for tx in table.get("txSets") or []:
                if not isinstance(tx, dict):
                    continue
                raw_claim_scorer = tx.get("claimScorer")
                raw_drop_scorer = tx.get("dropOrMoveScorer")
                claim_scorer = raw_claim_scorer if isinstance(raw_claim_scorer, dict) else {}
                drop_scorer = raw_drop_scorer if isinstance(raw_drop_scorer, dict) else {}
                claim_name = str(claim_scorer.get("name") or claim_scorer.get("shortName") or "").strip()
                drop_name = str(drop_scorer.get("name") or drop_scorer.get("shortName") or "").strip()
                drop_id = str(tx.get("dropOrMoveScorerId") or drop_scorer.get("scorerId") or "").strip()
                tx_id = str(tx.get("txSetId") or tx.get("claimTxId") or claim_name).strip()
                group_num = _safe_int(tx.get("group"))
                date_sub = str(tx.get("dateSubmittedShort") or tx.get("dateSubmitted") or "").strip()

                if not claim_name:
                    continue
                pending_claims.append(
                    {
                        "claim_name": claim_name,
                        "drop_name": drop_name,
                        "claim_type": claim_type,
                        "group": group_num,
                        "date_submitted": date_sub,
                    }
                )
                if claim_name not in pending_claim_names:
                    pending_claim_names.append(claim_name)
                if drop_name and drop_name not in pending_drop_names:
                    pending_drop_names.append(drop_name)

                # Multiple conditional backup claims dropping the SAME player can only execute once -> 1 reserved slot
                slot_key = f"drop:{drop_id}" if drop_id else f"open:{tx_id}"
                distinct_slot_keys.add(slot_key)

    return {
        "claims_remaining": claims_remaining,
        "pending_claim_slots": len(distinct_slot_keys),
        "pending_claims": pending_claims,
        "pending_claim_names": pending_claim_names,
        "pending_drop_names": pending_drop_names,
    }
