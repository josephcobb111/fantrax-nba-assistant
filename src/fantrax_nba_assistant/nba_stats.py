"""NBA recent stats (via nba_api) and upcoming weekly schedule (via ESPN scoreboard)."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from typing import Any

import requests

from fantrax_nba_assistant.models import PlayerStats
from fantrax_nba_assistant.normalize import normalize_player_name, normalize_team_abbrev

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


class NBAStatsClient:
    """Fetches recent NBA per-game averages and upcoming NBA team game counts."""

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "fantrax-nba-assistant/0.1")

    def get_recent_player_stats(
        self,
        season: str,
        last_n_games: int = 14,
    ) -> dict[str, PlayerStats]:
        """Fetch league-wide per-game averages over the last N games in one NBA.com call.

        Returns a dict keyed by canonical normalized player name.
        """
        from nba_api.stats.endpoints import leaguedashplayerstats

        endpoint = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            last_n_games=last_n_games,
            per_mode_detailed="PerGame",
            timeout=self.timeout,
        )
        raw = endpoint.get_normalized_dict()
        rows = raw.get("LeagueDashPlayerStats", [])
        return self.parse_nba_stats_rows(rows)

    @staticmethod
    def parse_nba_stats_rows(rows: list[dict[str, Any]]) -> dict[str, PlayerStats]:
        """Convert nba_api LeagueDashPlayerStats rows into a name-keyed stats map."""
        stats_map: dict[str, PlayerStats] = {}
        for row in rows:
            name = str(row.get("PLAYER_NAME") or "").strip()
            if not name:
                continue
            key = normalize_player_name(name)
            stats_map[key] = PlayerStats(
                player_name=name,
                nba_team=normalize_team_abbrev(row.get("TEAM_ABBREVIATION")),
                games_played=int(row.get("GP") or 0),
                pts=float(row.get("PTS") or 0.0),
                reb=float(row.get("REB") or 0.0),
                ast=float(row.get("AST") or 0.0),
                stl=float(row.get("STL") or 0.0),
                blk=float(row.get("BLK") or 0.0),
                tov=float(row.get("TOV") or 0.0),
                fg3m=float(row.get("FG3M") or 0.0),
                fgm=float(row.get("FGM") or 0.0),
                fga=float(row.get("FGA") or 0.0),
                ftm=float(row.get("FTM") or 0.0),
                fta=float(row.get("FTA") or 0.0),
            )
        return stats_map

    def get_upcoming_game_counts(
        self,
        start_date: date | None = None,
        days: int = 7,
    ) -> dict[str, int]:
        """Count how many NBA games each team plays over the next `days` calendar days."""
        start_date = start_date or date.today()
        counts: Counter[str] = Counter()

        for offset in range(days):
            day = start_date + timedelta(days=offset)
            day_str = day.strftime("%Y%m%d")
            resp = self.session.get(
                ESPN_SCOREBOARD_URL,
                params={"dates": day_str},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            for team_abbrev in self.extract_teams_from_scoreboard(payload):
                counts[team_abbrev] += 1

        return dict(counts)

    @staticmethod
    def extract_teams_from_scoreboard(payload: dict[str, Any]) -> list[str]:
        """Extract canonical NBA team abbreviations scheduled on a scoreboard response."""
        teams: list[str] = []
        for event in payload.get("events") or []:
            for comp in event.get("competitions") or []:
                for competitor in comp.get("competitors") or []:
                    abbrev = (competitor.get("team") or {}).get("abbreviation")
                    normalized = normalize_team_abbrev(abbrev)
                    if normalized:
                        teams.append(normalized)
        return teams
