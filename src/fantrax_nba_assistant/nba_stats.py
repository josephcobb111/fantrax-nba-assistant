"""NBA game-log stats, custom points/volatility scoring (via nba_api), and ESPN schedules."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

from fantrax_nba_assistant.models import PlayerStats
from fantrax_nba_assistant.normalize import normalize_player_name, normalize_team_abbrev

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


def score_game_logs(logs: pd.DataFrame, scoring: dict[str, float]) -> pd.DataFrame:
    """Compute per-game custom fantasy points (including OREB and 2DO/3D/4D bonuses) and FPTS/min."""
    if logs.empty:
        return logs.copy()

    df = logs.copy()
    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0.0)
    df = df[df["MIN"] > 0].copy()

    stat_cols = ["PTS", "REB", "OREB", "AST", "STL", "BLK", "TOV", "FG3M", "FGM", "FGA", "FTM", "FTA"]
    for col in stat_cols:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Count how many of the 5 major box-score categories reached 10+
    cats_10_plus = (
        (df["PTS"] >= 10).astype(int)
        + (df["REB"] >= 10).astype(int)
        + (df["AST"] >= 10).astype(int)
        + (df["STL"] >= 10).astype(int)
        + (df["BLK"] >= 10).astype(int)
    )

    # Mutually exclusive milestone bonuses: 2DO, 3D, 4D
    bonus_2do = np.where(cats_10_plus == 2, scoring.get("2DO", 0.0), 0.0)
    bonus_3d = np.where(cats_10_plus == 3, scoring.get("3D", 0.0), 0.0)
    bonus_4d = np.where(cats_10_plus >= 4, scoring.get("4D", 0.0), 0.0)

    df["FPTS"] = (
        df["AST"] * scoring.get("AST", 0.0)
        + df["BLK"] * scoring.get("BLK", 0.0)
        + df["FGA"] * scoring.get("FGA", 0.0)
        + df["FGM"] * scoring.get("FGM", 0.0)
        + df["FTM"] * scoring.get("FTM", 0.0)
        + df["FTA"] * scoring.get("FTA", 0.0)
        + df["OREB"] * scoring.get("OREB", 0.0)
        + df["PTS"] * scoring.get("PTS", 0.0)
        + df["REB"] * scoring.get("REB", 0.0)
        + df["STL"] * scoring.get("STL", 0.0)
        + df["FG3M"] * scoring.get("FG3M", 0.0)
        + df["TOV"] * scoring.get("TOV", 0.0)
        + bonus_2do
        + bonus_3d
        + bonus_4d
    )
    df["FPTS_PER_MIN"] = df["FPTS"] / df["MIN"]
    return df


def build_volatility_summary(
    scored_logs: pd.DataFrame,
    min_games: int = 10,
) -> pd.DataFrame:
    """Summarize per-player mean/std/floor/ceiling/per-minute fantasy production."""
    if scored_logs.empty:
        return pd.DataFrame()

    df = scored_logs.copy()
    if "GAME_DATE" in df.columns:
        df = df.sort_values("GAME_DATE")

    summary = (
        df.groupby("PLAYER_NAME")
        .agg(
            team=("TEAM_ABBREVIATION", "last"),
            games=("FPTS", "count"),
            avg_min=("MIN", "mean"),
            mean_fpts=("FPTS", "mean"),
            std_fpts=("FPTS", "std"),
            p10_fpts=("FPTS", lambda s: float(s.quantile(0.10))),
            p90_fpts=("FPTS", lambda s: float(s.quantile(0.90))),
            mean_fpm=("FPTS_PER_MIN", "mean"),
            std_fpm=("FPTS_PER_MIN", "std"),
        )
        .assign(
            cv_fpts_pct=lambda d: np.where(d["mean_fpts"] != 0, (d["std_fpts"] / d["mean_fpts"]) * 100, np.nan),
            cv_fpm_pct=lambda d: np.where(d["mean_fpm"] != 0, (d["std_fpm"] / d["mean_fpm"]) * 100, np.nan),
        )
    )
    summary = summary[summary["games"] >= min_games].sort_values("mean_fpts", ascending=False)
    return summary.round(2)


def summarize_player_game_logs(
    scored_logs: pd.DataFrame,
    lookback_games: int = 14,
) -> dict[str, PlayerStats]:
    """Aggregate scored game logs into season + recent lookback PlayerStats keyed by player name."""
    if scored_logs.empty:
        return {}

    df = scored_logs.copy()
    if "GAME_DATE" in df.columns:
        df = df.sort_values("GAME_DATE")

    stats_map: dict[str, PlayerStats] = {}
    for player_name, group in df.groupby("PLAYER_NAME", sort=False):
        name_str = str(player_name).strip()
        if not name_str:
            continue

        season_gp = int(len(group))
        season_fppg = float(group["FPTS"].mean())
        std_fpts = float(group["FPTS"].std(ddof=1)) if season_gp > 1 else 0.0
        p10_fpts = float(group["FPTS"].quantile(0.10))
        p90_fpts = float(group["FPTS"].quantile(0.90))
        avg_min = float(group["MIN"].mean())
        mean_fpm = float(group["FPTS_PER_MIN"].mean())
        cv_fpts_pct = round((std_fpts / season_fppg) * 100, 1) if season_fppg else 0.0

        recent = group.tail(lookback_games) if lookback_games > 0 else group
        recent_gp = int(len(recent))
        recent_fppg = float(recent["FPTS"].mean())
        latest_team = normalize_team_abbrev(str(group["TEAM_ABBREVIATION"].iloc[-1]))

        key = normalize_player_name(name_str)
        stats_map[key] = PlayerStats(
            player_name=name_str,
            nba_team=latest_team,
            games_played=recent_gp,
            pts=float(recent["PTS"].mean()),
            reb=float(recent["REB"].mean()),
            oreb=float(recent["OREB"].mean()),
            ast=float(recent["AST"].mean()),
            stl=float(recent["STL"].mean()),
            blk=float(recent["BLK"].mean()),
            tov=float(recent["TOV"].mean()),
            fg3m=float(recent["FG3M"].mean()),
            fgm=float(recent["FGM"].mean()),
            fga=float(recent["FGA"].mean()),
            ftm=float(recent["FTM"].mean()),
            fta=float(recent["FTA"].mean()),
            season_games_played=season_gp,
            season_fppg=round(season_fppg, 2),
            recent_fppg=round(recent_fppg, 2),
            std_fpts=round(std_fpts, 2),
            p10_fpts=round(p10_fpts, 2),
            p90_fpts=round(p90_fpts, 2),
            avg_min=round(avg_min, 1),
            mean_fpm=round(mean_fpm, 3),
            cv_fpts_pct=cv_fpts_pct,
        )

    return stats_map


class NBAStatsClient:
    """Fetches NBA game logs (with exact custom points & volatility) and upcoming schedules."""

    def __init__(self, timeout: int = 30, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "fantrax-nba-assistant/0.1")

    def get_season_game_logs(self, season: str) -> pd.DataFrame:
        """Fetch all regular-season NBA player game logs in one NBA.com call."""
        from nba_api.stats.endpoints import leaguegamelog

        endpoint = leaguegamelog.LeagueGameLog(
            season=season,
            season_type_all_star="Regular Season",
            player_or_team_abbreviation="P",
            timeout=self.timeout,
        )
        return endpoint.get_data_frames()[0]

    def get_recent_player_stats(
        self,
        season: str,
        last_n_games: int = 14,
        scoring: dict[str, float] | None = None,
    ) -> dict[str, PlayerStats]:
        """Fetch per-game NBA stats + exact game-log fantasy scoring (including OREB & 2DO/3D/4D)."""
        if scoring is not None:
            logs = self.get_season_game_logs(season=season)
            scored = score_game_logs(logs, scoring)
            return summarize_player_game_logs(scored, lookback_games=last_n_games)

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
                oreb=float(row.get("OREB") or 0.0),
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

    def _fetch_teams_for_day(self, day: date) -> set[str]:
        day_str = day.strftime("%Y%m%d")
        resp = self.session.get(
            ESPN_SCOREBOARD_URL,
            params={"dates": day_str},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return set(self.extract_teams_from_scoreboard(resp.json()))

    def get_playing_teams_for_dates(self, dates: list[date]) -> list[set[str]]:
        """Return a list of sets of NBA team abbreviations playing on each exact date."""
        if not dates:
            return []
        if len(dates) <= 2:
            return [self._fetch_teams_for_day(day) for day in dates]
        with ThreadPoolExecutor(max_workers=min(8, len(dates))) as pool:
            return list(pool.map(self._fetch_teams_for_day, dates))

    def get_daily_playing_teams(
        self,
        start_date: date | None = None,
        days: int = 7,
    ) -> list[set[str]]:
        """Return a list of sets of NBA team abbreviations playing on each day."""
        start_date = start_date or date.today()
        day_list = [start_date + timedelta(days=offset) for offset in range(days)]
        return self.get_playing_teams_for_dates(day_list)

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
