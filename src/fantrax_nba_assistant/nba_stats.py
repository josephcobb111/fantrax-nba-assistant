"""NBA game-log stats, custom points/volatility scoring (nba_api + ESPN fallback), and ESPN schedules."""

from __future__ import annotations

import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from fantrax_nba_assistant.models import PlayerStats
from fantrax_nba_assistant.normalize import normalize_player_name, normalize_team_abbrev

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
ESPN_TEAM_ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/roster"
ESPN_TEAM_SCHEDULE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/schedule"
ESPN_ATHLETE_GAMELOG_URL = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/gamelog"
ESPN_ATHLETE_STATS_URL = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/stats"
_NBA_EASTERN_TZ = ZoneInfo("America/New_York")


def _to_float(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text in {"--", "-", "N/A", "DNP"}:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _parse_minutes(value: Any) -> float:
    text = str(value or "").strip()
    if not text or text in {"--", "-", "DNP"}:
        return 0.0
    if ":" in text:
        parts = text.split(":", 1)
        return _to_float(parts[0]) + (_to_float(parts[1]) / 60.0)
    return _to_float(text)


def _parse_made_attempted(value: Any) -> tuple[float, float]:
    text = str(value or "").strip()
    if "-" not in text or text in {"--", "-"}:
        return 0.0, 0.0
    left, right = text.split("-", 1)
    return _to_float(left), _to_float(right)


def extract_espn_season_oreb_profile(stats_payload: dict[str, Any], season: str = "") -> tuple[float, float]:
    """Return (season_oreb_avg, oreb_to_reb_ratio) from an ESPN athlete /stats payload."""
    categories = stats_payload.get("categories") or []
    target_cat: dict[str, Any] | None = None
    for cat in categories:
        if str(cat.get("name") or "").lower() == "averages":
            target_cat = cat
            break
    if target_cat is None:
        return 0.0, 0.0

    labels = [str(lbl).upper() for lbl in (target_cat.get("labels") or [])]
    if "OR" not in labels:
        return 0.0, 0.0
    or_idx = labels.index("OR")
    reb_idx = labels.index("REB") if "REB" in labels else -1

    rows = target_cat.get("statistics") or []
    chosen: dict[str, Any] | None = None
    if season:
        for row in rows:
            s_meta = row.get("season") or {}
            if str(s_meta.get("displayName") or "").strip() == season.strip():
                chosen = row
                break
    if chosen is None and rows:
        chosen = rows[-1]
    if not chosen:
        return 0.0, 0.0

    vals = chosen.get("stats") or []
    oreb_avg = _to_float(vals[or_idx]) if or_idx < len(vals) else 0.0
    reb_avg = _to_float(vals[reb_idx]) if 0 <= reb_idx < len(vals) else 0.0
    ratio = (oreb_avg / reb_avg) if reb_avg > 0 else 0.0
    return oreb_avg, ratio


def parse_espn_athlete_gamelog(
    payload: dict[str, Any],
    *,
    player_name: str,
    team_abbrev: str,
    season: str = "",
    oreb_avg: float = 0.0,
    oreb_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    """Convert an ESPN athlete /gamelog payload into LeagueGameLog-compatible game rows."""
    labels = [str(lbl).upper() for lbl in (payload.get("labels") or [])]
    if not labels:
        return []

    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    events_meta = payload.get("events") or {}
    season_types = payload.get("seasonTypes") or []

    # Select regular season entries (prefer matching season string, e.g. "2026-27")
    reg_types = [st for st in season_types if "regular season" in str(st.get("displayName") or "").lower()]
    if season and reg_types:
        matched = [st for st in reg_types if season in str(st.get("displayName") or "")]
        if matched:
            reg_types = matched
    if not reg_types and season_types:
        reg_types = [season_types[0]]

    canonical_team = normalize_team_abbrev(team_abbrev)
    rows: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()

    def _cell(stat_row: list[Any], key: str) -> Any:
        pos = idx_map.get(key)
        if pos is None or pos >= len(stat_row):
            return None
        return stat_row[pos]

    for st in reg_types:
        for cat in st.get("categories") or []:
            for ev in cat.get("events") or []:
                ev_id = str(ev.get("eventId") or "")
                if ev_id and ev_id in seen_event_ids:
                    continue
                if ev_id:
                    seen_event_ids.add(ev_id)

                stat_row = ev.get("stats") or []
                minutes = _parse_minutes(_cell(stat_row, "MIN"))
                if minutes <= 0:
                    continue

                fgm, fga = _parse_made_attempted(_cell(stat_row, "FG"))
                fg3m, _ = _parse_made_attempted(_cell(stat_row, "3PT"))
                ftm, fta = _parse_made_attempted(_cell(stat_row, "FT"))
                reb = _to_float(_cell(stat_row, "REB"))
                est_oreb = round(reb * oreb_ratio, 2) if oreb_ratio > 0 else round(oreb_avg, 2)

                meta = events_meta.get(ev_id) if isinstance(events_meta, dict) else None
                game_date = ""
                row_team = canonical_team
                if isinstance(meta, dict):
                    game_date = str(meta.get("gameDate") or "")[:10]
                    meta_team = (meta.get("team") or {}).get("abbreviation")
                    if meta_team and not row_team:
                        row_team = normalize_team_abbrev(meta_team)

                rows.append(
                    {
                        "PLAYER_NAME": player_name,
                        "TEAM_ABBREVIATION": row_team,
                        "GAME_DATE": game_date,
                        "MIN": minutes,
                        "PTS": _to_float(_cell(stat_row, "PTS")),
                        "REB": reb,
                        "OREB": est_oreb,
                        "AST": _to_float(_cell(stat_row, "AST")),
                        "STL": _to_float(_cell(stat_row, "STL")),
                        "BLK": _to_float(_cell(stat_row, "BLK")),
                        "TOV": _to_float(_cell(stat_row, "TO")),
                        "FG3M": fg3m,
                        "FGM": fgm,
                        "FGA": fga,
                        "FTM": ftm,
                        "FTA": fta,
                    }
                )

    return rows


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
            median_fpts=("FPTS", "median"),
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
        season_median_fpts = float(group["FPTS"].median())
        std_fpts = float(group["FPTS"].std(ddof=1)) if season_gp > 1 else 0.0
        p10_fpts = float(group["FPTS"].quantile(0.10))
        p90_fpts = float(group["FPTS"].quantile(0.90))
        avg_min = float(group["MIN"].mean())
        mean_fpm = float(group["FPTS_PER_MIN"].mean())
        cv_fpts_pct = round((std_fpts / season_fppg) * 100, 1) if season_fppg else 0.0

        recent = group.tail(lookback_games) if lookback_games > 0 else group
        recent_gp = int(len(recent))
        recent_fppg = float(recent["FPTS"].mean())
        recent_median_fpts = float(recent["FPTS"].median())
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
            season_median_fpts=round(season_median_fpts, 2),
            recent_fppg=round(recent_fppg, 2),
            recent_median_fpts=round(recent_median_fpts, 2),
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

    def __init__(
        self,
        timeout: int = 30,
        session: requests.Session | None = None,
        stats_source: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "fantrax-nba-assistant/0.1")
        resolved_source = stats_source if stats_source is not None else os.getenv("NBA_STATS_SOURCE", "auto")
        self.stats_source = (resolved_source or "auto").strip().lower()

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

    def _get_espn_team_id_map(self) -> dict[str, str]:
        resp = self.session.get(ESPN_TEAMS_URL, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        team_map: dict[str, str] = {}
        for sport in payload.get("sports") or []:
            for league in sport.get("leagues") or []:
                for wrapper in league.get("teams") or []:
                    team = wrapper.get("team") or {}
                    abbrev = normalize_team_abbrev(team.get("abbreviation"))
                    tid = str(team.get("id") or "").strip()
                    if abbrev and tid:
                        team_map[abbrev] = tid
        return team_map

    def _fetch_espn_team_roster(self, team_id: str) -> dict[str, str]:
        resp = self.session.get(ESPN_TEAM_ROSTER_URL.format(team_id=team_id), timeout=self.timeout)
        resp.raise_for_status()
        roster_map: dict[str, str] = {}
        for athlete in resp.json().get("athletes") or []:
            full_name = str(athlete.get("fullName") or athlete.get("displayName") or "").strip()
            aid = str(athlete.get("id") or "").strip()
            if full_name and aid:
                roster_map[normalize_player_name(full_name)] = aid
        return roster_map

    def _fetch_espn_athlete_rows(
        self,
        athlete_id: str,
        player_name: str,
        team_abbrev: str,
        season: str,
    ) -> list[dict[str, Any]]:
        gl_resp = self.session.get(ESPN_ATHLETE_GAMELOG_URL.format(athlete_id=athlete_id), timeout=self.timeout)
        gl_resp.raise_for_status()
        gl_payload = gl_resp.json()

        oreb_avg = 0.0
        oreb_ratio = 0.0
        try:
            st_resp = self.session.get(ESPN_ATHLETE_STATS_URL.format(athlete_id=athlete_id), timeout=self.timeout)
            if st_resp.ok:
                oreb_avg, oreb_ratio = extract_espn_season_oreb_profile(st_resp.json(), season=season)
        except requests.RequestException:
            pass

        return parse_espn_athlete_gamelog(
            gl_payload,
            player_name=player_name,
            team_abbrev=team_abbrev,
            season=season,
            oreb_avg=oreb_avg,
            oreb_ratio=oreb_ratio,
        )

    def get_espn_player_game_logs(
        self,
        roster_players: list[tuple[str, str]],
        season: str = "",
    ) -> pd.DataFrame:
        """Fetch regular-season game logs via ESPN for a target list of (player_name, nba_team) pairs."""
        if not roster_players:
            return pd.DataFrame()

        # Deduplicate requested players by normalized name
        unique_players: dict[str, tuple[str, str]] = {}
        for name, team in roster_players:
            key = normalize_player_name(name)
            if key and key not in unique_players:
                unique_players[key] = (name, normalize_team_abbrev(team))

        team_id_map = self._get_espn_team_id_map()
        needed_tids = sorted({team_id_map[team] for _, team in unique_players.values() if team in team_id_map})

        athlete_ids: dict[str, str] = {}
        if needed_tids:
            with ThreadPoolExecutor(max_workers=min(8, len(needed_tids))) as pool:
                for roster_map in pool.map(self._fetch_espn_team_roster, needed_tids):
                    athlete_ids.update(roster_map)

        # Fallback: if any player was traded/missing a team abbrev, scan remaining NBA teams
        missing_keys = [k for k in unique_players if k not in athlete_ids]
        if missing_keys:
            remaining_tids = [tid for tid in team_id_map.values() if tid not in set(needed_tids)]
            if remaining_tids:
                with ThreadPoolExecutor(max_workers=min(8, len(remaining_tids))) as pool:
                    for roster_map in pool.map(self._fetch_espn_team_roster, remaining_tids):
                        athlete_ids.update(roster_map)

        tasks = [(athlete_ids[key], name, team) for key, (name, team) in unique_players.items() if key in athlete_ids]
        if not tasks:
            return pd.DataFrame()

        all_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as pool:
            futures = [pool.submit(self._fetch_espn_athlete_rows, aid, name, team, season) for aid, name, team in tasks]
            for fut in futures:
                try:
                    all_rows.extend(fut.result())
                except requests.RequestException:
                    continue

        return pd.DataFrame(all_rows)

    def get_recent_player_stats(
        self,
        season: str,
        last_n_games: int = 14,
        scoring: dict[str, float] | None = None,
        roster_players: list[tuple[str, str]] | None = None,
    ) -> dict[str, PlayerStats]:
        """Fetch per-game NBA stats + exact game-log fantasy scoring (nba_api with ESPN fallback)."""
        if scoring is not None:
            if self.stats_source == "espn" and roster_players:
                logs = self.get_espn_player_game_logs(roster_players=roster_players, season=season)
            else:
                try:
                    logs = self.get_season_game_logs(season=season)
                except requests.RequestException as exc:
                    if roster_players and self.stats_source != "nba_api":
                        print(
                            f"Warning: stats.nba.com request failed ({exc}); falling back to ESPN athlete game logs.",
                            file=sys.stderr,
                        )
                        logs = self.get_espn_player_game_logs(roster_players=roster_players, season=season)
                    else:
                        raise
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

    def _fetch_espn_team_schedule_dates(self, item: tuple[str, str]) -> tuple[str, set[date]]:
        team_abbrev, team_id = item
        resp = self.session.get(ESPN_TEAM_SCHEDULE_URL.format(team_id=team_id), timeout=self.timeout)
        resp.raise_for_status()
        dates: set[date] = set()
        for ev in resp.json().get("events") or []:
            raw_date = str(ev.get("date") or "").strip()
            if not raw_date:
                continue
            try:
                iso = raw_date.replace("Z", "+00:00")
                dt_utc = datetime.fromisoformat(iso)
                local_date = dt_utc.astimezone(_NBA_EASTERN_TZ).date() if dt_utc.tzinfo else dt_utc.date()
                dates.add(local_date)
            except ValueError:
                if len(raw_date) >= 10:
                    try:
                        dates.add(date.fromisoformat(raw_date[:10]))
                    except ValueError:
                        continue
        return team_abbrev, dates

    def get_season_schedule_by_date(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[date, set[str]]:
        """Fetch full NBA regular-season schedule across all 30 teams via ESPN in ~1-2 seconds.

        Returns a mapping of calendar date (US/Eastern) -> set of canonical NBA team abbreviations playing.
        """
        team_id_map = self._get_espn_team_id_map()
        schedule_by_date: dict[date, set[str]] = {}
        if not team_id_map:
            return schedule_by_date

        items = list(team_id_map.items())
        with ThreadPoolExecutor(max_workers=min(10, len(items))) as pool:
            for team_abbrev, game_dates in pool.map(self._fetch_espn_team_schedule_dates, items):
                for g_date in game_dates:
                    if start_date is not None and g_date < start_date:
                        continue
                    if end_date is not None and g_date > end_date:
                        continue
                    schedule_by_date.setdefault(g_date, set()).add(team_abbrev)
        return schedule_by_date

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

    def get_locked_teams_for_date(
        self,
        target_date: date | None = None,
        now_utc: datetime | None = None,
    ) -> set[str]:
        """Return canonical NBA team abbreviations whose game on `target_date` has already tipped off or finished."""
        day = target_date or date.today()
        day_str = day.strftime("%Y%m%d")
        resp = self.session.get(
            ESPN_SCOREBOARD_URL,
            params={"dates": day_str},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return self.extract_locked_teams_from_scoreboard(resp.json(), now_utc=now_utc)

    @staticmethod
    def extract_locked_teams_from_scoreboard(
        payload: dict[str, Any],
        now_utc: datetime | None = None,
    ) -> set[str]:
        """Extract NBA teams whose game has started/finished (`state` in {'in','post'} or tipoff <= `now_utc`)."""
        ref_utc = now_utc or datetime.now(timezone.utc)
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=timezone.utc)

        locked: set[str] = set()
        for event in payload.get("events") or []:
            if not isinstance(event, dict):
                continue
            status_type = ((event.get("status") or {}).get("type") or {}) if isinstance(event.get("status"), dict) else {}
            state = str(status_type.get("state") or "").strip().lower()
            is_locked = state in {"in", "post"}

            if not is_locked:
                raw_date = str(event.get("date") or "").strip()
                if raw_date:
                    try:
                        tip_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                        if tip_dt.tzinfo is None:
                            tip_dt = tip_dt.replace(tzinfo=timezone.utc)
                        if tip_dt <= ref_utc:
                            is_locked = True
                    except ValueError:
                        pass

            if not is_locked:
                continue

            for comp in event.get("competitions") or []:
                for competitor in comp.get("competitors") or []:
                    abbrev = (competitor.get("team") or {}).get("abbreviation")
                    normalized = normalize_team_abbrev(abbrev)
                    if normalized:
                        locked.add(normalized)
        return locked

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
