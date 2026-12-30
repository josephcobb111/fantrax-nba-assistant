"""Tests for long-term waiver-wire talent hunter (role surges, ramps, usage bumps, and injury stashes)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from fantrax_nba_assistant.models import InjuryReport, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.nba_stats import score_game_logs
from fantrax_nba_assistant.waiver_hunter import format_waiver_hunter_report, hunt_waiver_targets


def _make_player_rows(name: str, team: str, games: list[tuple[int, float, float]], start_day: date) -> list[dict]:
    """Build synthetic LeagueGameLog rows where PTS == FPTS under {'PTS': 1.0}."""
    rows = []
    for day_offset, minutes, pts in games:
        rows.append(
            {
                "PLAYER_NAME": name,
                "TEAM_ABBREVIATION": team,
                "GAME_DATE": (start_day + timedelta(days=day_offset)).isoformat(),
                "MIN": minutes,
                "PTS": pts,
            }
        )
    return rows


def test_waiver_hunter_detects_role_surge_usage_bump_and_injury_stash():
    today = date(2026, 12, 29)
    base = date(2026, 11, 1)

    rows: list[dict] = []
    # My roster: 1 solid G (40 pts) + 1 weak C (16 pts)
    rows += _make_player_rows("My Star G", "T1", [(i * 2, 34, 40) for i in range(15)], base)
    rows += _make_player_rows("My Weak C", "T1", [(i * 2, 22, 16) for i in range(15)], base)

    # Waiver #1: Role Surge + Ramping Up Forward (jumped from 18 min / 18 pts -> 32 min / 36 pts in last 5 games!)
    surge_games = [(i * 3, 18, 18) for i in range(10)] + [(35 + i * 2, 32, 36) for i in range(5)]
    rows += _make_player_rows("Breakout Wing", "T2", surge_games, base)

    # Injured Star on T2 (45 FP/G, currently Out -> creates USAGE_BUMP for Breakout Wing!)
    rows += _make_player_rows("Injured Star T2", "T2", [(i * 2, 35, 45) for i in range(12)], base)

    # Waiver #2: Injured Stash returning in 7 days (38 FP/G season average!)
    rows += _make_player_rows("Returning Stash", "T3", [(i * 2, 33, 38) for i in range(12)], base)

    scored = score_game_logs(pd.DataFrame(rows), {"PTS": 1.0})

    my_roster = TeamRoster(
        team_id="me",
        team_name="Hunter Squad",
        period=11,
        entries=[
            RosterEntry("p1", "My Star G", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("p2", "My Weak C", "T1", "C", ("C",), RosterStatus.ACTIVE),
        ],
    )
    opp_roster = TeamRoster(
        team_id="opp",
        team_name="Other Team",
        period=11,
        entries=[
            RosterEntry("p9", "Injured Star T2", "T2", "F", ("F",), RosterStatus.INJURED_RESERVE),
        ],
    )

    injuries = {
        "injured star t2": InjuryReport("Injured Star T2", "T2", "Out", "Knee", return_date="2027-01-25"),
        "returning stash": InjuryReport("Returning Stash", "T3", "Out", "Ankle", return_date="2027-01-05"),
    }
    pos_map = {
        "breakout wing": ("F",),
        "returning stash": ("F",),
    }
    # 14-day schedule where T1, T2, T3 each play every other day (7 games / 2 wks = 3.5/wk)
    daily_sched = [{"T1", "T2", "T3"} if i % 2 == 0 else set() for i in range(14)]

    res = hunt_waiver_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster, "opp": opp_roster},
        scored_logs=scored,
        injuries_by_name=injuries,
        daily_playing_teams=daily_sched,
        active_limits={"G": 1, "F": 1, "C": 1},
        target_roster={"G": 1, "F": 1, "C": 1},
        player_positions_by_name=pos_map,
        start_date=today,
    )

    # Breakout Wing should be #1 healthy target with ROLE_SURGE, RAMPING_UP, USAGE_BUMP, POS_FIT!
    assert len(res.targets) >= 1
    bw = res.targets[0]
    assert bw.name == "Breakout Wing"
    assert "ROLE_SURGE" in bw.signals
    assert "RAMPING_UP" in bw.signals
    assert "USAGE_BUMP" in bw.signals
    assert "POS_FIT" in bw.signals
    assert bw.drop_player_name == "My Weak C"
    assert bw.net_fp_week_gain > 0

    # Returning Stash should appear in injury_stashes with positive post-return steady-state gain!
    assert len(res.injury_stashes) == 1
    st = res.injury_stashes[0]
    assert st.name == "Returning Stash"
    assert st.is_injury_stash is True
    assert st.post_return_fp_week_gain is not None and st.post_return_fp_week_gain > 0

    report = format_waiver_hunter_report(res)
    assert "Waiver Wire Talent Hunter: Hunter Squad" in report
    assert "Breakout Wing" in report
    assert "INJURED STASHES RETURNING SOON" in report
    assert "Returning Stash" in report


def test_waiver_hunter_flags_fantrax_roster_pct_trending_adds_and_high_ros():
    today = date(2026, 12, 29)
    base = date(2026, 12, 5)

    rows = (
        _make_player_rows("My Star G", "T1", [(i * 2, 34, 40) for i in range(12)], base)
        + _make_player_rows("My Weak C", "T1", [(i * 2, 20, 16) for i in range(12)], base)
        + _make_player_rows("Trending Sleeper", "T2", [(i * 2, 24, 22) for i in range(12)], base)
        + _make_player_rows("Overlooked Vet", "T3", [(i * 2, 30, 29) for i in range(12)], base)
    )
    scored = score_game_logs(pd.DataFrame(rows), {"PTS": 1.0})

    my_roster = TeamRoster(
        team_id="me",
        team_name="Trend Squad",
        period=11,
        entries=[
            RosterEntry("p1", "My Star G", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("p2", "My Weak C", "T1", "C", ("C",), RosterStatus.ACTIVE),
        ],
    )
    roster_trends = {
        "trending sleeper": {
            "name": "Trending Sleeper",
            "nba_team": "T2",
            "positions": ("G",),
            "roster_pct": 42.0,
            "roster_pct_change": 12.0,
        },
        "overlooked vet": {
            "name": "Overlooked Vet",
            "nba_team": "T3",
            "positions": ("F",),
            "roster_pct": 88.0,
            "roster_pct_change": 0.0,
        },
    }
    daily_sched = [{"T1", "T2", "T3"} if i % 2 == 0 else set() for i in range(14)]

    res = hunt_waiver_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        scored_logs=scored,
        injuries_by_name={},
        daily_playing_teams=daily_sched,
        active_limits={"G": 1, "F": 1, "C": 1},
        target_roster={"G": 1, "F": 1, "C": 1},
        roster_trends=roster_trends,
        category="trending",
        start_date=today,
    )

    by_name = {t.name: t for t in res.targets}
    assert "Trending Sleeper" in by_name
    assert "TRENDING_ADD" in by_name["Trending Sleeper"].signals
    assert by_name["Trending Sleeper"].roster_pct_change == 12.0

    assert "Overlooked Vet" in by_name
    assert "HIGH_ROS" in by_name["Overlooked Vet"].signals
    assert by_name["Overlooked Vet"].roster_pct == 88.0

    assert len(res.trending_adds) == 1
    assert res.trending_adds[0].name == "Trending Sleeper"

    report = format_waiver_hunter_report(res)
    assert "Ros%(+/-)" in report
    assert "TRENDING ON FANTRAX (RISING %ROSTERED" in report
    assert "Ros 42% (+12%)" in report
