"""Tests for roster positional balance simulator and counterfactual rebalance math."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from fantrax_nba_assistant.balance import analyze_roster_balance, format_balance_report
from fantrax_nba_assistant.cli import main
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster


def _imbalanced_roster() -> TeamRoster:
    # 5 Guards for 2 active G slots (heavy logjam!) and only 1 Forward for 2 active F slots (empty slot!)
    return TeamRoster(
        team_id="my_team",
        team_name="Guard Heavy",
        period=70,
        entries=[
            RosterEntry("g1", "Guard One", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("g2", "Guard Two", "T2", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("g3", "Guard Three", "T3", "G", ("G",), RosterStatus.RESERVE),
            RosterEntry("g4", "Guard Four", "T4", "G", ("G",), RosterStatus.RESERVE),
            RosterEntry("g5", "Guard Five", "T5", "G", ("G",), RosterStatus.RESERVE),
            RosterEntry("f1", "Forward One", "T6", "F", ("F",), RosterStatus.ACTIVE),
        ],
    )


def _imbalanced_stats() -> dict[str, PlayerStats]:
    return {
        "guard one": PlayerStats("Guard One", "T1", 14, recent_fppg=50.0, season_fppg=50.0),
        "guard two": PlayerStats("Guard Two", "T2", 14, recent_fppg=45.0, season_fppg=45.0),
        "guard three": PlayerStats("Guard Three", "T3", 14, recent_fppg=40.0, season_fppg=40.0),
        "guard four": PlayerStats("Guard Four", "T4", 14, recent_fppg=35.0, season_fppg=35.0),
        "guard five": PlayerStats("Guard Five", "T5", 14, recent_fppg=30.0, season_fppg=30.0),
        "forward one": PlayerStats("Forward One", "T6", 14, recent_fppg=35.0, season_fppg=35.0),
        # Healthy waiver Forward available
        "waiver forward": PlayerStats("Waiver Forward", "T7", 14, recent_fppg=25.0, season_fppg=25.0),
    }


def test_balance_quantifies_logjam_and_positive_positional_tax():
    # Every team plays on all 7 days -> Guards have 3 stranded games/day, Forward has 1 empty slot/day!
    all_teams = {"T1", "T2", "T3", "T4", "T5", "T6", "T7"}
    daily_schedule = [all_teams for _ in range(7)]

    roster = _imbalanced_roster()
    result = analyze_roster_balance(
        roster=roster,
        stats_by_name=_imbalanced_stats(),
        injuries_by_name={},
        daily_playing_teams=daily_schedule,
        active_limits={"G": 2, "F": 2},
        target_roster={"G": 3, "F": 3},
        all_rosters={"my_team": roster},
        player_positions_by_name={"waiver forward": ("F",)},
    )

    # Every day: Guard One (50) + Guard Two (45) start; Guard 3/4/5 (40+35+30 = 105) stranded!
    # Forward One (35) starts; 1 empty F slot every day.
    assert result.total_captured_fp_week == (50 + 45 + 35) * 7
    assert result.total_stranded_fp_week == (40 + 35 + 30) * 7
    assert result.total_benched_games == 21
    assert result.total_empty_slot_days == 7

    # Weakest Guard (Guard Five, 30 FP/G) starts 0% of games -> marginal_fp_week == 0.0!
    g5 = next(u for u in result.players if u.name == "Guard Five")
    assert g5.started_games == 0
    assert g5.marginal_fp_week == 0.0

    # Counterfactual G -> F swap: replacing 0-start Guard Five (30 FP/G) with a 30 FP/G Forward gains +210 FP/wk!
    assert len(result.scenarios) == 1
    sc = result.scenarios[0]
    assert sc.from_pos == "G" and sc.to_pos == "F"
    assert sc.equal_talent_gain_fp_week == 210.0
    assert sc.breakeven_fppg < 1.0  # Even a tiny-FP/G Forward beats a permanently stranded 5th Guard
    assert sc.positional_tax_fppg > 29.0
    assert sc.waiver_pickup_name == "Waiver Forward"
    assert sc.waiver_gain_fp_week == 175.0  # 25 FP/G * 7 games

    report = format_balance_report(result)
    assert "Roster Balance & Positional Overflow Analysis: Guard Heavy" in report
    assert "G -> F" in report
    assert "Waiver Forward" in report


def test_cli_balance_check(tmp_path: Path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("FANTRAX_LEAGUE_ID=lg123\nFANTRAX_TEAM_ID=my_team\nFANTRAX_API_KEY=k1\n", encoding="utf-8")

    roster = _imbalanced_roster()
    mock_fantrax = MagicMock()
    mock_fantrax.uses_web_api = False
    mock_fantrax.get_league_info.return_value = {"rosterInfo": {"positionConstraints": {"G": {"maxActive": 2}, "F": {"maxActive": 2}}}}
    mock_fantrax.get_nba_players.return_value = {}
    mock_fantrax.get_team_rosters.return_value = {"my_team": roster}

    mock_nba = MagicMock()
    mock_nba.get_recent_player_stats.return_value = _imbalanced_stats()
    mock_nba.get_daily_playing_teams.return_value = [{"T1", "T2", "T3", "T4", "T5", "T6"} for _ in range(7)]

    mock_inj = MagicMock()
    mock_inj.get_nba_injuries.return_value = {}

    with (
        patch("fantrax_nba_assistant.cli.FantraxClient", return_value=mock_fantrax),
        patch("fantrax_nba_assistant.cli.NBAStatsClient", return_value=mock_nba),
        patch("fantrax_nba_assistant.cli.InjuryClient", return_value=mock_inj),
    ):
        rc = main(["--env", str(env_file), "balance-check", "--days", "7"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Guard Heavy" in out
    assert "COUNTERFACTUAL REBALANCE IMPACT" in out


def test_balance_include_ir_enforces_roster_cap_and_manual_drop():
    all_teams = {"T1", "T2", "T3", "T4", "T5", "T6", "T8"}
    daily_schedule = [all_teams for _ in range(7)]

    roster = _imbalanced_roster()
    # Add an IR star Guard (60 FP/G) -> total 7 players, cap = 6 -> must auto-drop Guard Five (0 marginal FP/wk)
    roster.entries.append(RosterEntry("g_ir", "IR Star Guard", "T8", "G", ("G",), RosterStatus.INJURED_RESERVE))
    stats = _imbalanced_stats()
    stats["ir star guard"] = PlayerStats("IR Star Guard", "T8", 14, recent_fppg=60.0, season_fppg=60.0)

    res_auto = analyze_roster_balance(
        roster=roster,
        stats_by_name=stats,
        injuries_by_name={},
        daily_playing_teams=daily_schedule,
        active_limits={"G": 2, "F": 2},
        target_roster={"G": 3, "F": 3},
        max_roster_size=6,
        include_ir=True,
        use_return_dates=False,
    )
    assert len(res_auto.players) == 6
    assert any("Guard Five" in d and "auto-dropped" in d for d in res_auto.dropped_players)
    assert any(u.name == "IR Star Guard" for u in res_auto.players)

    # Explicit manual drop of Forward One -> keeps all 6 Guards, drops Forward One
    res_manual = analyze_roster_balance(
        roster=roster,
        stats_by_name=stats,
        injuries_by_name={},
        daily_playing_teams=daily_schedule,
        active_limits={"G": 2, "F": 2},
        target_roster={"G": 3, "F": 3},
        max_roster_size=6,
        drop_queries=["Forward One"],
        include_ir=True,
        use_return_dates=False,
    )
    assert len(res_manual.players) == 6
    assert any("Forward One (manual)" in d for d in res_manual.dropped_players)
    assert all(u.name != "Forward One" for u in res_manual.players)


def test_balance_return_date_aware_keeps_dropped_player_until_ir_returns():
    # 7-day window starting 2027-01-01; IR Star Guard returns on 2027-01-05 (day index 4)
    # So days 0..3 (4 days) have the original 6 players, and on day 4..6 (3 days) IR Star Guard plays & weakest drops!
    all_teams = {"T1", "T2", "T3", "T4", "T5", "T6", "T8"}
    daily_schedule = [all_teams for _ in range(7)]

    roster = _imbalanced_roster()
    roster.entries.append(RosterEntry("g_ir", "IR Star Guard", "T8", "G", ("G",), RosterStatus.INJURED_RESERVE))
    stats = _imbalanced_stats()
    stats["ir star guard"] = PlayerStats("IR Star Guard", "T8", 14, recent_fppg=60.0, season_fppg=60.0)
    injuries = {
        "ir star guard": InjuryReport("IR Star Guard", "T8", "Out", "Knee", return_date="2027-01-05"),
    }

    res = analyze_roster_balance(
        roster=roster,
        stats_by_name=stats,
        injuries_by_name=injuries,
        daily_playing_teams=daily_schedule,
        active_limits={"G": 2, "F": 2},
        target_roster={"G": 3, "F": 3},
        max_roster_size=6,
        use_return_dates=True,
        start_date=date(2027, 1, 1),
    )

    ir_u = next(u for u in res.players if u.name == "IR Star Guard")
    g5_u = next(u for u in res.players if u.name == "Guard Five")
    # IR Star Guard only plays days 4, 5, 6 -> 3 games
    assert ir_u.scheduled_games == 3
    assert ir_u.started_games == 3
    # Guard Five was kept for days 0, 1, 2, 3 (4 days) and dropped on 2027-01-05!
    assert g5_u.scheduled_games == 4
    assert any("2027-01-05: auto-drop Guard Five" in ev for ev in res.timeline_events)
    # Counterfactual G -> F swap must target a healthy full-window Guard, NOT the late-returning IR star
    assert res.scenarios and res.scenarios[0].candidate_out_name != "IR Star Guard"


def test_balance_report_displays_player_median():
    roster = TeamRoster(
        team_id="t1",
        team_name="Median Squad",
        period=1,
        entries=[RosterEntry("g1", "Guard One", "T1", "G", ("G",), RosterStatus.ACTIVE)],
    )
    stats = {
        "guard one": PlayerStats(
            "Guard One",
            "T1",
            14,
            recent_fppg=42.0,
            recent_median_fpts=36.5,
            season_fppg=40.0,
            season_median_fpts=35.0,
        )
    }
    res = analyze_roster_balance(
        roster=roster,
        stats_by_name=stats,
        injuries_by_name={},
        daily_playing_teams=[{"T1"} for _ in range(7)],
        active_limits={"G": 1},
        target_roster={"G": 1},
    )
    assert res.players[0].median_fppg == 36.5
    report = format_balance_report(res)
    assert "Med" in report
    assert "36.5" in report
