"""Tests for points-league scoring calculation and lineup swap recommendations."""

from __future__ import annotations

from fantrax_nba_assistant.analyzer import (
    analyze_lineup,
    calculate_fantasy_ppg,
    can_fill_slot,
    format_lineup_report,
    format_validation_report,
    validate_scoring,
)
from fantrax_nba_assistant.config import DEFAULT_SCORING, AnalysisConfig
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster


def test_calculate_fantasy_ppg():
    stats = PlayerStats(
        player_name="Nikola Jokic",
        nba_team="DEN",
        games_played=14,
        pts=28.0,
        reb=12.0,
        oreb=3.0,
        ast=9.0,
        stl=1.5,
        blk=0.8,
        tov=3.0,
        fg3m=1.6,
        fgm=11.0,
        fga=19.0,
        ftm=4.4,
    )
    expected = (
        28.0 * 0.66
        + 12.0 * 1.0
        + 3.0 * 1.0
        + 9.0 * 2.0
        + 1.5 * 5.0
        + 0.8 * 4.0
        - 3.0 * 2.0
        + 1.6 * 2.0
        + 11.0 * 2.0
        - 19.0 * 1.0
        + 4.4 * 0.75
    )
    assert round(calculate_fantasy_ppg(stats, DEFAULT_SCORING), 2) == round(expected, 2)


def test_validate_scoring_matches_and_flags():
    roster = TeamRoster(
        team_id="t1",
        team_name="Hoops",
        period=70,
        entries=[
            RosterEntry("p1", "Dyson Daniels", "ATL", "G", ("PG", "SG"), RosterStatus.ACTIVE, fantrax_fppg=44.61, fantrax_gp=31),
            RosterEntry("p2", "Karl-Anthony Towns", "NYK", "C", ("C",), RosterStatus.ACTIVE, fantrax_fppg=52.27, fantrax_gp=30),
            RosterEntry("p3", "Bad Weight", "LAL", "F", ("SF",), RosterStatus.ACTIVE, fantrax_fppg=30.00, fantrax_gp=20),
        ],
    )
    stats = {
        "dyson daniels": PlayerStats("Dyson Daniels", "ATL", 14, season_games_played=31, season_fppg=44.61),
        "karl anthony towns": PlayerStats("Karl-Anthony Towns", "NYK", 14, season_games_played=30, season_fppg=52.47),
        "bad weight": PlayerStats("Bad Weight", "LAL", 14, season_games_played=20, season_fppg=25.00),
    }

    rows = validate_scoring(roster, stats, tolerance_fppg=0.5)
    assert rows[0].diff_fppg == 0.0
    assert rows[0].within_tolerance
    assert rows[1].diff_fppg == 0.2
    assert rows[1].within_tolerance
    assert "TF/FF/EJ" in rows[1].note
    assert not rows[2].within_tolerance

    report = format_validation_report("Hoops", rows, tolerance_fppg=0.5)
    assert "Dual Scoring Validation: Hoops" in report
    assert "Flagged: 1" in report


def test_position_compatibility():
    assert can_fill_slot(("PG",), "PG")
    assert can_fill_slot(("PG",), "G")
    assert can_fill_slot(("PG",), "UTIL")
    assert not can_fill_slot(("PG",), "C")
    assert can_fill_slot(("PF", "C"), "F/C")
    assert can_fill_slot(("SF",), "F")


def test_analyze_lineup_flags_bench_upgrade_injured_starter_and_healthy_ir():
    roster = TeamRoster(
        team_id="t1",
        team_name="Court Vision",
        period=12,
        entries=[
            # Starter PG who is OUT
            RosterEntry("p1", "Ja Morant", "MEM", "PG", ("PG",), RosterStatus.ACTIVE),
            # Starter SG with weak recent stats and only 2 games
            RosterEntry("p2", "Malik Beasley", "DET", "SG", ("SG", "SF"), RosterStatus.ACTIVE),
            # Healthy high-scoring PG/SG on the bench with 4 games
            RosterEntry("p3", "Tyrese Maxey", "PHI", "BENCH", ("PG", "SG"), RosterStatus.RESERVE),
            # Healthy solid SG on the bench with 4 games
            RosterEntry("p4", "Derrick White", "BOS", "BENCH", ("PG", "SG"), RosterStatus.RESERVE),
            # Healthy player still left on IR
            RosterEntry("p5", "Kristaps Porzingis", "BOS", "IL", ("C", "PF"), RosterStatus.INJURED_RESERVE),
        ],
    )

    stats = {
        "ja morant": PlayerStats("Ja Morant", "MEM", 10, pts=22, reb=4, ast=8, tov=3),
        "malik beasley": PlayerStats("Malik Beasley", "DET", 14, pts=14, reb=2, ast=1, fg3m=3),
        "tyrese maxey": PlayerStats("Tyrese Maxey", "PHI", 14, pts=27, reb=4, ast=6, stl=1.5, tov=2, fg3m=3),
        "derrick white": PlayerStats("Derrick White", "BOS", 14, pts=17, reb=4, ast=5, stl=1, blk=1, tov=1.5, fg3m=3),
        "kristaps porzingis": PlayerStats("Kristaps Porzingis", "BOS", 8, pts=20, reb=7, ast=2, blk=1.8, tov=1.5, fg3m=2),
    }

    upcoming_games = {"MEM": 3, "DET": 2, "PHI": 4, "BOS": 4}
    injuries = {
        "ja morant": InjuryReport("Ja Morant", "MEM", "Out", "Shoulder soreness"),
    }

    result = analyze_lineup(
        roster=roster,
        stats_by_name=stats,
        upcoming_games_by_team=upcoming_games,
        injuries_by_name=injuries,
        scoring=DEFAULT_SCORING,
        analysis_config=AnalysisConfig(
            min_bench_upgrade_points=10.0,
            high_scorer_fppg_threshold=30.0,
        ),
    )

    assert result.has_alerts
    assert [ev.entry.name for ev in result.injured_starters] == ["Ja Morant"]
    assert [ev.entry.name for ev in result.healthy_on_ir] == ["Kristaps Porzingis"]
    assert len(result.swap_recommendations) == 2

    bench_names = {rec.bench_player.entry.name for rec in result.swap_recommendations}
    starter_names = {rec.starter_player.entry.name for rec in result.swap_recommendations}
    assert bench_names == {"Tyrese Maxey", "Derrick White"}
    assert starter_names == {"Ja Morant", "Malik Beasley"}

    report = format_lineup_report(result)
    assert "INJURED STARTERS:" in report
    assert "SUGGESTED SWAPS" in report
    assert "HEALTHY ON IR" in report
    assert "Tyrese Maxey" in report


def test_daily_auto_roster_catches_injured_starter_lower_fppg_and_open_slot():
    from fantrax_nba_assistant.analyzer import analyze_weekly_lineups, format_weekly_lineup_report

    day1 = TeamRoster(
        team_id="t1",
        team_name="itstheshoes",
        period=71,
        period_label="Tue Dec 29",
        empty_active_slots=("C",),
        entries=[
            # Failure #1: Active starter is OUT while healthy guard plays on bench
            RosterEntry(
                "p1",
                "Anthony Edwards",
                "MIN",
                "G",
                ("G",),
                RosterStatus.ACTIVE,
                opponent="@DEN Tue 9:00PM",
                has_game=True,
                fantrax_injury_status="Out",
            ),
            # Failure #2: Lower FP/G active forward while higher FP/G forward plays on bench
            RosterEntry(
                "p2",
                "Tari Eason",
                "HOU",
                "F",
                ("F",),
                RosterStatus.ACTIVE,
                opponent="@LAL Tue 10:30PM",
                has_game=True,
            ),
            # Healthy guard on bench with a game -> should replace injured Anthony Edwards
            RosterEntry(
                "p3",
                "Dyson Daniels",
                "ATL",
                "G",
                ("G",),
                RosterStatus.RESERVE,
                opponent="CHI Tue 7:00PM",
                has_game=True,
            ),
            # Higher-scoring forward on bench with a game -> should replace Tari Eason
            RosterEntry(
                "p4",
                "Julius Randle",
                "MIN",
                "F",
                ("F",),
                RosterStatus.RESERVE,
                opponent="@DEN Tue 9:00PM",
                has_game=True,
            ),
            # Center on bench with a game -> should fill empty [C] slot
            RosterEntry(
                "p5",
                "Nikola Vucevic",
                "CHI",
                "C",
                ("C",),
                RosterStatus.RESERVE,
                opponent="@ATL Tue 7:00PM",
                has_game=True,
            ),
            # High-scoring bench player WITHOUT a game today -> must NOT be recommended!
            RosterEntry(
                "p6",
                "Karl-Anthony Towns",
                "NYK",
                "C",
                ("C",),
                RosterStatus.RESERVE,
                opponent="",
                has_game=False,
            ),
        ],
    )

    stats = {
        "anthony edwards": PlayerStats("Anthony Edwards", "MIN", 14, recent_fppg=51.5),
        "tari eason": PlayerStats("Tari Eason", "HOU", 14, recent_fppg=27.7),
        "dyson daniels": PlayerStats("Dyson Daniels", "ATL", 14, recent_fppg=44.6),
        "julius randle": PlayerStats("Julius Randle", "MIN", 14, recent_fppg=36.8),
        "nikola vucevic": PlayerStats("Nikola Vucevic", "CHI", 14, recent_fppg=19.5),
        "karl anthony towns": PlayerStats("Karl-Anthony Towns", "NYK", 14, recent_fppg=52.3),
    }

    result = analyze_weekly_lineups(
        daily_rosters=[day1],
        stats_by_name=stats,
        injuries_by_name={},
        scoring=DEFAULT_SCORING,
        analysis_config=AnalysisConfig(min_daily_fppg_upgrade=2.0),
    )

    assert result.has_alerts
    issues = result.days[0].issues
    types = {i.issue_type for i in issues}
    assert types == {"OPEN_SLOT", "INJURED_STARTER", "LOWER_FPPG_STARTER"}

    # Ensure KAT (no game today) is never recommended
    recommended_bench = {i.bench_player.entry.name for i in issues if i.bench_player}
    assert "Karl-Anthony Towns" not in recommended_bench
    assert recommended_bench == {"Nikola Vucevic", "Dyson Daniels", "Julius Randle"}

    report = format_weekly_lineup_report(result)
    assert "Tue Dec 29 (P71):" in report
    assert "[OPEN SLOT] Start Nikola Vucevic" in report
    assert "[INJURED] Start Dyson Daniels" in report
    assert "[FP/G +9.1] Start Julius Randle" in report


def test_daily_auto_roster_handles_flex_slot_shuffle():
    from fantrax_nba_assistant.analyzer import analyze_daily_roster

    roster = TeamRoster(
        team_id="t1",
        team_name="Flex Test",
        period=72,
        period_label="Wed Dec 30",
        entries=[
            # Weak starter in PG slot
            RosterEntry("p1", "Weak PG", "DET", "PG", ("PG",), RosterStatus.ACTIVE, opponent="vs NYK", has_game=True),
            # Dual-eligible PG/C starter sitting in C slot
            RosterEntry("p2", "Flex Star", "DEN", "C", ("PG", "C"), RosterStatus.ACTIVE, opponent="vs LAL", has_game=True),
            # Strong pure C on bench -> cannot go straight into PG, must move Flex Star C->PG!
            RosterEntry("p3", "Big Center", "NYK", "C", ("C",), RosterStatus.RESERVE, opponent="@DET", has_game=True),
        ],
    )
    stats = {
        "weak pg": PlayerStats("Weak PG", "DET", 14, recent_fppg=18.0),
        "flex star": PlayerStats("Flex Star", "DEN", 14, recent_fppg=50.0),
        "big center": PlayerStats("Big Center", "NYK", 14, recent_fppg=42.0),
    }

    audit = analyze_daily_roster(
        roster=roster,
        stats_by_name=stats,
        injuries_by_name={},
        scoring=DEFAULT_SCORING,
        analysis_config=AnalysisConfig(min_daily_fppg_upgrade=2.0),
    )

    assert len(audit.issues) == 1
    issue = audit.issues[0]
    assert issue.issue_type == "LOWER_FPPG_STARTER"
    assert issue.bench_player is not None and issue.bench_player.entry.name == "Big Center"
    assert issue.starter_player is not None and issue.starter_player.entry.name == "Weak PG"
    assert "move Flex Star C->PG" in issue.slot_moves


def test_daily_auto_roster_skips_injured_starter_without_replacement():
    from fantrax_nba_assistant.analyzer import analyze_daily_roster

    roster = TeamRoster(
        team_id="t1",
        team_name="No Bench Test",
        period=71,
        period_label="Tue Dec 29",
        entries=[
            RosterEntry(
                "p1",
                "Jalen Johnson",
                "ATL",
                "F",
                ("F",),
                RosterStatus.ACTIVE,
                opponent="CHI Tue 7:00PM",
                has_game=True,
                fantrax_injury_status="Out",
            ),
            RosterEntry(
                "p2",
                "Kyshawn George",
                "WAS",
                "G",
                ("G",),
                RosterStatus.ACTIVE,
                opponent="@TOR Tue 7:30PM",
                has_game=True,
                fantrax_injury_status="Day-To-Day",
            ),
            # Only bench forward has NO game today
            RosterEntry("p3", "RJ Barrett", "TOR", "F", ("F",), RosterStatus.RESERVE, opponent="", has_game=False),
            # Only bench guard is ALSO Out
            RosterEntry(
                "p4",
                "Tyrese Haliburton",
                "IND",
                "G",
                ("G",),
                RosterStatus.RESERVE,
                opponent="LAC Tue 7:00PM",
                has_game=True,
                fantrax_injury_status="Out",
            ),
        ],
    )
    stats = {
        "jalen johnson": PlayerStats("Jalen Johnson", "ATL", 14, recent_fppg=40.9),
        "kyshawn george": PlayerStats("Kyshawn George", "WAS", 14, recent_fppg=35.4),
        "rj barrett": PlayerStats("RJ Barrett", "TOR", 14, recent_fppg=31.9),
        "tyrese haliburton": PlayerStats("Tyrese Haliburton", "IND", 8, recent_fppg=43.8),
    }

    audit = analyze_daily_roster(
        roster=roster,
        stats_by_name=stats,
        injuries_by_name={},
        scoring=DEFAULT_SCORING,
        analysis_config=AnalysisConfig(),
    )
    assert not audit.has_alerts
    assert audit.issues == []


def test_weekly_lineup_report_shows_median_alongside_average():
    from fantrax_nba_assistant.analyzer import analyze_weekly_lineups, format_weekly_lineup_report

    roster = TeamRoster(
        team_id="t1",
        team_name="Median Lineup",
        period=71,
        period_label="Tue Dec 29",
        entries=[
            RosterEntry("p1", "Cold Starter", "ATL", "G", ("G",), RosterStatus.ACTIVE, opponent="vs CHI", has_game=True),
            RosterEntry("p2", "Hot Bench", "BOS", "G", ("G",), RosterStatus.RESERVE, opponent="vs NYK", has_game=True),
        ],
    )
    stats = {
        "cold starter": PlayerStats("Cold Starter", "ATL", 14, recent_fppg=25.0, recent_median_fpts=22.0),
        "hot bench": PlayerStats("Hot Bench", "BOS", 14, recent_fppg=38.0, recent_median_fpts=35.5),
    }
    res = analyze_weekly_lineups(
        daily_rosters=[roster],
        stats_by_name=stats,
        injuries_by_name={},
        scoring=DEFAULT_SCORING,
        analysis_config=AnalysisConfig(min_daily_fppg_upgrade=2.0),
    )
    report = format_weekly_lineup_report(res)
    assert "38.0 FP/G, med 35.5" in report
    assert "25.0 FP/G, med 22.0" in report
