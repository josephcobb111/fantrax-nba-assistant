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
