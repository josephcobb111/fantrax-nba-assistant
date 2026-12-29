"""Tests for points-league scoring calculation and lineup swap recommendations."""

from __future__ import annotations

from fantrax_nba_assistant.analyzer import (
    analyze_lineup,
    calculate_fantasy_ppg,
    can_fill_slot,
    format_lineup_report,
)
from fantrax_nba_assistant.config import DEFAULT_SCORING, AnalysisConfig
from fantrax_nba_assistant.models import (
    InjuryReport,
    PlayerStats,
    RosterEntry,
    RosterStatus,
    TeamRoster,
)


def test_calculate_fantasy_ppg():
    stats = PlayerStats(
        player_name="Nikola Jokic",
        nba_team="DEN",
        games_played=14,
        pts=28.0,
        reb=12.0,
        ast=9.0,
        stl=1.5,
        blk=0.8,
        tov=3.0,
        fg3m=1.6,
    )
    # 28*1 + 12*1.2 + 9*1.5 + 1.5*3 + 0.8*3 - 3*1 + 1.6*0.5 = 28 + 14.4 + 13.5 + 4.5 + 2.4 - 3 + 0.8 = 60.6
    assert round(calculate_fantasy_ppg(stats, DEFAULT_SCORING), 2) == 60.6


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
