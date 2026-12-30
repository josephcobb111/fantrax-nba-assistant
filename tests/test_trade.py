"""Tests for fantasy basketball trade assessor, uneven replacement logic, and counter-offers."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from fantrax_nba_assistant.cli import main
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.trade import evaluate_trade, format_trade_report, resolve_player_name


def _sample_stats() -> dict[str, PlayerStats]:
    return {
        "james harden": PlayerStats(
            "James Harden",
            "CLE",
            14,
            season_games_played=31,
            season_fppg=39.78,
            recent_fppg=42.80,
            mean_fpm=1.172,
            p10_fpts=22.8,
            p90_fpts=57.9,
            cv_fpts_pct=35.7,
        ),
        "dylan harper": PlayerStats(
            "Dylan Harper",
            "SAS",
            14,
            season_games_played=27,
            season_fppg=33.68,
            recent_fppg=32.57,
            mean_fpm=1.124,
            p10_fpts=19.3,
            p90_fpts=47.7,
            cv_fpts_pct=41.0,
        ),
        "pascal siakam": PlayerStats(
            "Pascal Siakam",
            "IND",
            14,
            season_games_played=30,
            season_fppg=36.16,
            recent_fppg=32.86,
            mean_fpm=1.149,
            p10_fpts=21.1,
            p90_fpts=50.7,
            cv_fpts_pct=34.8,
        ),
        "tyler herro": PlayerStats(
            "Tyler Herro",
            "MIL",
            14,
            season_games_played=27,
            season_fppg=34.11,
            recent_fppg=34.10,
            mean_fpm=1.036,
            p10_fpts=12.8,
            p90_fpts=55.8,
            cv_fpts_pct=58.4,
        ),
        "amen thompson": PlayerStats(
            "Amen Thompson",
            "HOU",
            14,
            season_games_played=30,
            season_fppg=39.50,
            recent_fppg=41.00,
            mean_fpm=1.25,
            p10_fpts=24.0,
            p90_fpts=56.0,
            cv_fpts_pct=30.0,
        ),
        "shai gilgeous alexander": PlayerStats(
            "Shai Gilgeous-Alexander",
            "OKC",
            14,
            season_games_played=32,
            season_fppg=54.00,
            recent_fppg=55.00,
            mean_fpm=1.55,
            p10_fpts=38.0,
            p90_fpts=70.0,
            cv_fpts_pct=22.0,
        ),
    }


def _sample_rosters() -> dict[str, TeamRoster]:
    return {
        "my_team": TeamRoster(
            team_id="my_team",
            team_name="itstheshoes",
            period=70,
            entries=[
                RosterEntry("p1", "James Harden", "CLE", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p2", "Dylan Harper", "SAS", "G", ("G",), RosterStatus.RESERVE),
                RosterEntry("p3", "Bench Guard", "DET", "G", ("G",), RosterStatus.RESERVE, fantrax_fppg=25.0),
                RosterEntry("p4", "Bench Big", "CHI", "C", ("C",), RosterStatus.RESERVE, fantrax_fppg=21.0),
            ],
        ),
        "david": TeamRoster(
            team_id="david",
            team_name="davidn13",
            period=70,
            entries=[
                RosterEntry("p5", "Pascal Siakam", "IND", "F", ("F",), RosterStatus.ACTIVE),
                RosterEntry("p6", "Tyler Herro", "MIL", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p7", "Amen Thompson", "HOU", "F", ("F",), RosterStatus.ACTIVE),
                RosterEntry("p8", "Shai Gilgeous-Alexander", "OKC", "G", ("G",), RosterStatus.ACTIVE),
            ],
        ),
    }


def test_evaluate_2_for_2_trade_declines_and_suggests_counters():
    stats = _sample_stats()
    rosters = _sample_rosters()
    injuries = {"pascal siakam": InjuryReport("Pascal Siakam", "IND", "Day-To-Day", "Personal reasons")}

    assessment = evaluate_trade(
        give_queries=["Harden", "Harper"],
        get_queries=["Siakam", "Herro"],
        stats_by_name=stats,
        injuries_by_name=injuries,
        rosters=rosters,
        my_team_id="my_team",
        pos_limits={"G": 4, "F": 4, "C": 2},
        include_counters=True,
    )

    assert assessment.verdict == "DECLINE"
    assert assessment.season_delta == -3.19
    assert assessment.recent_delta == -8.41
    assert assessment.best_player_name == "James Harden"
    assert assessment.best_player_side == "GIVE"
    assert assessment.partner_team_name == "davidn13"
    assert assessment.pos_before["G"] == 3
    assert assessment.pos_after["G"] == 2
    assert assessment.pos_after["F"] == 1
    assert any("Volatility risk on Tyler Herro" in r for r in assessment.reasons)
    assert any("Injury watch on incoming Pascal Siakam" in r for r in assessment.reasons)

    # Should suggest swapping Herro for Amen Thompson or a 2-for-1 for SGA
    assert len(assessment.counters) >= 1
    counter_get_sets = {frozenset(c.get_names) for c in assessment.counters}
    assert frozenset({"Pascal Siakam", "Amen Thompson"}) in counter_get_sets

    report = format_trade_report(assessment)
    assert "Trade Assessment with davidn13: DECLINE" in report
    assert "SUGGESTED COUNTERS (davidn13):" in report


def test_evaluate_2_for_1_consolidation_uses_replacement_fppg():
    stats = _sample_stats()
    rosters = _sample_rosters()

    assessment = evaluate_trade(
        give_queries=["James Harden", "Dylan Harper"],
        get_queries=["Shai Gilgeous-Alexander"],
        stats_by_name=stats,
        injuries_by_name={},
        rosters=rosters,
        my_team_id="my_team",
        replacement_fppg=25.0,
    )

    # Raw season: 54.0 - 73.46 = -19.46; adjusted with +25.0 open slot = +5.54 -> STRONG ACCEPT
    assert assessment.adjusted_season_delta == 5.54
    assert assessment.best_player_side == "GET"
    assert assessment.verdict == "STRONG ACCEPT"


def test_resolve_player_name_missing_raises():
    with pytest.raises(ValueError, match="Could not find player"):
        resolve_player_name("Totally Fake Player", _sample_stats())


def test_cli_trade_check(tmp_path: Path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("FANTRAX_LEAGUE_ID=lg123\nFANTRAX_TEAM_ID=my_team\nFANTRAX_API_KEY=k1\n", encoding="utf-8")

    mock_fantrax = MagicMock()
    mock_fantrax.uses_web_api = False
    mock_fantrax.get_league_info.return_value = {"rosterInfo": {"positionConstraints": {"G": {"maxActive": 4}}}}
    mock_fantrax.get_team_rosters.return_value = _sample_rosters()

    mock_nba = MagicMock()
    mock_nba.get_recent_player_stats.return_value = _sample_stats()

    mock_inj = MagicMock()
    mock_inj.get_nba_injuries.return_value = {}

    with (
        patch("fantrax_nba_assistant.cli.FantraxClient", return_value=mock_fantrax),
        patch("fantrax_nba_assistant.cli.NBAStatsClient", return_value=mock_nba),
        patch("fantrax_nba_assistant.cli.InjuryClient", return_value=mock_inj),
    ):
        rc = main(
            [
                "--env",
                str(env_file),
                "trade-check",
                "--give",
                "Harden,Harper",
                "--get",
                "Siakam,Herro",
                "--counters",
            ]
        )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Trade Assessment with davidn13: DECLINE" in out
    assert "Amen Thompson" in out


def test_evaluate_3_for_2_suggests_best_healthy_waiver_pickups_and_resolves_og():
    stats = _sample_stats()
    stats["og anunoby"] = PlayerStats(
        "OG Anunoby",
        "NYK",
        14,
        season_games_played=30,
        season_fppg=36.0,
        recent_fppg=37.0,
        mean_fpm=1.08,
        p10_fpts=20.0,
        p90_fpts=52.0,
        cv_fpts_pct=33.0,
    )
    stats["bogdan bogdanovic"] = PlayerStats(
        "Bogdan Bogdanovic",
        "ATL",
        14,
        season_games_played=25,
        season_fppg=22.0,
        recent_fppg=21.0,
    )
    # Unrostered healthy free agent on waivers
    stats["waiver gem"] = PlayerStats(
        "Waiver Gem",
        "ORL",
        14,
        season_games_played=28,
        season_fppg=31.0,
        recent_fppg=33.0,
        mean_fpm=1.05,
        p10_fpts=18.0,
        p90_fpts=45.0,
        cv_fpts_pct=32.0,
    )
    # Unrostered injured Out free agent (must be skipped!)
    stats["injured waiver"] = PlayerStats(
        "Injured Waiver",
        "MIA",
        14,
        season_games_played=20,
        season_fppg=40.0,
        recent_fppg=40.0,
    )

    rosters = _sample_rosters()
    rosters["my_team"].entries.append(RosterEntry("p9", "Nikola Vucevic", "CHI", "C", ("C",), RosterStatus.ACTIVE, fantrax_fppg=15.34))
    rosters["david"].entries.append(RosterEntry("p10", "OG Anunoby", "NYK", "F", ("F",), RosterStatus.ACTIVE))
    stats["nikola vucevic"] = PlayerStats(
        "Nikola Vucevic",
        "CHI",
        14,
        season_games_played=28,
        season_fppg=15.34,
        recent_fppg=19.50,
    )

    injuries = {"injured waiver": InjuryReport("Injured Waiver", "MIA", "Out", "Ankle")}
    pos_map = {"waiver gem": ("G",), "bogdan bogdanovic": ("G",)}

    assessment = evaluate_trade(
        give_queries=["Harden", "Harper", "Vucevic"],
        get_queries=["Amen Thompson", "OG"],
        stats_by_name=stats,
        injuries_by_name=injuries,
        rosters=rosters,
        my_team_id="my_team",
        pos_limits={"G": 4, "F": 4, "C": 2},
        player_positions_by_name=pos_map,
    )

    # "OG" must resolve cleanly to OG Anunoby (not Bogdan Bogdanovic)
    assert [p.name for p in assessment.get_players] == ["Amen Thompson", "OG Anunoby"]
    # Top waiver pickup must be Waiver Gem (NOT Injured Waiver)
    assert assessment.waiver_pickups[0].name == "Waiver Gem"
    assert all(p.name != "Injured Waiver" for p in assessment.waiver_pickups)
    assert assessment.waiver_pickups[0].positions == ("G",)

    # Adjusted season delta uses Waiver Gem's actual 31.0 season FP/G
    expected_raw = round((39.50 + 36.0) - (39.78 + 33.68 + 15.34), 2)
    assert assessment.season_delta == expected_raw
    assert assessment.adjusted_season_delta == round(expected_raw + 31.0, 2)
    # Positional shift includes Waiver Gem (G): gave 2G + 1C, got 2F + added 1G -> G net -1, F net +2, C net -1
    assert assessment.pos_after["G"] == assessment.pos_before["G"] - 1
    assert assessment.pos_after["F"] == assessment.pos_before.get("F", 0) + 2
    assert assessment.pos_after["C"] == assessment.pos_before["C"] - 1

    report = format_trade_report(assessment)
    assert "+ADD  Waiver Gem" in report
    assert "incl. +Waiver Gem" in report
    assert "TOP WAIVER PICKUPS TO EVEN OUT TRADE (1 open slot):" in report


def test_evaluate_1_for_2_suggests_drop_candidates():
    stats = _sample_stats()
    rosters = _sample_rosters()

    assessment = evaluate_trade(
        give_queries=["James Harden"],
        get_queries=["Pascal Siakam", "Tyler Herro"],
        stats_by_name=stats,
        injuries_by_name={},
        rosters=rosters,
        my_team_id="my_team",
    )

    # Weakest non-IR bench player on my_team is Bench Big (21.0 FP/G, C)
    assert assessment.drop_candidates[0].name == "Bench Big"
    assert assessment.adjusted_season_delta == round((36.16 + 34.11) - 39.78 - 21.0, 2)
    assert assessment.pos_after["C"] == assessment.pos_before["C"] - 1
    report = format_trade_report(assessment)
    assert "after dropping Bench Big" in report
    assert "SUGGESTED DROP CANDIDATES (1 slot needed):" in report


def test_counters_never_downgrade_already_favorable_trade():
    stats = _sample_stats()
    stats["weak partner player"] = PlayerStats(
        "Weak Partner Player",
        "IND",
        14,
        season_games_played=25,
        season_fppg=20.0,
        recent_fppg=18.0,
    )
    stats["waiver gem"] = PlayerStats(
        "Waiver Gem",
        "ORL",
        14,
        season_games_played=28,
        season_fppg=30.0,
        recent_fppg=30.0,
    )
    rosters = _sample_rosters()
    rosters["my_team"].entries.append(RosterEntry("p9", "Bench C", "CHI", "C", ("C",), RosterStatus.ACTIVE))
    stats["bench c"] = PlayerStats("Bench C", "CHI", 14, season_games_played=25, season_fppg=15.0, recent_fppg=15.0)
    rosters["david"].entries.append(RosterEntry("p10", "Weak Partner Player", "IND", "F", ("F",), RosterStatus.RESERVE))

    assessment = evaluate_trade(
        give_queries=["Harden", "Harper", "Bench C"],
        get_queries=["Shai Gilgeous-Alexander", "Amen Thompson"],
        stats_by_name=stats,
        injuries_by_name={},
        rosters=rosters,
        my_team_id="my_team",
        include_counters=True,
    )

    assert assessment.verdict == "STRONG ACCEPT"
    # Must NOT suggest downgrading Amen Thompson to Weak Partner Player
    assert assessment.counters == []


def test_trade_report_tracks_and_displays_median_delta():
    stats = {
        "boom player": PlayerStats(
            "Boom Player",
            "ATL",
            14,
            season_games_played=20,
            season_fppg=40.0,
            season_median_fpts=32.0,
            recent_fppg=40.0,
            recent_median_fpts=32.0,
        ),
        "steady player": PlayerStats(
            "Steady Player",
            "BOS",
            14,
            season_games_played=20,
            season_fppg=39.0,
            season_median_fpts=39.5,
            recent_fppg=39.0,
            recent_median_fpts=39.5,
        ),
    }
    assessment = evaluate_trade(
        give_queries=["Boom Player"],
        get_queries=["Steady Player"],
        stats_by_name=stats,
        injuries_by_name={},
    )
    assert assessment.season_delta == -1.0
    assert assessment.median_delta == 7.5
    report = format_trade_report(assessment)
    assert "Med" in report
    assert "+7.50 Med(P50)" in report


def test_trade_context_simulation_exposes_isolation_vs_roster_fit_divergence():
    """Equal-FP/G 1-for-1 trade is TOSS-UP in isolation but STRONG ACCEPT in active-slot context."""
    stats = {
        "guard a": PlayerStats("Guard A", "BOS", 14, season_games_played=25, season_fppg=40.0, recent_fppg=40.0),
        "guard b": PlayerStats("Guard B", "BOS", 14, season_games_played=25, season_fppg=33.0, recent_fppg=33.0),
        "forward x": PlayerStats("Forward X", "NYK", 14, season_games_played=25, season_fppg=40.0, recent_fppg=40.0),
        "forward y": PlayerStats("Forward Y", "NYK", 14, season_games_played=25, season_fppg=33.0, recent_fppg=33.0),
    }
    rosters = {
        "my_team": TeamRoster(
            team_id="my_team",
            team_name="GuardHeavy",
            period=70,
            entries=[
                RosterEntry("p1", "Guard A", "BOS", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p2", "Guard B", "BOS", "G", ("G",), RosterStatus.RESERVE),
            ],
        ),
        "opp_team": TeamRoster(
            team_id="opp_team",
            team_name="ForwardHeavy",
            period=70,
            entries=[
                RosterEntry("p3", "Forward X", "NYK", "F", ("F",), RosterStatus.ACTIVE),
                RosterEntry("p4", "Forward Y", "NYK", "F", ("F",), RosterStatus.RESERVE),
            ],
        ),
    }
    # Both BOS and NYK play every other day across 14 days (7 games each) with 1G / 1F active slots
    schedule = [{"BOS", "NYK"} if i % 2 == 0 else set() for i in range(14)]

    assessment = evaluate_trade(
        give_queries=["Guard B"],
        get_queries=["Forward Y"],
        stats_by_name=stats,
        injuries_by_name={},
        rosters=rosters,
        my_team_id="my_team",
        pos_limits={"G": 1, "F": 1},
        daily_playing_teams=schedule,
        near_term_days=14,
        start_date=date(2026, 12, 29),
    )

    # Isolation: identical 33.0 FP/G players
    assert assessment.season_delta == 0.0
    assert assessment.verdict == "FAIR / TOSS-UP"

    # Context: Guard B was benched 0/7 behind Guard A, while Forward Y starts 7/7 -> huge gain for both teams
    assert len(assessment.context_simulations) == 2
    nt = assessment.context_simulations[0]
    assert nt.my_team.net_fp_week > 100.0
    assert nt.partner_team is not None
    assert nt.partner_team.net_fp_week > 100.0
    assert nt.my_team.outgoing_starts == [("Guard B", 0, 7)]
    assert nt.my_team.incoming_starts == [("Forward Y", 7, 7)]
    assert assessment.contextual_verdict == "STRONG ACCEPT"
    assert any("Isolation vs. context divergence" in r for r in assessment.reasons)

    report = format_trade_report(assessment)
    assert "(Stats) | STRONG ACCEPT (Roster & Schedule Context)" in report
    assert "ROSTER & SCHEDULE CONTEXT" in report
    assert "Guard B 0/7  ->  Forward Y 7/7" in report


def test_trade_context_simulation_handles_ir_return_auto_drop_and_uneven_waiver_add():
    """Verify IR activation auto-drop enforces roster cap and 2-for-1 includes waiver add + partner drop."""
    stats = {
        "star g": PlayerStats("Star G", "BOS", 14, season_games_played=25, season_fppg=50.0, recent_fppg=50.0),
        "mid g": PlayerStats("Mid G", "BOS", 14, season_games_played=25, season_fppg=32.0, recent_fppg=32.0),
        "weak g": PlayerStats("Weak G", "BOS", 14, season_games_played=25, season_fppg=20.0, recent_fppg=20.0),
        "ir g": PlayerStats("IR G", "BOS", 14, season_games_played=20, season_fppg=42.0, recent_fppg=42.0),
        "elite f": PlayerStats("Elite F", "NYK", 14, season_games_played=25, season_fppg=46.0, recent_fppg=46.0),
        "opp f": PlayerStats("Opp F", "NYK", 14, season_games_played=25, season_fppg=30.0, recent_fppg=30.0),
        "opp bench": PlayerStats("Opp Bench", "NYK", 14, season_games_played=25, season_fppg=18.0, recent_fppg=18.0),
        "waiver f": PlayerStats("Waiver F", "LAL", 14, season_games_played=25, season_fppg=28.0, recent_fppg=28.0),
    }
    rosters = {
        "my_team": TeamRoster(
            team_id="my_team",
            team_name="MyTeam",
            period=70,
            entries=[
                RosterEntry("p1", "Star G", "BOS", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p2", "Mid G", "BOS", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p3", "Weak G", "BOS", "G", ("G",), RosterStatus.RESERVE),
                RosterEntry("p4", "IR G", "BOS", "G", ("G",), RosterStatus.INJURED_RESERVE),
            ],
        ),
        "opp_team": TeamRoster(
            team_id="opp_team",
            team_name="OppTeam",
            period=70,
            entries=[
                RosterEntry("p5", "Elite F", "NYK", "F", ("F",), RosterStatus.ACTIVE),
                RosterEntry("p6", "Opp F", "NYK", "F", ("F",), RosterStatus.ACTIVE),
                RosterEntry("p7", "Opp Bench", "NYK", "F", ("F",), RosterStatus.RESERVE),
            ],
        ),
    }
    injuries = {
        "ir g": InjuryReport("IR G", "BOS", "Out", "Returning soon", return_date="2027-01-05"),
    }
    pos_map = {
        "star g": ("G",),
        "mid g": ("G",),
        "weak g": ("G",),
        "ir g": ("G",),
        "elite f": ("F",),
        "opp f": ("F",),
        "opp bench": ("F",),
        "waiver f": ("F",),
    }
    schedule = [{"BOS", "NYK", "LAL"} for _ in range(14)]

    assessment = evaluate_trade(
        give_queries=["Mid G", "Weak G"],
        get_queries=["Elite F"],
        stats_by_name=stats,
        injuries_by_name=injuries,
        rosters=rosters,
        my_team_id="my_team",
        pos_limits={"G": 1, "F": 2},
        player_positions_by_name=pos_map,
        daily_playing_teams=schedule,
        near_term_days=14,
        max_roster_size=3,
        start_date=date(2026, 12, 29),
    )

    assert len(assessment.context_simulations) == 2
    nt = assessment.context_simulations[0]
    assert nt.my_team.waiver_adds == ["Waiver F"]
    assert nt.partner_team is not None
    assert any("Opp Bench" in d for d in nt.partner_team.auto_drops)
    # In steady-state healthy (cap=3), my_team drops Weak G? Weak G is protected (outgoing), so cap stays legal
    ss = assessment.context_simulations[1]
    assert sum(ss.my_team.roster_counts_before.values()) == 3
    assert sum(ss.my_team.roster_counts_after.values()) == 3
