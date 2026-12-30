"""Tests for the 6-team, 3-round fantasy playoff bracket simulator (Top-2 Byes, Periods 19-21)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from fantrax_nba_assistant.cli import main
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.playoff_sim import format_playoff_sim_report, simulate_playoffs
from fantrax_nba_assistant.season_sim import MatchupPeriod, TeamStanding


def _make_six_team_league():
    """Build a deterministic 6-team playoff league where team strength & playoff schedules are clear."""
    # Teams T1..T6 mapped to NBA teams N1..N6
    specs = [
        ("t1", "Alpha One", "N1", 48.0, 18, 2, 1),
        ("t2", "Beta Two", "N2", 46.0, 16, 4, 2),
        ("t3", "Gamma Three", "N3", 40.0, 14, 6, 3),
        ("t4", "Delta Four", "N4", 36.0, 12, 8, 4),
        ("t5", "Epsilon Five", "N5", 33.0, 10, 10, 5),
        ("t6", "Zeta Six", "N6", 28.0, 8, 12, 6),
    ]
    rosters: dict[str, TeamRoster] = {}
    stats: dict[str, PlayerStats] = {}
    standings: list[TeamStanding] = []

    for tid, name, nba_t, fppg, w, losses, rank in specs:
        entries = []
        for idx, pos in enumerate(("G", "F", "C"), start=1):
            pname = f"{name} P{idx}"
            entries.append(RosterEntry(f"{tid}_{idx}", pname, nba_t, pos, (pos,), RosterStatus.ACTIVE))
            stats[pname.lower()] = PlayerStats(
                player_name=pname,
                nba_team=nba_t,
                games_played=14,
                season_games_played=30,
                season_fppg=fppg,
                season_median_fpts=fppg - 1.0,
                recent_fppg=fppg,
                recent_median_fpts=fppg - 1.0,
                std_fpts=fppg * 0.20,
            )
        rosters[tid] = TeamRoster(team_id=tid, team_name=name, period=18, entries=entries)
        standings.append(
            TeamStanding(
                team_id=tid,
                team_name=name,
                wins=w,
                losses=losses,
                total_points_for=float(w * 1500),
                rank=rank,
            )
        )

    # Playoff periods: P19 (14d), P20 (14d), P21 (14d)
    p19 = MatchupPeriod(period=19, start_date=date(2027, 3, 1), end_date=date(2027, 3, 15))
    p20 = MatchupPeriod(period=20, start_date=date(2027, 3, 15), end_date=date(2027, 3, 29))
    p21 = MatchupPeriod(period=21, start_date=date(2027, 3, 29), end_date=date(2027, 4, 12))

    # Every NBA team plays every other day in P19 & P20, and in P21 N2 gets 2 extra games over N1!
    schedule: dict[date, set[str]] = {}
    cur = date(2027, 3, 1)
    while cur < date(2027, 4, 12):
        day_idx = (cur - date(2027, 3, 1)).days
        playing = {"N1", "N2", "N3", "N4", "N5", "N6"} if day_idx % 2 == 0 else set()
        # Give Beta Two (N2) extra games on Apr 1 & Apr 3 so it edges Alpha One in P21 Finals!
        if cur in {date(2027, 4, 1), date(2027, 4, 3)}:
            playing = playing | {"N2"}
        schedule[cur] = playing
        cur += timedelta(days=1)

    return rosters, stats, standings, [p19, p20, p21], schedule


def test_simulate_playoffs_bracket_structure_byes_and_exact_probabilities():
    rosters, stats, standings, po_periods, schedule = _make_six_team_league()

    result = simulate_playoffs(
        my_team_id="t2",
        rosters=rosters,
        standings=standings,
        regular_season_periods=[],
        playoff_periods=po_periods,
        has_league_median=True,
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        active_limits={"G": 1, "F": 1, "C": 1},
        max_roster_size=3,
        seed_source="current",
        today=date(2027, 2, 25),
    )

    # Top 2 seeds get automatic Round 1 BYE (100% Semifinals probability)
    odds_by_seed = {o.seed.seed: o for o in result.team_odds}
    assert result.seeds[0].has_bye is True
    assert result.seeds[1].has_bye is True
    assert result.seeds[2].has_bye is False
    assert odds_by_seed[1].make_semis_prob == 1.0
    assert odds_by_seed[2].make_semis_prob == 1.0

    # Round 1 pairings: QF1 is #4 vs #5, QF2 is #3 vs #6
    assert len(result.round1_matchups) == 2
    assert (result.round1_matchups[0].higher_seed.seed, result.round1_matchups[0].lower_seed.seed) == (4, 5)
    assert (result.round1_matchups[1].higher_seed.seed, result.round1_matchups[1].lower_seed.seed) == (3, 6)
    assert result.round1_matchups[0].projected_winner.seed == 4
    assert result.round1_matchups[1].projected_winner.seed == 3

    # Round 2 pairings: SF1 is #1 vs #4 (winner of 4v5), SF2 is #2 vs #3 (winner of 3v6)
    assert (result.round2_projected[0].higher_seed.seed, result.round2_projected[0].lower_seed.seed) == (1, 4)
    assert (result.round2_projected[1].higher_seed.seed, result.round2_projected[1].lower_seed.seed) == (2, 3)

    # Round 3 Championship: #1 vs #2, and Beta Two (#2) wins due to extra P21 schedule volume!
    assert (result.finals_projected.higher_seed.seed, result.finals_projected.lower_seed.seed) == (1, 2)
    assert result.projected_champion.team_id == "t2"

    # Exact bracket probabilities across all 6 teams must sum to 1.0 (100%)
    total_champ_prob = sum(o.win_champ_prob for o in result.team_odds)
    assert total_champ_prob == pytest.approx(1.0, abs=0.002)

    # Verify Finals probability sums to 1.0 in each half of the bracket ({1,4,5} and {2,3,6})
    top_half_finals = sum(odds_by_seed[s].make_finals_prob for s in (1, 4, 5))
    bot_half_finals = sum(odds_by_seed[s].make_finals_prob for s in (2, 3, 6))
    assert top_half_finals == pytest.approx(1.0, abs=0.002)
    assert bot_half_finals == pytest.approx(1.0, abs=0.002)

    report = format_playoff_sim_report(result)
    assert "Playoff Bracket Simulation (Periods 19-21): Beta Two" in report
    assert "ROUND 1 — QUARTERFINALS" in report
    assert "ROUND 2 — SEMIFINALS" in report
    assert "ROUND 3 — CHAMPIONSHIP" in report
    assert "CHAMPIONSHIP ODDS" in report
    assert "PLAYOFF SCHEDULE STRENGTH" in report
    assert "YOUR PATH TO THE CHAMPIONSHIP (#2 Beta Two)" in report


def test_simulate_playoffs_custom_seeds_injuries_and_streaming_boost():
    rosters, stats, standings, po_periods, schedule = _make_six_team_league()
    # Injure Alpha One's P1 for the entire playoffs (Out with no return date)
    injuries = {
        "alpha one p1": InjuryReport("Alpha One P1", "N1", "Out", "Season-ending"),
    }
    # Give Gamma Three heavy streaming history so --model-streaming boosts its 14-day playoff scores
    claims = [{"team_id": "t3", "roster_period": 100 + i} for i in range(40)]

    result_no_stream = simulate_playoffs(
        my_team_id="t3",
        rosters=rosters,
        standings=standings,
        regular_season_periods=[],
        playoff_periods=po_periods,
        has_league_median=False,
        stats_by_name=stats,
        injuries_by_name=injuries,
        schedule_by_date=schedule,
        active_limits={"G": 1, "F": 1, "C": 1},
        max_roster_size=3,
        custom_seeds=["Beta Two", "Alpha One", "Gamma Three", "Delta Four", "Epsilon Five", "Zeta Six"],
        today=date(2027, 2, 25),
        claim_history=claims,
        model_streaming=False,
    )
    result_stream = simulate_playoffs(
        my_team_id="t3",
        rosters=rosters,
        standings=standings,
        regular_season_periods=[],
        playoff_periods=po_periods,
        has_league_median=False,
        stats_by_name=stats,
        injuries_by_name=injuries,
        schedule_by_date=schedule,
        active_limits={"G": 1, "F": 1, "C": 1},
        max_roster_size=3,
        custom_seeds=["Beta Two", "Alpha One", "Gamma Three", "Delta Four", "Epsilon Five", "Zeta Six"],
        today=date(2027, 2, 25),
        claim_history=claims,
        model_streaming=True,
    )

    assert result_no_stream.seed_source == "custom"
    assert result_no_stream.seeds[0].team_name == "Beta Two"
    assert any("Alpha One P1" in n for n in result_no_stream.playoff_injury_notes)
    assert result_stream.my_team_odds is not None and result_no_stream.my_team_odds is not None
    assert result_stream.my_team_odds.total_playoff_points > result_no_stream.my_team_odds.total_playoff_points


def test_cli_playoff_sim_smoke(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.delenv("FANTRAX_TEAM_ID", raising=False)
    monkeypatch.delenv("FANTRAX_LEAGUE_ID", raising=False)
    monkeypatch.delenv("FANTRAX_API_KEY", raising=False)
    monkeypatch.delenv("FANTRAX_COOKIE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("FANTRAX_LEAGUE_ID=lg123\nFANTRAX_TEAM_ID=t2\nFANTRAX_API_KEY=k1\n", encoding="utf-8")

    rosters, stats, standings, _, schedule = _make_six_team_league()
    mock_fantrax = MagicMock()
    mock_fantrax.uses_web_api = False
    mock_fantrax.get_league_info.return_value = {
        "rosterInfo": {"maxTotalPlayers": 3, "positionConstraints": {"G": {"maxActive": 1}, "F": {"maxActive": 1}, "C": {"maxActive": 1}}},
        "playoffs": {"firstPlayoffPeriod": 19, "lastRegularSeasonPeriod": 18, "used": True},
        "scoringPeriods": [
            {"number": 19, "startDate": "2027-03-01T19:00:00.0-0500", "endDate": "2027-03-15T18:59:59.0-0500"},
            {"number": 20, "startDate": "2027-03-15T19:00:00.0-0500", "endDate": "2027-03-29T18:59:59.0-0500"},
            {"number": 21, "startDate": "2027-03-29T19:00:00.0-0500", "endDate": "2027-04-12T18:59:59.0-0500"},
        ],
        "matchups": [],
    }
    mock_fantrax.get_nba_players.return_value = {}
    mock_fantrax.get_team_rosters.return_value = rosters
    mock_fantrax.get_standings.return_value = [
        {
            "teamId": s.team_id,
            "teamName": s.team_name,
            "points": f"{s.wins}-{s.losses}-0",
            "totalPointsFor": s.total_points_for,
            "rank": s.rank,
        }
        for s in standings
    ]

    mock_nba = MagicMock()
    mock_nba.get_recent_player_stats.return_value = stats
    mock_nba.get_season_schedule_by_date.return_value = schedule

    mock_inj = MagicMock()
    mock_inj.get_nba_injuries.return_value = {}

    with (
        patch("fantrax_nba_assistant.cli.FantraxClient", return_value=mock_fantrax),
        patch("fantrax_nba_assistant.cli.NBAStatsClient", return_value=mock_nba),
        patch("fantrax_nba_assistant.cli.InjuryClient", return_value=mock_inj),
    ):
        rc = main(["--env", str(env_file), "playoff-sim", "--seed-source", "current"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Playoff Bracket Simulation (Periods 19-21): Beta Two" in out
    assert "Projected Champion (Bracket Path): #2 Beta Two" in out
    assert "SEEDING SENSITIVITY — WHAT IF Beta Two STARTS AT SEED #1..#6?:" in out


def test_seed_sensitivity_evaluates_all_six_seeds_and_quantifies_bye_value():
    rosters, stats, standings, po_periods, schedule = _make_six_team_league()

    result = simulate_playoffs(
        my_team_id="t2",
        rosters=rosters,
        standings=standings,
        regular_season_periods=[],
        playoff_periods=po_periods,
        has_league_median=True,
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        active_limits={"G": 1, "F": 1, "C": 1},
        max_roster_size=3,
        seed_source="current",
        today=date(2027, 2, 25),
    )

    sens = result.seed_sensitivity
    assert len(sens) == 6
    assert [r.target_seed for r in sens] == [1, 2, 3, 4, 5, 6]
    # Seed #2 is the baseline projected seed -> delta == 0.0 and matches my_team_odds
    assert sens[1].is_projected_seed is True
    assert sens[1].champ_prob_delta == 0.0
    assert result.my_team_odds is not None
    assert sens[1].win_champ_prob == result.my_team_odds.win_champ_prob
    # Seeds #1 and #2 have Round 1 BYE (100% Semis), Seeds #3..#6 play Round 1
    assert sens[0].r1_opponent == "BYE"
    assert sens[1].r1_opponent == "BYE"
    assert sens[0].make_semis_prob == 1.0
    assert sens[1].make_semis_prob == 1.0
    assert all(r.r1_opponent != "BYE" for r in sens[2:])
    # Top-2 Bye seeds should yield strictly higher championship odds than non-bye seeds on average
    bye_avg = 0.5 * (sens[0].win_champ_prob + sens[1].win_champ_prob)
    no_bye_avg = sum(r.win_champ_prob for r in sens[2:]) / 4.0
    assert bye_avg > no_bye_avg
