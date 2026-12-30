"""Tests for rest-of-season matchup simulation, playoff standings, and upgrade sensitivity."""

from __future__ import annotations

from datetime import date

from fantrax_nba_assistant.fantrax import parse_fxea_matchups, parse_fxea_scoring_periods
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.season_sim import (
    MatchupPeriod,
    TeamStanding,
    format_season_sim_report,
    parse_standings,
    simulate_remaining_season,
)


def test_parse_fxea_scoring_periods_matchups_and_standings():
    league_info = {
        "playoffs": {"lastRegularSeasonPeriod": 2, "firstPlayoffPeriod": 3},
        "scoringPeriods": [
            {"number": 1, "startDate": "2027-01-04T19:00:00.0-0500", "endDate": "2027-01-11T18:59:59.0-0500"},
            {"number": 2, "startDate": "2027-01-11T19:00:00.0-0500", "endDate": "2027-01-18T11:59:59.0-0500"},
            {"number": 3, "startDate": "2027-01-18T12:00:00.0-0500", "endDate": "2027-02-01T18:59:59.0-0500"},
        ],
        "matchups": [
            {
                "period": 1,
                "matchupList": [
                    {"away": {"id": "t1", "name": "Team A"}, "home": {"id": "t2", "name": "Team B"}},
                    {"away": {"id": "t1", "name": "Team A"}, "home": {}},
                    {"away": {"id": "t2", "name": "Team B"}, "home": {}},
                ],
            },
            {
                "period": 3,
                "matchupList": [
                    {"away": {"TBD": True}, "home": {"TBD": True}},
                ],
            },
        ],
    }

    sp = parse_fxea_scoring_periods(league_info)
    assert sp[1] == (date(2027, 1, 4), date(2027, 1, 11))

    matchups, has_median, last_reg = parse_fxea_matchups(league_info)
    assert last_reg == 2
    assert has_median is True
    assert matchups == {1: [("t1", "t2")]}

    standings = parse_standings(
        [
            {"teamId": "t1", "teamName": "Team A", "points": "16-4-0", "totalPointsFor": 13500.5, "rank": 2, "gamesBack": 2.0},
        ]
    )
    assert standings[0].wins == 16
    assert standings[0].losses == 4
    assert standings[0].games_played == 20


def test_season_sim_accounts_for_injury_return_dates_median_and_sensitivity():
    # Two remaining 2-day periods:
    # Period 11 (Jan 4-5): My star Guard is on IR returning Jan 11 (misses P11, plays P12!).
    #   - P11: My healthy guard (40 FP/G x 2 = 80) + weak guard (15 x 2 = 30) = 110 vs Opp (60 x 2 = 120) -> Loss by -10!
    #   - P12 (Jan 11-12): My IR star (50 FP/G) returns and auto-drops weak guard (15) to stay at cap=2!
    #     My lineup: 40 + 50 = 90 x 2 = 180 vs Opp (60 x 2 = 120) -> Win by +60!
    # Notice: a +50 FP/wk (~+14.3 pts over 2 days) upgrade flips P11 (-10 -> +4.3)!
    rosters = {
        "me": TeamRoster(
            team_id="me",
            team_name="My Squad",
            period=11,
            entries=[
                RosterEntry("p1", "Healthy Star", "T1", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p2", "Weak Filler", "T1", "G", ("G",), RosterStatus.ACTIVE),
                RosterEntry("p3", "Returning IR Star", "T1", "G", ("G",), RosterStatus.INJURED_RESERVE),
            ],
        ),
        "opp": TeamRoster(
            team_id="opp",
            team_name="Rival Squad",
            period=11,
            entries=[
                RosterEntry("o1", "Opp Star", "T1", "G", ("G",), RosterStatus.ACTIVE),
            ],
        ),
    }

    stats = {
        "healthy star": PlayerStats(
            "Healthy Star", "T1", 14, season_fppg=40.0, recent_fppg=40.0, season_median_fpts=39.0, recent_median_fpts=39.0, std_fpts=8.0
        ),
        "weak filler": PlayerStats(
            "Weak Filler", "T1", 14, season_fppg=15.0, recent_fppg=15.0, season_median_fpts=14.0, recent_median_fpts=14.0, std_fpts=4.0
        ),
        "returning ir star": PlayerStats(
            "Returning IR Star",
            "T1",
            14,
            season_fppg=50.0,
            recent_fppg=50.0,
            season_median_fpts=49.0,
            recent_median_fpts=49.0,
            std_fpts=9.0,
        ),
        "opp star": PlayerStats(
            "Opp Star", "T1", 14, season_fppg=60.0, recent_fppg=60.0, season_median_fpts=58.0, recent_median_fpts=58.0, std_fpts=10.0
        ),
    }

    injuries = {
        "returning ir star": InjuryReport("Returning IR Star", "T1", "Out", "Ankle", return_date="2027-01-11"),
    }

    periods = [
        MatchupPeriod(period=11, start_date=date(2027, 1, 4), end_date=date(2027, 1, 6), h2h_pairs=(("me", "opp"),)),
        MatchupPeriod(period=12, start_date=date(2027, 1, 11), end_date=date(2027, 1, 13), h2h_pairs=(("me", "opp"),)),
    ]
    schedule = {
        date(2027, 1, 4): {"T1"},
        date(2027, 1, 5): {"T1"},
        date(2027, 1, 11): {"T1"},
        date(2027, 1, 12): {"T1"},
    }
    standings = [
        TeamStanding("me", "My Squad", wins=10, losses=2, total_points_for=5000.0, rank=1),
        TeamStanding("opp", "Rival Squad", wins=8, losses=4, total_points_for=4800.0, rank=2),
    ]

    result = simulate_remaining_season(
        my_team_id="me",
        rosters=rosters,
        standings=standings,
        periods=periods,
        has_league_median=True,
        stats_by_name=stats,
        injuries_by_name=injuries,
        schedule_by_date=schedule,
        active_limits={"G": 2},
        max_roster_size=2,
        fppg_source="blended",
        playoff_spots=1,
        close_margin_threshold=20.0,
        today=date(2027, 1, 4),
    )

    assert len(result.forecasts) == 2
    p11, p12 = result.forecasts
    assert p11.my_points == 110.0
    assert p11.opp_points == 120.0
    assert p11.margin == -10.0
    assert p11.is_close is True

    # In P12 Returning IR Star activates and Weak Filler auto-drops -> 40+50 = 90/day x 2 = 180!
    assert p12.my_points == 180.0
    assert p12.opp_points == 120.0
    assert p12.margin == 60.0
    assert p12.is_close is False

    # +50 FP/wk over a 2-day period = +14.29 pts -> flips P11 (-10 -> +4.29)
    sens_50 = next(s for s in result.sensitivity if s.delta_fp_week == 50.0)
    assert sens_50.h2h_wins_flipped == 1
    assert sens_50.flipped_periods == (11,)

    report = format_season_sim_report(result)
    assert "Rest-of-Season Matchup Simulation: My Squad" in report
    assert "ROSTER DECISION SENSITIVITY" in report
    assert "PROJECTED FINAL REGULAR-SEASON STANDINGS" in report
    assert "BIGGEST MOVERS (CURRENT -> PROJECTED RANK):" in report
    assert "Returning IR Star" in report


def test_season_sim_tracks_biggest_movers_and_playoff_flips():
    # Team B starts #2 (OUT of 1-spot playoff) at 5-5, Team A starts #1 (IN) at 6-4.
    # Over 2 remaining H2H periods Team B sweeps Team A -> B jumps #2 -> #1 (+1, climbs into Playoffs),
    # A falls #1 -> #2 (-1, drops out of Playoffs).
    rosters = {
        "a": TeamRoster("a", "Fading Leader", 11, entries=[RosterEntry("p1", "Mid Player", "T1", "G", ("G",), RosterStatus.ACTIVE)]),
        "b": TeamRoster("b", "Surging Underdog", 11, entries=[RosterEntry("p2", "Mega Star", "T1", "G", ("G",), RosterStatus.ACTIVE)]),
    }
    stats = {
        "mid player": PlayerStats("Mid Player", "T1", 14, season_fppg=20.0, recent_fppg=20.0, std_fpts=5.0),
        "mega star": PlayerStats("Mega Star", "T1", 14, season_fppg=60.0, recent_fppg=60.0, std_fpts=8.0),
    }
    periods = [
        MatchupPeriod(11, date(2027, 1, 4), date(2027, 1, 5), (("a", "b"),)),
        MatchupPeriod(12, date(2027, 1, 11), date(2027, 1, 12), (("a", "b"),)),
    ]
    schedule = {date(2027, 1, 4): {"T1"}, date(2027, 1, 11): {"T1"}}
    standings = [
        TeamStanding("a", "Fading Leader", wins=6, losses=4, total_points_for=1000.0, rank=1),
        TeamStanding("b", "Surging Underdog", wins=5, losses=5, total_points_for=950.0, rank=2),
    ]

    res = simulate_remaining_season(
        my_team_id="b",
        rosters=rosters,
        standings=standings,
        periods=periods,
        has_league_median=False,
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        active_limits={"G": 1},
        playoff_spots=1,
        today=date(2027, 1, 4),
    )

    by_id = {s.team_id: s for s in res.standings}
    assert by_id["b"].current_rank == 2
    assert by_id["b"].projected_rank == 1
    assert by_id["b"].rank_change == 1
    assert by_id["a"].current_rank == 1
    assert by_id["a"].projected_rank == 2
    assert by_id["a"].rank_change == -1

    report = format_season_sim_report(res)
    assert "UP   Surging Underdog: #2 -> #1 (+1 | 5-5 -> 7-5) [climbs into Playoffs!]" in report
    assert "DOWN Fading Leader: #1 -> #2 (-1 | 6-4 -> 6-6) [drops out of Playoffs!]" in report


def test_season_sim_streaming_profiles_and_model_streaming_lift():
    rosters = {
        "a": TeamRoster("a", "Passive Team", 11, entries=[RosterEntry("p1", "Solid Player", "T1", "G", ("G",), RosterStatus.ACTIVE)]),
        "b": TeamRoster("b", "Heavy Streamer", 11, entries=[RosterEntry("p2", "Slightly Less", "T1", "G", ("G",), RosterStatus.ACTIVE)]),
    }
    stats = {
        "solid player": PlayerStats("Solid Player", "T1", 14, season_fppg=40.0, recent_fppg=40.0, std_fpts=5.0),
        "slightly less": PlayerStats("Slightly Less", "T1", 14, season_fppg=35.0, recent_fppg=35.0, std_fpts=5.0),
    }
    # 7-day period with 2 games for T1 -> Static: Team A 80 vs Team B 70 (-10 for B)
    periods = [MatchupPeriod(11, date(2027, 1, 4), date(2027, 1, 11), (("a", "b"),))]
    schedule = {date(2027, 1, 4): {"T1"}, date(2027, 1, 6): {"T1"}}
    standings = [
        TeamStanding("a", "Passive Team", wins=6, losses=4, total_points_for=1000.0, rank=1),
        TeamStanding("b", "Heavy Streamer", wins=5, losses=5, total_points_for=950.0, rank=2),
    ]
    # 10 completed periods -> Team B has 40 claims (4.0/wk = HEAVY, +72 FP/wk), Team A has 0 (PASSIVE)
    claims = [{"team_id": "b", "team_name": "Heavy Streamer", "roster_period": 60 + (i % 12)} for i in range(40)]

    res_obs = simulate_remaining_season(
        my_team_id="b",
        rosters=rosters,
        standings=standings,
        periods=periods,
        has_league_median=False,
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        active_limits={"G": 1},
        claim_history=claims,
        model_streaming=False,
        today=date(2027, 1, 4),
    )
    assert res_obs.forecasts[0].margin == -10.0
    assert res_obs.streaming_profiles[0].activity_tier == "HEAVY"
    assert res_obs.streaming_profiles[0].claims_per_week == 4.0
    assert "LEAGUE STREAMING ACTIVITY" in format_season_sim_report(res_obs)

    # With --model-streaming, Team B gets +72 FP/wk lift -> flips -10 into +62!
    res_mod = simulate_remaining_season(
        my_team_id="b",
        rosters=rosters,
        standings=standings,
        periods=periods,
        has_league_median=False,
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        active_limits={"G": 1},
        claim_history=claims,
        model_streaming=True,
        today=date(2027, 1, 4),
    )
    assert res_mod.modeled_streaming is True
    assert res_mod.forecasts[0].margin == 62.0
