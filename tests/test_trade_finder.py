"""Tests for schedule-aware win-win trade proposal finder (2-for-1, 1-for-1, 2-for-2)."""

from __future__ import annotations

from datetime import date

from fantrax_nba_assistant.models import PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.trade_finder import find_trade_proposals, format_trade_finder_report


def test_trade_finder_discovers_win_win_2_for_1_consolidation_and_1_for_1_rebalance():
    # Active limits: 1 G, 1 F.
    # My team has 3 Guards (G1=44, G2=38, G3=34 -> 2 Guards stranded on bench every single day!) and 0 Forwards!
    # Opponent has 2 Forwards (Star F=52, Good F=38) and 1 weak G (14) + 1 weak F (15).
    # Waiver wire has Waiver F (32 FP/G).
    # -> Win-win 2-for-1: I give G2(38) + G3(34) = 72 for Star F(52) + add Waiver F(32), Opp drops Weak G(14):
    #    - My daily score: was 44 (G1 only, 0 F!) -> now 44 (G1) + 52 (Star F) = 96 (+52/day = +364 FP/wk!)
    #    - Opp daily score: was 14 (Weak G) + 52 (Star F) = 66 -> now 38 (G2) + 38 (Good F) = 76 (+10/day = +70 FP/wk!)
    # -> Win-win 1-for-1: I give G2(38) for Good F(38):
    #    - My daily score: 44 -> 44 + 38 = 82 (+266 FP/wk!)
    #    - Opp daily score: 14 + 52 = 66 -> 38 + 52 = 90 (+168 FP/wk!)
    my_roster = TeamRoster(
        team_id="me",
        team_name="Guard Heavy",
        period=11,
        entries=[
            RosterEntry("g1", "Guard One", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("g2", "Guard Two", "T1", "G", ("G",), RosterStatus.RESERVE),
            RosterEntry("g3", "Guard Three", "T1", "G", ("G",), RosterStatus.RESERVE),
        ],
    )
    opp_roster = TeamRoster(
        team_id="opp",
        team_name="Forward Heavy",
        period=11,
        entries=[
            RosterEntry("f1", "Star Forward", "T1", "F", ("F",), RosterStatus.ACTIVE),
            RosterEntry("f2", "Good Forward", "T1", "F", ("F",), RosterStatus.RESERVE),
            RosterEntry("og1", "Weak Guard", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("of3", "Weak Forward", "T1", "F", ("F",), RosterStatus.RESERVE),
        ],
    )
    stats = {
        "guard one": PlayerStats("Guard One", "T1", 14, season_games_played=20, season_fppg=44.0, recent_fppg=44.0),
        "guard two": PlayerStats("Guard Two", "T1", 14, season_games_played=20, season_fppg=38.0, recent_fppg=38.0),
        "guard three": PlayerStats("Guard Three", "T1", 14, season_games_played=20, season_fppg=34.0, recent_fppg=34.0),
        "star forward": PlayerStats("Star Forward", "T1", 14, season_games_played=20, season_fppg=52.0, recent_fppg=52.0),
        "good forward": PlayerStats("Good Forward", "T1", 14, season_games_played=20, season_fppg=38.0, recent_fppg=38.0),
        "weak guard": PlayerStats("Weak Guard", "T1", 14, season_games_played=20, season_fppg=14.0, recent_fppg=14.0),
        "weak forward": PlayerStats("Weak Forward", "T1", 14, season_games_played=20, season_fppg=15.0, recent_fppg=15.0),
        "waiver forward": PlayerStats("Waiver Forward", "T1", 14, season_games_played=20, season_fppg=32.0, recent_fppg=32.0),
    }
    pos_map = {"waiver forward": ("F",)}
    daily_sched = [{"T1"} for _ in range(7)]

    # Test 2-for-1 with --keep protecting Guard One
    res_21 = find_trade_proposals(
        my_team_id="me",
        all_rosters={"me": my_roster, "opp": opp_roster},
        stats_by_name=stats,
        injuries_by_name={},
        daily_playing_teams=daily_sched,
        active_limits={"G": 1, "F": 1},
        player_positions_by_name=pos_map,
        trade_type="2-for-1",
        keep_queries=["Guard One"],
        start_date=date(2026, 12, 29),
    )
    assert len(res_21.proposals) >= 1
    p = res_21.proposals[0]
    assert p.trade_type == "2-for-1"
    assert p.get_names == ("Star Forward",)
    assert "Guard One" not in p.give_names
    assert p.my_net_fp_week > 0
    assert p.opp_net_fp_week > 0
    assert p.fairness_tag == "WIN-WIN"
    assert p.waiver_add_name == "Waiver Forward"
    assert p.opp_drop_name == "Weak Guard"

    # Test 1-for-1 positional rebalance
    res_11 = find_trade_proposals(
        my_team_id="me",
        all_rosters={"me": my_roster, "opp": opp_roster},
        stats_by_name=stats,
        injuries_by_name={},
        daily_playing_teams=daily_sched,
        active_limits={"G": 1, "F": 1},
        player_positions_by_name=pos_map,
        trade_type="1-for-1",
        keep_queries=["Guard One"],
        start_date=date(2026, 12, 29),
    )
    assert len(res_11.proposals) >= 1
    p11 = res_11.proposals[0]
    assert p11.trade_type == "1-for-1"
    assert p11.fairness_tag == "WIN-WIN"
    assert p11.my_net_fp_week > 0 and p11.opp_net_fp_week > 0

    report = format_trade_finder_report(res_21)
    assert "Schedule-Aware Trade Proposal Finder: Guard Heavy" in report
    assert "WIN-WIN" in report
    assert "Star Forward" in report
