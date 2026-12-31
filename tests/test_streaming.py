"""Tests for waiver-wire streaming optimizer and multi-add streaming chains."""

from __future__ import annotations

from datetime import date

from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.streaming import find_streaming_targets, format_stream_finder_report


def test_stream_finder_prefers_open_off_night_games_and_builds_2_add_chain():
    # 4-day window: Tue (day 0), Wed (day 1), Thu (day 2), Fri (day 3)
    # Active limits: 1 G, 1 F.
    # My roster has:
    #   - Star G (T1, 50 FP/G): plays Wed & Fri -> G slot is FULL on Wed/Fri, OPEN on Tue/Thu!
    #   - Star F (T1, 45 FP/G): plays Wed & Fri -> F slot is FULL on Wed/Fri, OPEN on Tue/Thu!
    #   - Weak G (T2, 15 FP/G): plays Wed only -> 0 marginal pts because Star G already fills G on Wed!
    # Free agents:
    #   - Heavy Night Trap (T1, 35 FP/G, G): plays Wed & Fri -> 0 usable games because Star G (50) blocks him!
    #   - Tue/Wed Guy (T3, 30 FP/G, G): plays Tue & Wed -> 1 usable game (Tue = +30)!
    #   - Thu Guy (T4, 32 FP/G, G): plays Thu -> 1 usable game (Thu = +32)!
    #   - Off-Night Ironman (T5, 28 FP/G, F): plays Tue & Thu -> 2 usable games (Tue + Thu = +56)!
    # Best single add = Off-Night Ironman (+56).
    # Best 2-add chain = Tue/Wed Guy on Tue (+30) -> Thu Guy on Thu (+32) = +62 net (beats +56 single add)!
    my_roster = TeamRoster(
        team_id="me",
        team_name="Stream Squad",
        period=11,
        entries=[
            RosterEntry("p1", "Star G", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("p2", "Star F", "T1", "F", ("F",), RosterStatus.ACTIVE),
            RosterEntry("p3", "Weak G", "T2", "G", ("G",), RosterStatus.RESERVE),
        ],
    )
    all_rosters = {"me": my_roster}

    stats = {
        "star g": PlayerStats("Star G", "T1", 14, season_games_played=20, recent_fppg=50.0, recent_median_fpts=49.0),
        "star f": PlayerStats("Star F", "T1", 14, season_games_played=20, recent_fppg=45.0, recent_median_fpts=44.0),
        "weak g": PlayerStats("Weak G", "T2", 14, season_games_played=20, recent_fppg=15.0, recent_median_fpts=14.0),
        "heavy night trap": PlayerStats("Heavy Night Trap", "T1", 14, season_games_played=20, recent_fppg=35.0, recent_median_fpts=34.0),
        "tue wed guy": PlayerStats("Tue Wed Guy", "T3", 14, season_games_played=20, recent_fppg=30.0, recent_median_fpts=29.0),
        "thu guy": PlayerStats("Thu Guy", "T4", 14, season_games_played=20, recent_fppg=32.0, recent_median_fpts=31.0),
        "off night ironman": PlayerStats("Off Night Ironman", "T5", 14, season_games_played=20, recent_fppg=28.0, recent_median_fpts=27.0),
        "out waiver": PlayerStats("Out Waiver", "T5", 14, season_games_played=20, recent_fppg=40.0, recent_median_fpts=40.0),
    }
    pos_map = {
        "heavy night trap": ("G",),
        "tue wed guy": ("G",),
        "thu guy": ("G",),
        "off night ironman": ("F",),
        "out waiver": ("F",),
    }
    injuries = {"out waiver": InjuryReport("Out Waiver", "T5", "Out", "Ankle")}

    window = [date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 1)]
    schedule = {
        date(2026, 12, 29): {"T3", "T5"},  # Tue (off-night)
        date(2026, 12, 30): {"T1", "T2", "T3"},  # Wed (heavy)
        date(2026, 12, 31): {"T4", "T5"},  # Thu (off-night)
        date(2027, 1, 1): {"T1"},  # Fri (heavy)
    }

    res = find_streaming_targets(
        my_roster=my_roster,
        all_rosters=all_rosters,
        stats_by_name=stats,
        injuries_by_name=injuries,
        schedule_by_date=schedule,
        window_days=window,
        active_limits={"G": 1, "F": 1},
        player_positions_by_name=pos_map,
        max_adds=2,
    )

    assert res.dropped_player_name == "Weak G"
    assert res.dropped_player_marginal_pts == 0.0
    assert res.total_open_slot_days == 4  # 2 open on Tue + 2 open on Thu

    names = [c.name for c in res.candidates]
    assert "Heavy Night Trap" not in names  # 0 usable games!
    assert "Out Waiver" not in names  # Out injured!
    assert res.candidates[0].name == "Off Night Ironman"
    assert res.candidates[0].net_fpts_added == 56.0
    assert res.candidates[0].usable_games == 2

    # 2-add chain: Tue Wed Guy (+30 on Tue) -> Thu Guy (+32 on Thu) = +62 net FPTS!
    assert len(res.chain_steps) == 2
    assert res.chain_steps[0].player_name == "Tue Wed Guy"
    assert res.chain_steps[1].player_name == "Thu Guy"
    assert res.chain_total_net_fpts == 62.0
    assert res.chain_total_usable_games == 2

    report = format_stream_finder_report(res)
    assert "Waiver Streaming Optimizer: Stream Squad" in report
    assert "OPEN ACTIVE SLOTS BY DAY:" in report
    assert "OPTIMAL 1-SLOT STREAMING CHAIN (2 adds, 2 usable games -> +62.0 net FPTS" in report


def test_stream_finder_2_slots_avoids_duplicates_and_respects_daily_limits():
    # 2-day window (Tue, Thu), limits: 2 G, 2 F.
    # Roster has 1 star G + 2 weak bench G (0 marginal pts on Wed-only team T2).
    # Opening 2 streaming spots drops both Weak G1 and Weak G2 and fills BOTH spots
    # with distinct free agents across Tue and Thu without double-counting any player!
    my_roster = TeamRoster(
        team_id="me",
        team_name="Two-Slot Squad",
        period=11,
        entries=[
            RosterEntry("p1", "Star G", "T1", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("p2", "Weak G1", "T9", "G", ("G",), RosterStatus.RESERVE),
            RosterEntry("p3", "Weak G2", "T9", "G", ("G",), RosterStatus.RESERVE),
        ],
    )
    stats = {
        "star g": PlayerStats("Star G", "T1", 14, season_games_played=20, recent_fppg=50.0, recent_median_fpts=50.0),
        "weak g1": PlayerStats("Weak G1", "T9", 14, season_games_played=20, recent_fppg=10.0, recent_median_fpts=10.0),
        "weak g2": PlayerStats("Weak G2", "T9", 14, season_games_played=20, recent_fppg=12.0, recent_median_fpts=12.0),
        "fa alpha": PlayerStats("FA Alpha", "T2", 14, season_games_played=20, recent_fppg=32.0, recent_median_fpts=32.0),
        "fa beta": PlayerStats("FA Beta", "T3", 14, season_games_played=20, recent_fppg=30.0, recent_median_fpts=30.0),
        "fa gamma": PlayerStats("FA Gamma", "T4", 14, season_games_played=20, recent_fppg=28.0, recent_median_fpts=28.0),
        "fa delta": PlayerStats("FA Delta", "T5", 14, season_games_played=20, recent_fppg=26.0, recent_median_fpts=26.0),
    }
    pos_map = {
        "fa alpha": ("F",),
        "fa beta": ("F",),
        "fa gamma": ("F",),
        "fa delta": ("F",),
    }
    window = [date(2026, 12, 29), date(2026, 12, 31)]
    schedule = {
        date(2026, 12, 29): {"T1", "T2", "T3"},  # Tue: FA Alpha (32) + FA Beta (30)
        date(2026, 12, 31): {"T1", "T4", "T5"},  # Thu: FA Gamma (28) + FA Delta (26)
    }

    res = find_streaming_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        window_days=window,
        active_limits={"G": 2, "F": 2},
        player_positions_by_name=pos_map,
        stream_slots=2,
        max_adds=4,
    )

    assert res.stream_slots == 2
    assert len(res.dropped_players) == 2
    # All 4 distinct FAs picked across 2 spots x 2 days -> 32 + 30 + 28 + 26 = +116.0 net FPTS!
    chosen_names = [st.player_name for st in res.chain_steps]
    assert len(chosen_names) == len(set(chosen_names)) == 4
    assert res.chain_total_net_fpts == 116.0
    assert res.chain_total_usable_games == 4

    report = format_stream_finder_report(res)
    assert "OPTIMAL 2-SLOT STREAMING CHAIN (4 adds, 4 usable games -> +116.0 net FPTS" in report
    assert "Spot 1" in report and "Spot 2" in report


def test_stream_finder_protects_keepers_above_waiver_cutline():
    # Waiver pool median blended FP/G is ~26.0.
    # Roster has 1 weak waiver-tier player (19.0 FP/G) and 1 keeper (34.0 FP/G) who happens to have 0 games this week!
    # Requesting --slots 2 MUST drop only Weak Guy (19.0) and protect Keeper Star (34.0) with a clear warning.
    my_roster = TeamRoster(
        team_id="me",
        team_name="Keeper Squad",
        period=11,
        entries=[
            RosterEntry("p1", "Keeper Star", "T9", "F", ("F",), RosterStatus.ACTIVE),
            RosterEntry("p2", "Weak Guy", "T1", "C", ("C",), RosterStatus.RESERVE),
        ],
    )
    stats = {
        "keeper star": PlayerStats("Keeper Star", "T9", 14, season_games_played=20, season_fppg=34.0, recent_fppg=34.0),
        "weak guy": PlayerStats("Weak Guy", "T1", 14, season_games_played=20, season_fppg=19.0, recent_fppg=19.0),
        "waiver a": PlayerStats("Waiver A", "T2", 14, season_games_played=20, season_fppg=27.0, recent_fppg=27.0),
        "waiver b": PlayerStats("Waiver B", "T3", 14, season_games_played=20, season_fppg=25.0, recent_fppg=25.0),
    }
    window = [date(2026, 12, 29), date(2026, 12, 31)]
    schedule = {date(2026, 12, 29): {"T2"}, date(2026, 12, 31): {"T3"}}

    res = find_streaming_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        window_days=window,
        active_limits={"F": 2, "C": 2},
        player_positions_by_name={"waiver a": ("F",), "waiver b": ("F",)},
        stream_slots=2,
    )

    assert res.waiver_cutline_fppg == 26.0
    assert res.stream_slots == 1  # Capped at 1 because Keeper Star is protected!
    assert [name for name, _, _ in res.dropped_players] == ["Weak Guy"]
    assert any(name == "Keeper Star" for name, _ in res.protected_keepers)
    assert any("Keeper Star" in w for w in res.drop_warnings)

    report = format_stream_finder_report(res)
    assert "Waiver-wire drop guard: <= 26.0 blended FP/G" in report
    assert "Protected keepers" in report or "protected keepers" in report


def test_parse_fxpa_claim_budget_dedupes_conditional_backup_claims():
    from fantrax_nba_assistant.fantrax import parse_fxpa_claim_budget

    roster_resp = {
        "miscData": {
            "transactionInfo": {
                "info": [
                    {"name": "Claims Remaining (Week)", "description": "Number of Claims Remaining in week", "value": 2},
                ]
            }
        }
    }
    pending_resp = {
        "tables": [
            {
                "claimTypeShort": "WW Claims",
                "claimType": "WAIVER_WIRE",
                "txSets": [
                    {
                        "txSetId": "tx1",
                        "group": 1,
                        "dateSubmittedShort": "Dec 30, 8:32 PM",
                        "dropOrMoveScorerId": "p_drop",
                        "claimScorer": {"name": "Jalen Smith"},
                        "dropOrMoveScorer": {"name": "Khaman Maluach", "scorerId": "p_drop"},
                    },
                    # Backup claim dropping the SAME player -> still only reserves 1 claim slot!
                    {
                        "txSetId": "tx2",
                        "group": 1,
                        "dateSubmittedShort": "Dec 30, 8:33 PM",
                        "dropOrMoveScorerId": "p_drop",
                        "claimScorer": {"name": "Nic Claxton"},
                        "dropOrMoveScorer": {"name": "Khaman Maluach", "scorerId": "p_drop"},
                    },
                ],
            }
        ]
    }

    parsed = parse_fxpa_claim_budget(roster_resp, pending_resp)
    assert parsed["claims_remaining"] == 2
    assert parsed["pending_claim_slots"] == 1
    assert parsed["pending_claim_names"] == ["Jalen Smith", "Nic Claxton"]
    assert parsed["pending_drop_names"] == ["Khaman Maluach"]


def test_stream_finder_enforces_weekly_claim_budget_and_pending_claims():
    """2 claims remaining - 1 pending (Jalen Smith dropping Maluach) = max 1 streaming add, excluding Jalen Smith."""
    my_roster = TeamRoster(
        team_id="me",
        team_name="Budget Squad",
        period=11,
        entries=[
            RosterEntry("p1", "Core Star", "T9", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("p2", "Khaman Maluach", "T1", "C", ("C",), RosterStatus.RESERVE),
        ],
    )
    stats = {
        "core star": PlayerStats("Core Star", "T9", 14, season_games_played=20, season_fppg=42.0, recent_fppg=42.0),
        "khaman maluach": PlayerStats("Khaman Maluach", "T1", 14, season_games_played=20, season_fppg=22.0, recent_fppg=22.0),
        "jalen smith": PlayerStats("Jalen Smith", "T2", 14, season_games_played=20, season_fppg=33.0, recent_fppg=33.0),
        "streamer a": PlayerStats("Streamer A", "T2", 14, season_games_played=20, season_fppg=27.0, recent_fppg=27.0),
        "streamer b": PlayerStats("Streamer B", "T3", 14, season_games_played=20, season_fppg=28.0, recent_fppg=28.0),
    }
    window = [date(2026, 12, 31), date(2027, 1, 2)]
    schedule = {
        date(2026, 12, 31): {"T2"},
        date(2027, 1, 2): {"T3"},
    }

    res = find_streaming_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        window_days=window,
        active_limits={"G": 2, "C": 2},
        player_positions_by_name={"jalen smith": ("C",), "streamer a": ("C",), "streamer b": ("C",)},
        claims_remaining=2,
        pending_claims_count=1,
        pending_claim_details=["Jalen Smith (drop Khaman Maluach)"],
        pending_claim_names=["Jalen Smith"],
        pending_drop_names=["Khaman Maluach"],
    )

    assert res.usable_claims == 1
    assert res.effective_max_adds == 1
    # Capped to 1 add (cannot chain Streamer A + Streamer B into 2 adds!)
    assert len(res.chain_steps) == 1
    assert res.chain_steps[0].player_name == "Streamer B"
    # Jalen Smith excluded because he is already a pending claim
    assert all(c.name != "Jalen Smith" for c in res.candidates)
    # Warns that Khaman Maluach is the drop target on the pending claim
    assert any("drop target on a pending waiver claim" in w for w in res.drop_warnings)

    report = format_stream_finder_report(res)
    assert "Weekly claim budget: 2 remaining (week) - 1 pending (Jalen Smith (drop Khaman Maluach)) = 1 usable streaming add" in report
    assert "OPTIMAL 1-SLOT STREAMING CHAIN (1 add," in report


def test_stream_finder_zero_usable_claims_blocks_chain_and_auto_drops_out_streamer():
    """Verify 0 usable claims disables chain and non-IR Out streamers below cutline are eligible drops."""
    from fantrax_nba_assistant.models import InjuryReport

    my_roster = TeamRoster(
        team_id="me",
        team_name="Zero Claims",
        period=11,
        entries=[
            RosterEntry("p1", "Core Star", "T9", "G", ("G",), RosterStatus.ACTIVE),
            RosterEntry("p2", "Injured Streamer", "T1", "C", ("C",), RosterStatus.ACTIVE),
            RosterEntry("p3", "Healthy Bench", "T1", "C", ("C",), RosterStatus.RESERVE),
        ],
    )
    stats = {
        "core star": PlayerStats("Core Star", "T9", 14, season_games_played=20, season_fppg=42.0, recent_fppg=42.0),
        "injured streamer": PlayerStats("Injured Streamer", "T1", 14, season_games_played=20, season_fppg=26.0, recent_fppg=26.0),
        "healthy bench": PlayerStats("Healthy Bench", "T1", 14, season_games_played=20, season_fppg=23.0, recent_fppg=23.0),
        "waiver opt": PlayerStats("Waiver Opt", "T2", 14, season_games_played=20, season_fppg=28.0, recent_fppg=28.0),
    }
    injuries = {"injured streamer": InjuryReport("Injured Streamer", "T1", "Out", "Ankle")}
    window = [date(2026, 12, 31), date(2027, 1, 2)]
    schedule = {date(2026, 12, 31): {"T1", "T2"}, date(2027, 1, 2): {"T1", "T2"}}

    res = find_streaming_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        stats_by_name=stats,
        injuries_by_name=injuries,
        schedule_by_date=schedule,
        window_days=window,
        active_limits={"G": 2, "C": 2},
        player_positions_by_name={"waiver opt": ("C",)},
        claims_remaining=1,
        pending_claims_count=1,
    )

    assert res.usable_claims == 0
    assert res.chain_steps == []
    assert res.dropped_player_name == "Injured Streamer"
    assert res.dropped_player_marginal_pts == 0.0
    assert any("0 usable streaming claims remaining" in w for w in res.drop_warnings)


def test_extract_locked_teams_from_scoreboard_checks_state_and_tipoff_time():
    from datetime import datetime, timezone

    from fantrax_nba_assistant.nba_stats import NBAStatsClient

    payload = {
        "events": [
            {
                "date": "2026-12-31T01:00Z",
                "status": {"type": {"state": "in"}},
                "competitions": [{"competitors": [{"team": {"abbreviation": "CHI"}}, {"team": {"abbreviation": "BOS"}}]}],
            },
            {
                # Still 'pre' in ESPN feed, but tipoff already passed relative to 02:05Z -> LOCKED
                "date": "2026-12-31T02:00Z",
                "status": {"type": {"state": "pre"}},
                "competitions": [{"competitors": [{"team": {"abbreviation": "UTAH"}}, {"team": {"abbreviation": "NY"}}]}],
            },
            {
                # Future tipoff at 03:00Z -> UNLOCKED
                "date": "2026-12-31T03:00Z",
                "status": {"type": {"state": "pre"}},
                "competitions": [{"competitors": [{"team": {"abbreviation": "GS"}}, {"team": {"abbreviation": "HOU"}}]}],
            },
        ]
    }

    locked = NBAStatsClient.extract_locked_teams_from_scoreboard(
        payload,
        now_utc=datetime(2026, 12, 31, 2, 5, tzinfo=timezone.utc),
    )
    assert locked == {"CHI", "BOS", "UTA", "NYK"}
    assert "GSW" not in locked and "HOU" not in locked


def test_stream_finder_tipoff_lock_preserves_locked_drop_points_and_blocks_locked_adds():
    """Dropping Tre Jones after CHI already tipped off tonight keeps Wed's pts and only loses Sat's game."""
    my_roster = TeamRoster(
        team_id="me",
        team_name="Late Night Squad",
        period=11,
        entries=[
            RosterEntry("p1", "Core Star", "T9", "F", ("F",), RosterStatus.ACTIVE),
            RosterEntry("p2", "Tre Jones", "CHI", "G", ("G",), RosterStatus.ACTIVE),
        ],
    )
    stats = {
        "core star": PlayerStats("Core Star", "T9", 14, season_games_played=20, season_fppg=42.0, recent_fppg=42.0),
        "tre jones": PlayerStats("Tre Jones", "CHI", 14, season_games_played=20, season_fppg=28.0, recent_fppg=28.0),
        "alex caruso": PlayerStats("Alex Caruso", "OKC", 14, season_games_played=20, season_fppg=27.0, recent_fppg=27.0),
        "locked nyk": PlayerStats("Locked NYK", "NYK", 14, season_games_played=20, season_fppg=30.0, recent_fppg=30.0),
    }
    window = [date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 2)]
    schedule = {
        date(2026, 12, 30): {"CHI", "NYK", "HOU"},  # CHI & NYK locked; HOU still open
        date(2026, 12, 31): {"OKC", "NYK"},
        date(2027, 1, 2): {"CHI", "OKC"},
    }

    res = find_streaming_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        window_days=window,
        active_limits={"G": 2, "F": 2},
        player_positions_by_name={"alex caruso": ("G",), "locked nyk": ("G",)},
        drop_query="Tre Jones",
        max_adds=1,
        locked_teams_by_date={date(2026, 12, 30): {"CHI", "NYK"}},
    )

    # Tre Jones only loses Sat 1/2 (28.0 pts), NOT tonight's already-locked Wed 12/30 game!
    assert res.dropped_player_marginal_pts == 28.0
    # Alex Caruso gets Thu + Sat = 54.0 -> net +26.0 (not -2.0!)
    caruso = next(c for c in res.candidates if c.name == "Alex Caruso")
    assert caruso.usable_games == 2
    assert caruso.net_fpts_added == 26.0
    # Locked NYK cannot be added for tonight's Wed game -> only 1 game (Thu 12/31), net +2.0
    locked_nyk = next(c for c in res.candidates if c.name == "Locked NYK")
    assert locked_nyk.usable_games == 1
    assert locked_nyk.net_fpts_added == 2.0
    assert "Tipoff lock" in res.locked_games_note

    # When ALL games today are locked, Wed 12/30 is skipped completely
    res_all_locked = find_streaming_targets(
        my_roster=my_roster,
        all_rosters={"me": my_roster},
        stats_by_name=stats,
        injuries_by_name={},
        schedule_by_date=schedule,
        window_days=window,
        window_label="P11: Dec 30-Jan 2",
        active_limits={"G": 2, "F": 2},
        player_positions_by_name={"alex caruso": ("G",), "locked nyk": ("G",)},
        drop_query="Tre Jones",
        max_adds=1,
        locked_teams_by_date={date(2026, 12, 30): {"CHI", "NYK", "HOU"}},
    )
    assert res_all_locked.start_date == date(2026, 12, 31)
    assert res_all_locked.window_label == "P11: Dec 31-Jan 2"
    assert "Skipped Wed 12/30" in res_all_locked.locked_games_note
