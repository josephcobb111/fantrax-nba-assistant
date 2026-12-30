"""Tests for ESPN injury parsing and stateful injury-change detection."""

from __future__ import annotations

from pathlib import Path

from fantrax_nba_assistant.injuries import InjuryClient
from fantrax_nba_assistant.models import InjuryReport, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.state import InjuryStateStore, format_injury_alert


def test_parse_espn_injuries_standard_shape():
    payload = {
        "injuries": [
            {
                "id": "13",
                "displayName": "Los Angeles Lakers",
                "abbreviation": "LAL",
                "injuries": [
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-28T17:30Z",
                        "shortComment": "Davis (ankle) is listed as questionable for Monday.",
                        "details": {"type": "Ankle", "returnDate": "2026-12-29"},
                        "athlete": {
                            "displayName": "Anthony Davis",
                            "team": {"abbreviation": "LAL"},
                        },
                    }
                ],
            }
        ]
    }

    parsed = InjuryClient.parse_espn_injuries(payload)
    assert "anthony davis" in parsed
    report = parsed["anthony davis"]
    assert report.status == "Day-To-Day"
    assert report.nba_team == "LAL"
    assert report.return_date == "2026-12-29"
    assert "questionable" in report.comment


def test_parse_espn_injuries_groups_shape():
    payload = {
        "groups": [
            {
                "team": {"abbreviation": "GS"},
                "injuries": [
                    {
                        "status": "Out",
                        "injury": {
                            "shortComment": "Knee soreness",
                            "details": {"type": "Knee"},
                        },
                        "athlete": {"displayName": "Stephen Curry"},
                    }
                ],
            }
        ]
    }

    parsed = InjuryClient.parse_espn_injuries(payload)
    assert "stephen curry" in parsed
    assert parsed["stephen curry"].nba_team == "GSW"
    assert parsed["stephen curry"].status == "Out"


def test_injury_state_store_diffs_changes_without_spam(tmp_path: Path):
    state_file = tmp_path / "injury_state.json"
    store = InjuryStateStore(state_file)

    roster = TeamRoster(
        team_id="t1",
        team_name="Hoops Squad",
        period=10,
        entries=[
            RosterEntry("p1", "Anthony Davis", "LAL", "C", ("PF", "C"), RosterStatus.ACTIVE),
            RosterEntry("p2", "Kawhi Leonard", "LAC", "IL", ("SF", "PF"), RosterStatus.INJURED_RESERVE),
        ],
    )

    # First run: Davis is healthy, Kawhi is already Out on IR -> no alert spam for IR stash
    injuries_day1 = {
        "kawhi leonard": InjuryReport("Kawhi Leonard", "LAC", "Out", "Knee rehab"),
    }
    changes1 = store.detect_changes(roster, injuries_day1)
    assert changes1 == []

    # Second run: Davis gets downgraded to Questionable, Kawhi still Out -> only Davis alerts
    injuries_day2 = {
        "anthony davis": InjuryReport("Anthony Davis", "LAL", "Questionable", "Ankle soreness"),
        "kawhi leonard": InjuryReport("Kawhi Leonard", "LAC", "Out", "Knee rehab"),
    }
    changes2 = store.detect_changes(roster, injuries_day2)
    assert len(changes2) == 1
    assert changes2[0].player_name == "Anthony Davis"
    assert changes2[0].previous_status == "Healthy"
    assert changes2[0].current_status == "Questionable"

    # Third run: no status change -> no alerts
    changes3 = store.detect_changes(roster, injuries_day2)
    assert changes3 == []

    # Fourth run: Kawhi becomes healthy -> alerts!
    injuries_day4 = {
        "anthony davis": InjuryReport("Anthony Davis", "LAL", "Questionable", "Ankle soreness"),
    }
    changes4 = store.detect_changes(roster, injuries_day4)
    assert len(changes4) == 1
    assert changes4[0].player_name == "Kawhi Leonard"
    assert changes4[0].current_status == "Healthy"

    alert_text = format_injury_alert("Hoops Squad", changes4)
    assert "[IR] Kawhi Leonard (LAC): Out -> Healthy" in alert_text


def test_injury_prefers_long_comment_and_does_not_truncate():
    long_blurb = (
        "Johnson (ankle) has progressed to on-court activities and he'll be re-evaluated in 7-10 days, "
        "Brad Rowland of the Locked On Podcast Network reports. The Hawks expect him to ramp up into "
        "contact drills before returning to game action."
    )
    payload = {
        "injuries": [
            {
                "abbreviation": "ATL",
                "injuries": [
                    {
                        "status": "Out",
                        "shortComment": "Short headline only.",
                        "longComment": long_blurb,
                        "details": {"type": "Ankle", "returnDate": "2027-01-07"},
                        "athlete": {"displayName": "Jalen Johnson", "team": {"abbreviation": "ATL"}},
                    }
                ],
            }
        ]
    }

    parsed = InjuryClient.parse_espn_injuries(payload)
    assert parsed["jalen johnson"].comment == long_blurb

    from fantrax_nba_assistant.models import InjuryChange

    alert = format_injury_alert(
        "My Team",
        [
            InjuryChange(
                player_name="Jalen Johnson",
                nba_team="ATL",
                roster_status=RosterStatus.ACTIVE,
                previous_status="Healthy",
                current_status="Out",
                comment=long_blurb,
                return_date="2027-01-07",
            )
        ],
    )
    assert long_blurb in alert
    assert "..." not in alert


def test_injury_dedupes_post_game_out_to_dtd_revert_with_identical_comment(tmp_path: Path):
    """ESPN often reverts Out -> Day-To-Day overnight with the exact same blurb; suppress duplicate alerts."""
    state_file = tmp_path / "injury_state.json"
    store = InjuryStateStore(state_file)
    roster = TeamRoster(
        team_id="t1",
        team_name="Hoops Squad",
        period=11,
        entries=[RosterEntry("p1", "Tari Eason", "HOU", "F", ("F",), RosterStatus.ACTIVE)],
    )

    same_blurb = "Eason will miss Tuesday's game with a thigh issue; next chance to play is Wednesday."
    # Seed initial Day-To-Day state
    store.detect_changes(
        roster,
        {"tari eason": InjuryReport("Tari Eason", "HOU", "Day-To-Day", "Late addition to Tuesday's injury report.")},
    )

    # 1. Downgraded to Out with new blurb -> alerts
    changes_out = store.detect_changes(
        roster,
        {"tari eason": InjuryReport("Tari Eason", "HOU", "Out", same_blurb, return_date="2026-12-30")},
    )
    assert len(changes_out) == 1
    assert changes_out[0].previous_status == "Day-To-Day"
    assert changes_out[0].current_status == "Out"

    # 2. Overnight ESPN auto-revert Out -> Day-To-Day with IDENTICAL blurb -> suppressed, but state updates to Day-To-Day
    changes_revert = store.detect_changes(
        roster,
        {"tari eason": InjuryReport("Tari Eason", "HOU", "Day-To-Day", same_blurb, return_date="2026-12-30")},
    )
    assert changes_revert == []
    assert store.load()["p1"]["status"] == "Day-To-Day"

    # 3. If downgraded back to Out later, or cleared to Healthy, alerts normally
    changes_healthy = store.detect_changes(roster, {})
    assert len(changes_healthy) == 1
    assert changes_healthy[0].previous_status == "Day-To-Day"
    assert changes_healthy[0].current_status == "Healthy"

    # 4. Out -> Day-To-Day WITH a brand new blurb DOES alert
    store.detect_changes(
        roster,
        {"tari eason": InjuryReport("Tari Eason", "HOU", "Out", same_blurb)},
    )
    changes_new_blurb = store.detect_changes(
        roster,
        {"tari eason": InjuryReport("Tari Eason", "HOU", "Day-To-Day", "Eason practiced Wednesday and is questionable.")},
    )
    assert len(changes_new_blurb) == 1
    assert changes_new_blurb[0].current_status == "Day-To-Day"
