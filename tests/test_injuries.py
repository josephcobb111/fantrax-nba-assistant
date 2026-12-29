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
