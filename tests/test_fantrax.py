"""Tests for Fantrax API client (both fxea developer API and fxpa web API)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fantrax_nba_assistant.fantrax import FantraxAPIError, FantraxAuthError, FantraxClient, parse_fxea_scoring_weights
from fantrax_nba_assistant.models import RosterStatus
from fantrax_nba_assistant.normalize import format_display_name, normalize_player_name, normalize_team_abbrev


def _mock_response(json_data=None, status_code=200, text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = text
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def test_name_and_team_normalization():
    assert format_display_name("Jokic, Nikola") == "Nikola Jokic"
    assert normalize_player_name("Nikola Jokić") == "nikola jokic"
    assert normalize_player_name("Jokic, Nikola") == "nikola jokic"
    assert normalize_player_name("P.J. Washington Jr.") == "pj washington"
    assert normalize_player_name("Jaren Jackson Jr.") == "jaren jackson"
    assert normalize_player_name("Day'Ron Sharpe") == normalize_player_name("DayRon Sharpe")
    assert normalize_player_name("Kel'el Ware") == normalize_player_name("Kelel Ware")
    assert normalize_player_name("De'Aaron Fox") == normalize_player_name("DeAaron Fox")
    assert normalize_team_abbrev("GS") == "GSW"
    assert normalize_team_abbrev("PHO") == "PHX"
    assert normalize_team_abbrev("WSH") == "WAS"
    assert normalize_team_abbrev("BRK") == "BKN"


def test_get_team_rosters_fxea_merges_player_ids():
    session = MagicMock()
    session.headers = {}
    session.get.side_effect = [
        _mock_response(
            {
                "period": 10,
                "rosters": {
                    "t1": {
                        "teamName": "Dunk Dynasty",
                        "rosterItems": [
                            {"id": "p1", "position": "C", "status": "ACTIVE"},
                            {"id": "p2", "position": "BENCH", "status": "RESERVE"},
                        ],
                    }
                },
            }
        ),
        _mock_response(
            {
                "p1": {
                    "fantraxId": "p1",
                    "name": "Jokic, Nikola",
                    "team": "DEN",
                    "position": "C",
                },
                "p2": {
                    "fantraxId": "p2",
                    "name": "Curry, Stephen",
                    "team": "GS",
                    "position": "PG,SG",
                },
            }
        ),
    ]

    league_info = {
        "rosterInfo": {"positionConstraints": {"C": {"maxActive": 2}}},
        "rosterPeriods": [{"number": 10, "startDate": "2026-12-28T15:00:00.0-0500"}],
        "playerInfo": {"p1": {"eligiblePos": "C"}, "p2": {"eligiblePos": "G"}},
    }
    client = FantraxClient(api_key="dev_key", session=session)
    rosters = client.get_team_rosters("league123", league_info=league_info)
    team = rosters["t1"]

    assert team.team_name == "Dunk Dynasty"
    assert team.period == 10
    assert team.period_label == "Mon Dec 28"
    assert team.empty_active_slots == ("C",)
    assert len(team.entries) == 2

    jokic, curry = team.entries
    assert jokic.name == "Nikola Jokic"
    assert jokic.nba_team == "DEN"
    assert jokic.roster_status == RosterStatus.ACTIVE

    assert curry.name == "Stephen Curry"
    assert curry.nba_team == "GSW"
    assert curry.eligible_positions == ("G",)
    assert curry.roster_status == RosterStatus.RESERVE
    assert session.get.call_args_list[0].kwargs["params"] == {"leagueId": "league123", "apiKey": "dev_key"}


def test_parse_fxea_scoring_weights():
    league_info = {
        "scoringSystem": {
            "scoringCategories": {
                "PLAYER": {
                    "PTS": {"Default": "points0.66"},
                    "ST": {"Default": "points5"},
                    "TO": {"Default": "points-2"},
                    "3PTM": {"Default": "points2"},
                    "2DO": {"Default": "points4"},
                }
            }
        }
    }
    weights = parse_fxea_scoring_weights(league_info)
    assert weights == {"PTS": 0.66, "STL": 5.0, "TOV": -2.0, "FG3M": 2.0, "2DO": 4.0}


def test_fxpa_not_logged_in_raises_auth_error():
    session = MagicMock()
    session.headers = {}
    session.post.return_value = _mock_response(
        {
            "pageError": {"onScreen": False, "code": "WARNING_NOT_LOGGED_IN", "forceReload": False},
            "responses": [{"pageError": {"code": "WARNING_NOT_LOGGED_IN"}}],
        }
    )

    client = FantraxClient(session=session)
    assert client.uses_web_api
    with pytest.raises(FantraxAuthError, match="WARNING_NOT_LOGGED_IN"):
        client.list_teams("vleltsk2mvbnh0ay")


def test_fxpa_list_teams_and_get_roster():
    session = MagicMock()
    session.headers = {}
    session.post.side_effect = [
        # list_teams call
        _mock_response(
            {
                "responses": [
                    {
                        "data": {
                            "fantasyTeams": [
                                {"id": "t1", "name": "Splash Bros"},
                                {"id": "t2", "name": "Lob City"},
                            ]
                        }
                    }
                ]
            }
        ),
        # get_team_roster_fxpa batched call
        _mock_response(
            {
                "responses": [
                    {
                        "data": {
                            "positionMap": {
                                "101": {"shortName": "PG"},
                                "102": {"shortName": "SG"},
                                "999": {"shortName": "Res"},
                            }
                        }
                    },
                    {
                        "data": {
                            "allObjs": {
                                "1": {"name": "Active"},
                                "2": {"name": "Reserve"},
                                "3": {"name": "Inj Res"},
                            }
                        }
                    },
                    {
                        "data": {
                            "displayedSelections": {"displayedPeriod": "12"},
                            "tables": [
                                {
                                    "rows": [
                                        {
                                            "posId": "101",
                                            "statusId": "1",
                                            "scorer": {
                                                "scorerId": "p1",
                                                "name": "Stephen Curry",
                                                "teamShortName": "GS",
                                                "posShortNames": "PG,SG",
                                            },
                                        },
                                        {
                                            "posId": "999",
                                            "statusId": "2",
                                            "scorer": {
                                                "scorerId": "p2",
                                                "name": "Tyrese Maxey",
                                                "teamShortName": "PHI",
                                                "posShortNames": "PG,SG",
                                            },
                                        },
                                    ]
                                }
                            ],
                        }
                    },
                ]
            }
        ),
    ]

    client = FantraxClient(cookie="JSESSIONID=abc", session=session)
    roster = client.find_team_roster("vleltsk2mvbnh0ay", team_name="splash")

    assert roster.team_id == "t1"
    assert roster.team_name == "Splash Bros"
    assert roster.period == 12
    assert len(roster.entries) == 2

    curry, maxey = roster.entries
    assert curry.name == "Stephen Curry"
    assert curry.nba_team == "GSW"
    assert curry.slot_position == "PG"
    assert curry.roster_status == RosterStatus.ACTIVE
    assert curry.eligible_positions == ("PG", "SG")

    assert maxey.name == "Tyrese Maxey"
    assert maxey.roster_status == RosterStatus.RESERVE


def test_missing_api_key_warning_dict_raises_auth_error():
    session = MagicMock()
    session.headers = {}
    session.get.return_value = _mock_response(
        {
            "error": {
                "onScreen": False,
                "code": "WARNING",
                "message": "This API requires an API key. Request one at https://www.fantrax.com/developer",
            }
        }
    )

    client = FantraxClient(api_key="invalid_key", session=session)
    with pytest.raises(FantraxAuthError, match="requires an API key"):
        client.get_team_rosters("league123")


def test_find_team_roster_missing_raises():
    session = MagicMock()
    session.headers = {}
    session.post.return_value = _mock_response({"responses": [{"data": {"fantasyTeams": [{"id": "t1", "name": "Splash Bros"}]}}]})
    client = FantraxClient(cookie="JSESSIONID=abc", session=session)
    with pytest.raises(FantraxAPIError):
        client.find_team_roster("lg1", team_name="nonexistent")
