"""Tests for Fantrax API client and player/roster normalization."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from fantrax_nba_assistant.fantrax import FantraxAPIError, FantraxAuthError, FantraxClient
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
    assert normalize_team_abbrev("GS") == "GSW"
    assert normalize_team_abbrev("PHO") == "PHX"
    assert normalize_team_abbrev("WSH") == "WAS"
    assert normalize_team_abbrev("BRK") == "BKN"


def test_get_team_rosters_merges_player_ids():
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

    client = FantraxClient(session=session)
    rosters = client.get_team_rosters("league123")
    team = rosters["t1"]

    assert team.team_name == "Dunk Dynasty"
    assert team.period == 10
    assert len(team.entries) == 2

    jokic, curry = team.entries
    assert jokic.name == "Nikola Jokic"
    assert jokic.nba_team == "DEN"
    assert jokic.roster_status == RosterStatus.ACTIVE

    assert curry.name == "Stephen Curry"
    assert curry.nba_team == "GSW"
    assert curry.eligible_positions == ("PG", "SG")
    assert curry.roster_status == RosterStatus.RESERVE


def test_private_league_raises_auth_error():
    session = MagicMock()
    session.headers = {}
    session.get.return_value = _mock_response({"error": "NotLoggedIn: league is private"})

    client = FantraxClient(session=session)
    with pytest.raises(FantraxAuthError):
        client.get_team_rosters("private_league")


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

    client = FantraxClient(session=session)
    with pytest.raises(FantraxAuthError, match="requires an API key"):
        client.get_team_rosters("league123")


def test_api_key_uses_post_json_payload():
    session = MagicMock()
    session.headers = {}
    session.post.side_effect = [
        _mock_response({"period": 10, "rosters": {"t1": {"teamName": "Squad", "rosterItems": []}}}),
        _mock_response({}),
    ]

    client = FantraxClient(api_key="my_secret_key", session=session)
    rosters = client.get_team_rosters("league123")
    assert "t1" in rosters
    first_call_kwargs = session.post.call_args_list[0].kwargs
    assert first_call_kwargs["json"] == {"leagueId": "league123", "apiKey": "my_secret_key"}


def test_find_team_roster_by_name():
    session = MagicMock()
    session.headers = {}
    session.get.side_effect = [
        _mock_response(
            {
                "period": 5,
                "rosters": {
                    "t1": {"teamName": "Splash Bros", "rosterItems": []},
                    "t2": {"teamName": "Lob City", "rosterItems": []},
                },
            }
        ),
        _mock_response({}),
    ]

    client = FantraxClient(session=session)
    roster = client.find_team_roster("lg1", team_name="splash")
    assert roster.team_id == "t1"


def test_find_team_roster_missing_raises():
    session = MagicMock()
    session.headers = {}
    session.get.side_effect = [
        _mock_response({"rosters": {"t1": {"teamName": "Splash Bros", "rosterItems": []}}}),
        _mock_response({}),
    ]
    client = FantraxClient(session=session)
    with pytest.raises(FantraxAPIError):
        client.find_team_roster("lg1", team_name="nonexistent")
