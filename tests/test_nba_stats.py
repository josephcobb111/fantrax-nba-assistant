"""Tests for NBA stats parsing and ESPN weekly schedule counting."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

from fantrax_nba_assistant.nba_stats import NBAStatsClient


def test_parse_nba_stats_rows_normalizes_names_and_teams():
    rows = [
        {
            "PLAYER_NAME": "Nikola Jokić",
            "TEAM_ABBREVIATION": "DEN",
            "GP": 14,
            "PTS": 29.5,
            "REB": 12.8,
            "AST": 10.1,
            "STL": 1.4,
            "BLK": 0.9,
            "TOV": 3.2,
            "FG3M": 2.0,
            "FGM": 11.0,
            "FGA": 19.0,
            "FTM": 5.5,
            "FTA": 6.5,
        },
        {
            "PLAYER_NAME": "Stephen Curry",
            "TEAM_ABBREVIATION": "GS",
            "GP": 12,
            "PTS": 24.0,
            "REB": 5.0,
            "AST": 6.5,
            "STL": 1.1,
            "BLK": 0.4,
            "TOV": 2.5,
            "FG3M": 4.5,
        },
    ]

    stats = NBAStatsClient.parse_nba_stats_rows(rows)
    assert "nikola jokic" in stats
    assert stats["nikola jokic"].pts == 29.5
    assert stats["nikola jokic"].nba_team == "DEN"
    assert stats["stephen curry"].nba_team == "GSW"


def test_get_upcoming_game_counts():
    session = MagicMock()
    session.headers = {}

    day1_resp = MagicMock()
    day1_resp.json.return_value = {
        "events": [
            {
                "competitions": [
                    {
                        "competitors": [
                            {"team": {"abbreviation": "GS"}},
                            {"team": {"abbreviation": "LAL"}},
                        ]
                    }
                ]
            }
        ]
    }
    day2_resp = MagicMock()
    day2_resp.json.return_value = {
        "events": [
            {
                "competitions": [
                    {
                        "competitors": [
                            {"team": {"abbreviation": "GSW"}},
                            {"team": {"abbreviation": "PHX"}},
                        ]
                    }
                ]
            }
        ]
    }
    session.get.side_effect = [day1_resp, day2_resp]

    client = NBAStatsClient(session=session)
    counts = client.get_upcoming_game_counts(start_date=date(2026, 12, 28), days=2)

    assert counts == {"GSW": 2, "LAL": 1, "PHX": 1}
