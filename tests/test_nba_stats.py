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


def test_score_game_logs_milestone_bonuses_and_volatility():
    import pandas as pd

    from fantrax_nba_assistant.config import DEFAULT_SCORING
    from fantrax_nba_assistant.nba_stats import build_volatility_summary, score_game_logs, summarize_player_game_logs

    logs = pd.DataFrame(
        [
            # Double-double game (+4 for 2DO)
            {
                "PLAYER_NAME": "Nikola Jokić",
                "TEAM_ABBREVIATION": "DEN",
                "GAME_DATE": "2026-11-01",
                "MIN": 35,
                "PTS": 20,
                "REB": 12,
                "OREB": 3,
                "AST": 8,
                "STL": 1,
                "BLK": 1,
                "TOV": 2,
                "FG3M": 1,
                "FGM": 8,
                "FGA": 14,
                "FTM": 3,
                "FTA": 4,
            },
            # Triple-double game (+5 for 3D, mutually exclusive with 2DO)
            {
                "PLAYER_NAME": "Nikola Jokić",
                "TEAM_ABBREVIATION": "DEN",
                "GAME_DATE": "2026-11-03",
                "MIN": 38,
                "PTS": 25,
                "REB": 11,
                "OREB": 2,
                "AST": 10,
                "STL": 2,
                "BLK": 0,
                "TOV": 3,
                "FG3M": 2,
                "FGM": 10,
                "FGA": 16,
                "FTM": 3,
                "FTA": 3,
            },
            # Zero-minute DNP row should be dropped
            {
                "PLAYER_NAME": "Nikola Jokić",
                "TEAM_ABBREVIATION": "DEN",
                "GAME_DATE": "2026-11-05",
                "MIN": 0,
                "PTS": 0,
                "REB": 0,
                "OREB": 0,
                "AST": 0,
                "STL": 0,
                "BLK": 0,
                "TOV": 0,
                "FG3M": 0,
                "FGM": 0,
                "FGA": 0,
                "FTM": 0,
                "FTA": 0,
            },
        ]
    )

    scored = score_game_logs(logs, DEFAULT_SCORING)
    assert len(scored) == 2

    # Game 1: 20*0.66 + 12*1 + 3*1 + 8*2 + 1*5 + 1*4 - 2*2 + 1*2 + 8*2 - 14*1 + 3*0.75 + 4(2DO) = 59.45
    assert round(float(scored.iloc[0]["FPTS"]), 2) == 59.45
    # Game 2: 25*0.66 + 11*1 + 2*1 + 10*2 + 2*5 + 0 - 3*2 + 2*2 + 10*2 - 16*1 + 3*0.75 + 5(3D) = 68.75
    assert round(float(scored.iloc[1]["FPTS"]), 2) == 68.75

    summary = build_volatility_summary(scored, min_games=2)
    assert "Nikola Jokić" in summary.index
    assert summary.loc["Nikola Jokić", "mean_fpts"] == 64.1

    stats = summarize_player_game_logs(scored, lookback_games=1)
    jokic = stats["nikola jokic"]
    assert jokic.season_games_played == 2
    assert jokic.season_fppg == 64.1
    assert jokic.recent_fppg == 68.75
