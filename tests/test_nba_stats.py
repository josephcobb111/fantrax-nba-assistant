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
    assert jokic.season_median_fpts == 64.1
    assert jokic.recent_fppg == 68.75
    assert jokic.recent_median_fpts == 68.75


def test_median_differs_from_mean_on_skewed_game_logs():
    import pandas as pd

    from fantrax_nba_assistant.nba_stats import build_volatility_summary, score_game_logs, summarize_player_game_logs

    # Simple 1 pt per PTS scoring so FPTS == PTS: [10, 20, 90] -> mean = 40.0, median (P50) = 20.0
    logs = pd.DataFrame(
        [
            {"PLAYER_NAME": "Boom Bust", "TEAM_ABBREVIATION": "ATL", "GAME_DATE": "2026-11-01", "MIN": 30, "PTS": 10},
            {"PLAYER_NAME": "Boom Bust", "TEAM_ABBREVIATION": "ATL", "GAME_DATE": "2026-11-03", "MIN": 30, "PTS": 20},
            {"PLAYER_NAME": "Boom Bust", "TEAM_ABBREVIATION": "ATL", "GAME_DATE": "2026-11-05", "MIN": 30, "PTS": 90},
        ]
    )
    scored = score_game_logs(logs, {"PTS": 1.0})
    summary = build_volatility_summary(scored, min_games=3)
    assert summary.loc["Boom Bust", "mean_fpts"] == 40.0
    assert summary.loc["Boom Bust", "median_fpts"] == 20.0

    stats = summarize_player_game_logs(scored, lookback_games=3)
    bb = stats["boom bust"]
    assert bb.season_fppg == 40.0
    assert bb.season_median_fpts == 20.0
    assert bb.recent_fppg == 40.0
    assert bb.recent_median_fpts == 20.0


def test_espn_gamelog_parsing_and_auto_fallback_on_nba_timeout():
    import requests

    from fantrax_nba_assistant.config import DEFAULT_SCORING
    from fantrax_nba_assistant.nba_stats import extract_espn_season_oreb_profile, parse_espn_athlete_gamelog

    stats_payload = {
        "categories": [
            {
                "name": "averages",
                "labels": ["GP", "MIN", "OR", "REB", "PTS"],
                "statistics": [
                    {"season": {"displayName": "2026-27"}, "stats": ["30", "32.0", "2.0", "10.0", "20.0"]},
                ],
            }
        ]
    }
    oreb_avg, oreb_ratio = extract_espn_season_oreb_profile(stats_payload, season="2026-27")
    assert oreb_avg == 2.0
    assert oreb_ratio == 0.2

    gamelog_payload = {
        "labels": ["MIN", "FG", "FG%", "3PT", "3P%", "FT", "FT%", "REB", "AST", "BLK", "STL", "PF", "TO", "PTS"],
        "events": {
            "ev1": {"gameDate": "2026-12-26T00:00:00.000+00:00", "team": {"abbreviation": "DEN"}},
            "ev2": {"gameDate": "2026-12-28T00:00:00.000+00:00", "team": {"abbreviation": "DEN"}},
        },
        "seasonTypes": [
            {
                "displayName": "2026-27 Regular Season",
                "categories": [
                    {
                        "events": [
                            {
                                "eventId": "ev1",
                                "stats": ["35", "8-14", "57.1", "1-3", "33.3", "3-4", "75.0", "10", "8", "1", "1", "2", "2", "20"],
                            },
                            {
                                "eventId": "ev2",
                                "stats": ["--", "--", "--", "--", "--", "--", "--", "--", "--", "--", "--", "--", "--", "--"],
                            },
                        ]
                    }
                ],
            },
            {
                "displayName": "2026-27 Preseason",
                "categories": [
                    {
                        "events": [
                            {
                                "eventId": "pre1",
                                "stats": ["20", "4-8", "50.0", "0-1", "0.0", "2-2", "100.0", "5", "2", "0", "0", "1", "1", "10"],
                            },
                        ]
                    }
                ],
            },
        ],
    }

    rows = parse_espn_athlete_gamelog(
        gamelog_payload,
        player_name="Nikola Jokić",
        team_abbrev="DEN",
        season="2026-27",
        oreb_avg=oreb_avg,
        oreb_ratio=oreb_ratio,
    )
    # Only the 1 played regular-season game should remain (DNP & preseason filtered out)
    assert len(rows) == 1
    assert rows[0]["GAME_DATE"] == "2026-12-26"
    assert rows[0]["OREB"] == 2.0  # 10 REB * 0.2 ratio

    # Test automatic fallback when stats.nba.com times out
    session = MagicMock()
    session.headers = {}

    def _fake_get(url, **kwargs):
        resp = MagicMock(ok=True)
        if url.endswith("/teams"):
            resp.json.return_value = {"sports": [{"leagues": [{"teams": [{"team": {"id": "7", "abbreviation": "DEN"}}]}]}]}
        elif "/teams/7/roster" in url:
            resp.json.return_value = {"athletes": [{"id": "3112335", "fullName": "Nikola Jokic"}]}
        elif "/athletes/3112335/gamelog" in url:
            resp.json.return_value = gamelog_payload
        elif "/athletes/3112335/stats" in url:
            resp.json.return_value = stats_payload
        return resp

    session.get.side_effect = _fake_get
    client = NBAStatsClient(session=session, stats_source="auto")
    client.get_season_game_logs = MagicMock(side_effect=requests.ReadTimeout("stats.nba.com timed out"))  # type: ignore[method-assign]

    result = client.get_recent_player_stats(
        season="2026-27",
        last_n_games=14,
        scoring=DEFAULT_SCORING,
        roster_players=[("Nikola Jokic", "DEN")],
    )
    assert "nikola jokic" in result
    assert result["nikola jokic"].season_games_played == 1
    assert result["nikola jokic"].recent_fppg > 50.0
