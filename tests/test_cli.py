"""End-to-end CLI tests with mocked external API clients."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fantrax_nba_assistant.cli import main
from fantrax_nba_assistant.models import (
    InjuryReport,
    PlayerStats,
    RosterEntry,
    RosterStatus,
    TeamRoster,
)


def _sample_roster() -> TeamRoster:
    return TeamRoster(
        team_id="team1",
        team_name="Bucket Getters",
        period=9,
        entries=[
            RosterEntry("p1", "Luka Doncic", "DAL", "PG", ("PG", "SG"), RosterStatus.ACTIVE),
            RosterEntry("p2", "Jalen Brunson", "NYK", "BENCH", ("PG",), RosterStatus.RESERVE),
        ],
    )


def test_cli_lineup_check_dry_run(tmp_path: Path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "FANTRAX_LEAGUE_ID=lg123\nFANTRAX_TEAM_NAME=Bucket\nNOTIFY_CHANNEL=console\n",
        encoding="utf-8",
    )

    mock_fantrax = MagicMock()
    mock_fantrax.find_team_roster.return_value = _sample_roster()

    mock_nba = MagicMock()
    mock_nba.get_recent_player_stats.return_value = {
        "luka doncic": PlayerStats("Luka Doncic", "DAL", 14, pts=30, reb=9, ast=9),
        "jalen brunson": PlayerStats("Jalen Brunson", "NYK", 14, pts=28, reb=3, ast=7),
    }
    mock_nba.get_upcoming_game_counts.return_value = {"DAL": 3, "NYK": 4}

    mock_injuries = MagicMock()
    mock_injuries.get_nba_injuries.return_value = {
        "luka doncic": InjuryReport("Luka Doncic", "DAL", "Out", "Calf strain"),
    }

    with (
        patch("fantrax_nba_assistant.cli.FantraxClient", return_value=mock_fantrax),
        patch("fantrax_nba_assistant.cli.NBAStatsClient", return_value=mock_nba),
        patch("fantrax_nba_assistant.cli.InjuryClient", return_value=mock_injuries),
    ):
        rc = main(["--env", str(env_file), "lineup-check", "--dry-run"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Bucket Getters" in out
    assert "INJURED STARTERS:" in out
    assert "START Jalen Brunson" in out


def test_cli_doctor_lists_teams(tmp_path: Path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("FANTRAX_LEAGUE_ID=lg123\n", encoding="utf-8")

    mock_fantrax = MagicMock()
    mock_fantrax.get_team_rosters.return_value = {"team1": _sample_roster()}

    with patch("fantrax_nba_assistant.cli.FantraxClient", return_value=mock_fantrax):
        rc = main(["--env", str(env_file), "doctor"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Bucket Getters" in out
    assert "FANTRAX_TEAM_ID=team1" in out
