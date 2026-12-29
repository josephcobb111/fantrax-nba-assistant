"""Conftest is used to configure pytest fixtures.

Consult the pytest documentation for more details on fixtures and test setup/teardown.
"""

from __future__ import annotations

import pytest

from fantrax_nba_assistant.models import RosterEntry, RosterStatus, TeamRoster


@pytest.fixture
def sample_roster() -> TeamRoster:
    """Reusable sample NBA fantasy roster fixture."""
    return TeamRoster(
        team_id="team1",
        team_name="Bucket Getters",
        period=9,
        entries=[
            RosterEntry("p1", "Luka Doncic", "DAL", "PG", ("PG", "SG"), RosterStatus.ACTIVE),
            RosterEntry("p2", "Jalen Brunson", "NYK", "BENCH", ("PG",), RosterStatus.RESERVE),
        ],
    )
