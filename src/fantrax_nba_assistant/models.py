"""Data models for Fantrax rosters, NBA stats, injuries, and alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class RosterStatus(str, Enum):
    """Normalized Fantrax roster slot status."""

    ACTIVE = "ACTIVE"
    RESERVE = "RESERVE"
    INJURED_RESERVE = "INJURED_RESERVE"
    MINORS = "MINORS"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def from_raw(cls, raw: str | None) -> "RosterStatus":
        """Parse a raw Fantrax status string into a normalized RosterStatus."""
        if not raw:
            return cls.UNKNOWN
        normalized = raw.strip().upper().replace(" ", "_").replace("-", "_")
        mapping = {
            "ACTIVE": cls.ACTIVE,
            "ACT": cls.ACTIVE,
            "STARTER": cls.ACTIVE,
            "RESERVE": cls.RESERVE,
            "RES": cls.RESERVE,
            "BENCH": cls.RESERVE,
            "BN": cls.RESERVE,
            "INJURED_RESERVE": cls.INJURED_RESERVE,
            "INJURED": cls.INJURED_RESERVE,
            "IR": cls.INJURED_RESERVE,
            "IL": cls.INJURED_RESERVE,
            "MINORS": cls.MINORS,
            "MIN": cls.MINORS,
        }
        return mapping.get(normalized, cls.UNKNOWN)


@dataclass(frozen=True)
class PlayerInfo:
    """Master player entry from Fantrax getPlayerIds."""

    fantrax_id: str
    name: str
    team: str
    positions: tuple[str, ...] = ()
    rotowire_id: int | None = None
    stats_inc_id: int | None = None


@dataclass(frozen=True)
class RosterEntry:
    """A player slotted onto a specific Fantrax fantasy team."""

    player_id: str
    name: str
    nba_team: str
    slot_position: str
    eligible_positions: tuple[str, ...]
    roster_status: RosterStatus
    salary: float | None = None
    fantrax_fppg: float | None = None
    fantrax_total_fpts: float | None = None
    fantrax_gp: int | None = None
    opponent: str = ""
    has_game: bool | None = None
    fantrax_injury_status: str | None = None


@dataclass(frozen=True)
class TeamRoster:
    """A fantasy team and its roster for a scoring period."""

    team_id: str
    team_name: str
    period: int | None
    period_label: str = ""
    period_date: date | None = None
    entries: list[RosterEntry] = field(default_factory=list)
    empty_active_slots: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlayerStats:
    """NBA per-game box-score averages and computed fantasy scoring metrics."""

    player_name: str
    nba_team: str
    games_played: int
    pts: float = 0.0
    reb: float = 0.0
    oreb: float = 0.0
    ast: float = 0.0
    stl: float = 0.0
    blk: float = 0.0
    tov: float = 0.0
    fg3m: float = 0.0
    fgm: float = 0.0
    fga: float = 0.0
    ftm: float = 0.0
    fta: float = 0.0
    season_games_played: int | None = None
    season_fppg: float | None = None
    season_median_fpts: float | None = None
    recent_fppg: float | None = None
    recent_median_fpts: float | None = None
    std_fpts: float | None = None
    p10_fpts: float | None = None
    p90_fpts: float | None = None
    avg_min: float | None = None
    mean_fpm: float | None = None
    cv_fpts_pct: float | None = None


@dataclass(frozen=True)
class ScoringValidationRow:
    """Comparison of manual game-log fantasy PPG against Fantrax's reported FP/G."""

    player_name: str
    nba_team: str
    fantrax_gp: int | None
    manual_gp: int | None
    fantrax_fppg: float | None
    manual_fppg: float | None
    diff_fppg: float | None
    within_tolerance: bool
    note: str = ""


@dataclass(frozen=True)
class InjuryReport:
    """Current injury record for an NBA player."""

    player_name: str
    nba_team: str
    status: str  # e.g., "Out", "Day-To-Day", "Questionable", "Doubtful"
    comment: str = ""
    return_date: str | None = None
    injury_type: str | None = None
    updated_at: str | None = None


@dataclass(frozen=True)
class PlayerEvaluation:
    """Combined roster, recent fantasy PPG, schedule, and injury evaluation."""

    entry: RosterEntry
    fppg: float
    upcoming_games: int
    projected_points: float
    games_sample: int
    injury: InjuryReport | None = None
    median_fppg: float | None = None

    @property
    def is_out(self) -> bool:
        """Return True if the player is ruled Out, Suspended, IR, or Injured."""
        if not self.injury:
            return False
        return self.injury.status.strip().upper() in {"OUT", "O", "SUSPENDED", "INJ", "IR"}

    @property
    def is_questionable(self) -> bool:
        """Return True if the player is Day-To-Day, Questionable, or Doubtful."""
        if not self.injury:
            return False
        return self.injury.status.strip().upper() in {
            "DAY-TO-DAY",
            "DTD",
            "QUESTIONABLE",
            "GTD",
            "DOUBTFUL",
        }


@dataclass(frozen=True)
class SwapRecommendation:
    """Recommendation to start a bench player over a current starter."""

    bench_player: PlayerEvaluation
    starter_player: PlayerEvaluation
    projected_gain: float
    reason: str


@dataclass(frozen=True)
class LineupAuditResult:
    """Full output of a weekly/daily lineup scan."""

    team_name: str
    period: int | None
    schedule_window_days: int
    swap_recommendations: list[SwapRecommendation] = field(default_factory=list)
    high_scorers_on_bench: list[PlayerEvaluation] = field(default_factory=list)
    injured_starters: list[PlayerEvaluation] = field(default_factory=list)
    healthy_on_ir: list[PlayerEvaluation] = field(default_factory=list)
    evaluations: list[PlayerEvaluation] = field(default_factory=list)

    @property
    def has_alerts(self) -> bool:
        """Return True if the lineup audit produced at least one actionable alert."""
        return bool(self.swap_recommendations or self.high_scorers_on_bench or self.injured_starters or self.healthy_on_ir)


@dataclass(frozen=True)
class DailySwapIssue:
    """A specific auto-roster failure detected on a single scoring day."""

    issue_type: str  # "OPEN_SLOT" | "INJURED_STARTER" | "IDLE_STARTER" | "LOWER_FPPG_STARTER"
    starter_player: PlayerEvaluation | None
    bench_player: PlayerEvaluation | None
    fppg_gain: float
    reason: str
    target_slot: str = ""
    slot_moves: tuple[str, ...] = ()


@dataclass(frozen=True)
class DailyLineupAudit:
    """Lineup audit findings for a single scoring day/period."""

    period: int | None
    period_label: str
    issues: list[DailySwapIssue] = field(default_factory=list)
    evaluations: list[PlayerEvaluation] = field(default_factory=list)

    @property
    def has_alerts(self) -> bool:
        """Return True if any auto-roster issues were found on this day."""
        return bool(self.issues)


@dataclass(frozen=True)
class WeeklyLineupAuditResult:
    """Aggregated day-by-day lineup audit across a multi-day scoring window."""

    team_name: str
    days: list[DailyLineupAudit] = field(default_factory=list)
    healthy_on_ir: list[PlayerEvaluation] = field(default_factory=list)

    @property
    def has_alerts(self) -> bool:
        """Return True if any day has an auto-roster issue or a healthy player sits on IR."""
        return any(day.has_alerts for day in self.days) or bool(self.healthy_on_ir)


@dataclass(frozen=True)
class InjuryChange:
    """A detected change in a rostered player's injury status."""

    player_name: str
    nba_team: str
    roster_status: RosterStatus
    previous_status: str
    current_status: str
    comment: str = ""
    return_date: str | None = None
