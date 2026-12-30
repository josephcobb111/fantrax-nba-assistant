"""Rest-of-season matchup simulator, playoff tracker, and roster-upgrade sensitivity analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from statistics import median
from typing import Any

from fantrax_nba_assistant.balance import SimPlayer, _match_day_optimal, _parse_iso_date
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name

_DEFAULT_ACTIVE_LIMITS: dict[str, int] = {"G": 4, "F": 4, "C": 2}

_HARD_OUT_STATUSES = {"OUT", "O", "SUSPENDED", "INJ", "IR"}
_SOFT_INJURY_STATUSES = {"DAY-TO-DAY", "DTD", "QUESTIONABLE", "GTD", "DOUBTFUL"}
_DEFAULT_STD_RATIO = 0.35
_EST_NET_FPTS_PER_CLAIM = 18.0
_MAX_MODELED_CLAIMS_PER_WEEK = 5.0


@dataclass(frozen=True)
class ManagerStreamingProfile:
    """Historical waiver/FA claim cadence and streaming activity tier for one manager."""

    team_id: str
    team_name: str
    total_claims: int
    claims_per_week: float
    recent_claims_14d: int
    activity_tier: str  # "HEAVY" | "ACTIVE" | "MODERATE" | "PASSIVE"
    est_stream_boost_fp_week: float


@dataclass(frozen=True)
class TeamStanding:
    """Current regular-season standing for one fantasy team."""

    team_id: str
    team_name: str
    wins: int
    losses: int
    ties: int = 0
    total_points_for: float = 0.0
    rank: int = 0
    games_back: float = 0.0

    @property
    def games_played(self) -> int:
        """Total decisions played so far (H2H + League Median if enabled)."""
        return self.wins + self.losses + self.ties


@dataclass(frozen=True)
class MatchupPeriod:
    """One regular-season scoring period and its scheduled head-to-head pairings."""

    period: int
    start_date: date
    end_date: date  # exclusive end date (start of next period)
    h2h_pairs: tuple[tuple[str, str], ...] = ()

    @property
    def game_dates(self) -> list[date]:
        """Return every calendar game day belonging to this scoring period."""
        if self.end_date <= self.start_date:
            return [self.start_date]
        n_days = (self.end_date - self.start_date).days
        return [self.start_date + timedelta(days=offset) for offset in range(n_days)]

    @property
    def label(self) -> str:
        """Human-readable date range label (e.g. 'Dec 28-Jan 3')."""
        last_day = self.game_dates[-1]
        return f"{self.start_date.strftime('%b')} {self.start_date.day}-{last_day.strftime('%b')} {last_day.day}"


@dataclass(frozen=True)
class _SimRosterPlayer:
    """Internal per-player simulation state including game-level variance and median."""

    sim_player: SimPlayer
    std_fpts: float
    median_fppg: float


@dataclass(frozen=True)
class TeamWeekProjection:
    """Simulated optimal-lineup scoring projection for one team in one matchup period."""

    team_id: str
    team_name: str
    period: int
    projected_points: float
    projected_median_points: float
    std_dev: float
    games_started: int
    games_benched: int
    injured_games_missed: int


@dataclass(frozen=True)
class MatchupForecast:
    """Projected head-to-head (and optional League Median) outcome for one remaining period."""

    period: int
    period_label: str
    days_in_period: int
    opponent_id: str
    opponent_name: str
    my_points: float
    my_median_points: float
    opp_points: float
    opp_median_points: float
    margin: float
    median_margin: float
    win_prob: float
    my_games_started: int
    opp_games_started: int
    my_injured_missed: int
    opp_injured_missed: int
    is_close: bool
    has_league_median: bool = False
    league_median_points: float = 0.0
    league_median_margin: float = 0.0
    league_median_win_prob: float = 0.0
    my_std_dev: float = 0.0
    opp_std_dev: float = 0.0
    opp_claims_per_week: float | None = None
    opp_stream_tier: str = ""


@dataclass(frozen=True)
class ProjectedStanding:
    """Projected end-of-regular-season standing for one team."""

    team_id: str
    team_name: str
    is_my_team: bool
    current_wins: int
    current_losses: int
    current_ties: int
    proj_add_wins: int
    proj_add_losses: int
    proj_add_ties: int
    projected_wins: int
    projected_losses: int
    projected_ties: int
    expected_wins: float
    projected_points_for: float
    projected_rank: int
    makes_playoffs: bool
    current_rank: int = 0
    rank_change: int = 0
    claims_per_week: float | None = None
    stream_tier: str = ""


@dataclass(frozen=True)
class SensitivityPoint:
    """Impact of improving your team's weekly output by +delta_fp_week across remaining matchups."""

    delta_fp_week: float
    h2h_wins_flipped: int
    median_wins_flipped: int
    expected_wins_gained: float
    flipped_periods: tuple[int, ...] = ()


@dataclass(frozen=True)
class SeasonSimulationResult:
    """Full rest-of-season matchup forecast, playoff projection, and sensitivity report."""

    my_team_id: str
    my_team_name: str
    fppg_source: str
    playoff_spots: int
    close_margin_threshold: float
    has_league_median: bool
    remaining_periods_count: int
    current_wins: int
    current_losses: int
    current_ties: int
    proj_h2h_wins: int
    proj_h2h_losses: int
    proj_median_wins: int
    proj_median_losses: int
    projected_final_wins: int
    projected_final_losses: int
    projected_final_ties: int
    expected_final_wins: float
    projected_seed: int
    games_above_playoff_cutline: float
    close_matchup_count: int
    forecasts: list[MatchupForecast] = field(default_factory=list)
    standings: list[ProjectedStanding] = field(default_factory=list)
    sensitivity: list[SensitivityPoint] = field(default_factory=list)
    my_injury_notes: list[str] = field(default_factory=list)
    opponent_injury_notes: list[str] = field(default_factory=list)
    streaming_profiles: list[ManagerStreamingProfile] = field(default_factory=list)
    modeled_streaming: bool = False


def parse_record_string(raw: str) -> tuple[int, int, int]:
    """Parse a Fantrax 'W-L-T' or 'W-L' record string into (wins, losses, ties)."""
    parts = [p.strip() for p in str(raw or "").split("-") if p.strip()]
    try:
        wins = int(parts[0]) if len(parts) >= 1 else 0
        losses = int(parts[1]) if len(parts) >= 2 else 0
        ties = int(parts[2]) if len(parts) >= 3 else 0
        return wins, losses, ties
    except ValueError:
        return 0, 0, 0


def parse_standings(raw_standings: list[dict[str, Any]]) -> list[TeamStanding]:
    """Convert Fantrax getStandings rows into typed TeamStanding objects."""
    standings: list[TeamStanding] = []
    for row in raw_standings:
        tid = str(row.get("teamId") or "").strip()
        if not tid:
            continue
        wins, losses, ties = parse_record_string(str(row.get("points") or ""))
        standings.append(
            TeamStanding(
                team_id=tid,
                team_name=str(row.get("teamName") or tid).strip(),
                wins=wins,
                losses=losses,
                ties=ties,
                total_points_for=float(row.get("totalPointsFor") or 0.0),
                rank=int(row.get("rank") or 0),
                games_back=float(row.get("gamesBack") or 0.0),
            )
        )
    return standings


def build_streaming_profiles(
    claim_history: list[dict[str, Any]],
    *,
    active_team_ids: set[str],
    team_names: dict[str, str],
    completed_periods: int,
) -> dict[str, ManagerStreamingProfile]:
    """Summarize each active team's season waiver/FA claim cadence and streaming tier."""
    weeks = max(1, completed_periods)
    max_roster_period = max(
        (int(c["roster_period"]) for c in claim_history if c.get("roster_period") is not None),
        default=0,
    )
    recent_cutoff = max(0, max_roster_period - 14)

    total_by_tid: dict[str, int] = {tid: 0 for tid in active_team_ids}
    recent_by_tid: dict[str, int] = {tid: 0 for tid in active_team_ids}
    for claim in claim_history:
        tid = str(claim.get("team_id") or "").strip()
        if tid not in total_by_tid:
            continue
        total_by_tid[tid] += 1
        rp = claim.get("roster_period")
        if rp is not None and int(rp) > recent_cutoff:
            recent_by_tid[tid] += 1

    profiles: dict[str, ManagerStreamingProfile] = {}
    for tid in active_team_ids:
        total = total_by_tid[tid]
        per_wk = round(total / weeks, 1)
        if per_wk >= 3.0:
            tier = "HEAVY"
        elif per_wk >= 1.5:
            tier = "ACTIVE"
        elif per_wk >= 0.5:
            tier = "MODERATE"
        else:
            tier = "PASSIVE"
        est_boost = round(min(per_wk, _MAX_MODELED_CLAIMS_PER_WEEK) * _EST_NET_FPTS_PER_CLAIM, 1)
        profiles[tid] = ManagerStreamingProfile(
            team_id=tid,
            team_name=team_names.get(tid, tid),
            total_claims=total,
            claims_per_week=per_wk,
            recent_claims_14d=recent_by_tid[tid],
            activity_tier=tier,
            est_stream_boost_fp_week=est_boost,
        )
    return profiles


def _normal_win_prob(margin: float, std_dev: float) -> float:
    if std_dev <= 0:
        if margin > 0:
            return 1.0
        if margin < 0:
            return 0.0
        return 0.5
    z = margin / (std_dev * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def _resolve_player_metrics(
    stats: PlayerStats | None,
    fantrax_fppg: float | None,
    fppg_source: str,
) -> tuple[float, float, float]:
    """Return (expected_fppg, median_fppg, std_fpts) for a player."""
    src = fppg_source.strip().lower()
    season_avg = stats.season_fppg if (stats and stats.season_fppg is not None) else None
    recent_avg = stats.recent_fppg if (stats and stats.recent_fppg is not None) else None
    season_med = stats.season_median_fpts if (stats and stats.season_median_fpts is not None) else None
    recent_med = stats.recent_median_fpts if (stats and stats.recent_median_fpts is not None) else None

    if src == "season":
        fppg = season_avg if season_avg is not None else (recent_avg if recent_avg is not None else (fantrax_fppg or 0.0))
        med = season_med if season_med is not None else (recent_med if recent_med is not None else fppg)
    elif src == "recent":
        fppg = recent_avg if recent_avg is not None else (season_avg if season_avg is not None else (fantrax_fppg or 0.0))
        med = recent_med if recent_med is not None else (season_med if season_med is not None else fppg)
    else:
        # "blended" (default for multi-month rest-of-season projection: 50% season + 50% recent)
        if season_avg is not None and recent_avg is not None:
            fppg = 0.5 * season_avg + 0.5 * recent_avg
        elif season_avg is not None:
            fppg = season_avg
        elif recent_avg is not None:
            fppg = recent_avg
        else:
            fppg = fantrax_fppg or 0.0

        if season_med is not None and recent_med is not None:
            med = 0.5 * season_med + 0.5 * recent_med
        elif season_med is not None:
            med = season_med
        elif recent_med is not None:
            med = recent_med
        else:
            med = fppg

    std_val = stats.std_fpts if (stats and stats.std_fpts is not None and stats.std_fpts > 0) else (fppg * _DEFAULT_STD_RATIO)
    return round(fppg, 2), round(med, 2), round(std_val, 2)


def _build_team_sim_roster(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    *,
    sim_start: date,
    sim_end: date,
    max_roster_size: int | None,
    fppg_source: str,
    explicit_drops: set[str] | None = None,
) -> tuple[list[_SimRosterPlayer], list[str]]:
    """Build return-date-aware roster players with automatic IR activation and roster-cap drops."""
    players: list[_SimRosterPlayer] = []
    notes: list[str] = []

    for entry in roster.entries:
        name_key = normalize_player_name(entry.name)
        stats = stats_by_name.get(name_key)
        injury = injuries_by_name.get(name_key)

        fppg, med_fppg, std_fpts = _resolve_player_metrics(stats, entry.fantrax_fppg, fppg_source)
        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (stats.nba_team if stats else "")

        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        inj_status = (injury.status if injury else (entry.fantrax_injury_status or "")).strip().upper()
        is_hard_out = inj_status in _HARD_OUT_STATUSES
        is_soft_inj = inj_status in _SOFT_INJURY_STATUSES
        ret_date = _parse_iso_date(injury.return_date if injury else None)

        if is_ir:
            if ret_date is not None and ret_date <= sim_end:
                eff_ret = max(ret_date, sim_start)
                if fppg <= 0:
                    notes.append(f"{entry.name} ({roster.team_name}): IR est. return {eff_ret.isoformat()} (0 GP — excluded)")
                    continue
                sp = SimPlayer(
                    name=entry.name,
                    nba_team=nba_team,
                    primary_pos=primary,
                    eligible_positions=eligible,
                    fppg=fppg,
                    median_fppg=med_fppg,
                    is_ir=True,
                    is_out=False,
                    available_from=eff_ret,
                )
                players.append(_SimRosterPlayer(sim_player=sp, std_fpts=std_fpts, median_fppg=med_fppg))
                notes.append(f"{entry.name} ({roster.team_name}, {fppg:.1f} FP/G): returns from IR on {eff_ret.isoformat()}")
            else:
                if fppg > 0:
                    notes.append(f"{entry.name} ({roster.team_name}, {fppg:.1f} FP/G): on IR with no return date (assumed out)")
            continue

        if fppg <= 0:
            continue

        if is_hard_out:
            if ret_date is not None and ret_date <= sim_end:
                eff_ret = max(ret_date, sim_start)
                sp = SimPlayer(
                    name=entry.name,
                    nba_team=nba_team,
                    primary_pos=primary,
                    eligible_positions=eligible,
                    fppg=fppg,
                    median_fppg=med_fppg,
                    is_ir=False,
                    is_out=False,
                    available_from=eff_ret,
                )
                players.append(_SimRosterPlayer(sim_player=sp, std_fpts=std_fpts, median_fppg=med_fppg))
                if eff_ret > sim_start:
                    notes.append(f"{entry.name} ({roster.team_name}, {fppg:.1f} FP/G): Out -> est. return {eff_ret.isoformat()}")
            else:
                sp = SimPlayer(
                    name=entry.name,
                    nba_team=nba_team,
                    primary_pos=primary,
                    eligible_positions=eligible,
                    fppg=fppg,
                    median_fppg=med_fppg,
                    is_ir=False,
                    is_out=True,
                )
                players.append(_SimRosterPlayer(sim_player=sp, std_fpts=std_fpts, median_fppg=med_fppg))
                notes.append(f"{entry.name} ({roster.team_name}, {fppg:.1f} FP/G): Out with no return date (assumed out)")
        elif is_soft_inj and ret_date is not None and ret_date > sim_start and ret_date <= sim_end:
            sp = SimPlayer(
                name=entry.name,
                nba_team=nba_team,
                primary_pos=primary,
                eligible_positions=eligible,
                fppg=fppg,
                median_fppg=med_fppg,
                is_ir=False,
                is_out=False,
                available_from=ret_date,
            )
            players.append(_SimRosterPlayer(sim_player=sp, std_fpts=std_fpts, median_fppg=med_fppg))
            notes.append(f"{entry.name} ({roster.team_name}, {fppg:.1f} FP/G): DTD -> est. return {ret_date.isoformat()}")
        else:
            sp = SimPlayer(
                name=entry.name,
                nba_team=nba_team,
                primary_pos=primary,
                eligible_positions=eligible,
                fppg=fppg,
                median_fppg=med_fppg,
                is_ir=False,
                is_out=False,
            )
            players.append(_SimRosterPlayer(sim_player=sp, std_fpts=std_fpts, median_fppg=med_fppg))

    # Apply explicit drops (for user's team) on first IR activation date or sim_start
    ir_dates = sorted({p.sim_player.available_from for p in players if p.sim_player.is_ir and p.sim_player.available_from is not None})
    if explicit_drops:
        drop_day = ir_dates[0] if ir_dates else sim_start
        updated: list[_SimRosterPlayer] = []
        for item in players:
            if normalize_player_name(item.sim_player.name) in explicit_drops:
                updated.append(replace(item, sim_player=replace(item.sim_player, dropped_on=drop_day)))
                notes.append(f"{item.sim_player.name} ({roster.team_name}): manual drop on {drop_day.isoformat()} for IR activation")
            else:
                updated.append(item)
        players = updated

    # Enforce roster cap on each IR activation date by dropping the lowest-FP/G non-IR player
    if max_roster_size is not None and max_roster_size > 0 and ir_dates:
        for ev_date in ir_dates:
            while True:
                rostered_now = [p for p in players if p.sim_player.is_rostered_non_ir_on(ev_date)]
                if len(rostered_now) <= max_roster_size:
                    break
                drop_pool = [p for p in rostered_now if not (p.sim_player.is_ir and p.sim_player.available_from == ev_date)]
                if not drop_pool:
                    break
                weakest = min(drop_pool, key=lambda item: item.sim_player.fppg)
                players = [
                    (
                        replace(item, sim_player=replace(item.sim_player, dropped_on=ev_date))
                        if item.sim_player.name == weakest.sim_player.name
                        else item
                    )
                    for item in players
                ]
                notes.append(
                    f"{weakest.sim_player.name} ({roster.team_name}, {weakest.sim_player.fppg:.1f} FP/G): "
                    f"auto-dropped on {ev_date.isoformat()} for IR activation"
                )

    return players, notes


def _simulate_team_period(
    team_id: str,
    team_name: str,
    period: MatchupPeriod,
    roster_players: list[_SimRosterPlayer],
    schedule_by_date: dict[date, set[str]],
    slots: list[str],
) -> TeamWeekProjection:
    """Simulate optimal daily lineups for one team across every day in `period`."""
    meta_by_name = {p.sim_player.name: p for p in roster_players}
    total_pts = 0.0
    total_med_pts = 0.0
    total_var = 0.0
    total_started = 0
    total_benched = 0
    injured_missed = 0

    for day in period.game_dates:
        teams_today = schedule_by_date.get(day, set())
        if not teams_today:
            continue

        playing_healthy: list[SimPlayer] = []
        for item in roster_players:
            sp = item.sim_player
            if sp.nba_team not in teams_today:
                continue
            if sp.dropped_on is not None and day >= sp.dropped_on:
                continue
            if sp.is_available_on(day):
                playing_healthy.append(sp)
            else:
                injured_missed += 1

        started, benched, _ = _match_day_optimal(playing_healthy, slots)
        total_started += len(started)
        total_benched += len(benched)
        for sp in started:
            meta = meta_by_name[sp.name]
            total_pts += sp.fppg
            total_med_pts += meta.median_fppg
            total_var += meta.std_fpts**2

    return TeamWeekProjection(
        team_id=team_id,
        team_name=team_name,
        period=period.period,
        projected_points=round(total_pts, 1),
        projected_median_points=round(total_med_pts, 1),
        std_dev=round(math.sqrt(total_var), 1),
        games_started=total_started,
        games_benched=total_benched,
        injured_games_missed=injured_missed,
    )


def _expand_slots(active_limits: dict[str, int]) -> list[str]:
    slots: list[str] = []
    for pos in sorted(active_limits.keys()):
        slots.extend([pos] * max(0, int(active_limits[pos])))
    return slots


def simulate_remaining_season(
    *,
    my_team_id: str,
    rosters: dict[str, TeamRoster],
    standings: list[TeamStanding],
    periods: list[MatchupPeriod],
    has_league_median: bool,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    schedule_by_date: dict[date, set[str]],
    active_limits: dict[str, int] | None = None,
    max_roster_size: int | None = 15,
    fppg_source: str = "blended",
    playoff_spots: int = 6,
    close_margin_threshold: float = 50.0,
    drop_queries: list[str] | None = None,
    today: date | None = None,
    claim_history: list[dict[str, Any]] | None = None,
    model_streaming: bool = False,
) -> SeasonSimulationResult:
    """Simulate every remaining regular-season matchup across the league with injury return dates."""
    if not periods:
        raise ValueError("No remaining regular-season matchup periods found to simulate.")
    if my_team_id not in rosters:
        raise ValueError(f"Team ID '{my_team_id}' not found in league rosters.")

    limits = dict(active_limits or _DEFAULT_ACTIVE_LIMITS)
    slots = _expand_slots(limits)
    sim_start = min(p.start_date for p in periods)
    if today is not None and today > sim_start:
        # Don't retroactively block returns before sim_start; use today for injury return thresholds
        injury_ref_date = today
    else:
        injury_ref_date = sim_start
    sim_end = max(p.game_dates[-1] for p in periods)

    # Identify active teams participating in scheduled matchups (filters out dummy draft slots)
    active_team_ids: set[str] = set()
    for period in periods:
        for away_id, home_id in period.h2h_pairs:
            active_team_ids.add(away_id)
            active_team_ids.add(home_id)
    active_team_ids.add(my_team_id)

    standing_by_id = {s.team_id: s for s in standings}
    explicit_drops = {normalize_player_name(q) for q in (drop_queries or []) if q.strip()}

    team_names_map = {
        tid: (rosters[tid].team_name if tid in rosters else (standing_by_id[tid].team_name if tid in standing_by_id else tid))
        for tid in active_team_ids
    }
    decisions_per_period = 2 if has_league_median else 1
    completed_periods = max((s.games_played for s in standings), default=0) // decisions_per_period

    streaming_by_id: dict[str, ManagerStreamingProfile] = {}
    if claim_history:
        streaming_by_id = build_streaming_profiles(
            claim_history,
            active_team_ids=active_team_ids,
            team_names=team_names_map,
            completed_periods=completed_periods,
        )

    # Build return-date-aware sim rosters for every active team
    team_sim_rosters: dict[str, list[_SimRosterPlayer]] = {}
    my_injury_notes: list[str] = []
    opp_injury_notes: list[str] = []
    for tid in sorted(active_team_ids):
        roster = rosters.get(tid)
        if roster is None:
            team_sim_rosters[tid] = []
            continue
        team_players, notes = _build_team_sim_roster(
            roster=roster,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            sim_start=injury_ref_date,
            sim_end=sim_end,
            max_roster_size=max_roster_size,
            fppg_source=fppg_source,
            explicit_drops=explicit_drops if tid == my_team_id else None,
        )
        team_sim_rosters[tid] = team_players
        if tid == my_team_id:
            my_injury_notes.extend(notes)
        else:
            opp_injury_notes.extend(notes)

    # Track accumulated projected wins/losses/ties & expected wins for every team
    add_wins: dict[str, int] = {tid: 0 for tid in active_team_ids}
    add_losses: dict[str, int] = {tid: 0 for tid in active_team_ids}
    add_ties: dict[str, int] = {tid: 0 for tid in active_team_ids}
    exp_add_wins: dict[str, float] = {tid: 0.0 for tid in active_team_ids}
    add_points_for: dict[str, float] = {tid: 0.0 for tid in active_team_ids}

    my_forecasts: list[MatchupForecast] = []
    proj_h2h_wins = 0
    proj_h2h_losses = 0
    proj_median_wins = 0
    proj_median_losses = 0

    for period in sorted(periods, key=lambda p: p.period):
        week_projs: dict[str, TeamWeekProjection] = {}
        for tid in active_team_ids:
            tname = rosters[tid].team_name if tid in rosters else (standing_by_id[tid].team_name if tid in standing_by_id else tid)
            proj = _simulate_team_period(
                team_id=tid,
                team_name=tname,
                period=period,
                roster_players=team_sim_rosters.get(tid, []),
                schedule_by_date=schedule_by_date,
                slots=slots,
            )
            if model_streaming and tid in streaming_by_id:
                boost = round(streaming_by_id[tid].est_stream_boost_fp_week * (len(period.game_dates) / 7.0), 1)
                proj = replace(
                    proj,
                    projected_points=round(proj.projected_points + boost, 1),
                    projected_median_points=round(proj.projected_median_points + boost, 1),
                )
            week_projs[tid] = proj
            add_points_for[tid] += proj.projected_points

        # Compute league median score across all active teams for this week
        all_scores = [week_projs[tid].projected_points for tid in active_team_ids]
        league_med = round(float(median(all_scores)), 1) if all_scores else 0.0

        if has_league_median:
            for tid in active_team_ids:
                tp = week_projs[tid]
                med_margin = round(tp.projected_points - league_med, 1)
                med_prob = _normal_win_prob(med_margin, tp.std_dev)
                exp_add_wins[tid] += med_prob
                if med_margin > 0:
                    add_wins[tid] += 1
                    if tid == my_team_id:
                        proj_median_wins += 1
                elif med_margin < 0:
                    add_losses[tid] += 1
                    if tid == my_team_id:
                        proj_median_losses += 1
                else:
                    add_ties[tid] += 1

        # Evaluate H2H matchups
        for away_id, home_id in period.h2h_pairs:
            if away_id not in week_projs or home_id not in week_projs:
                continue
            away_p = week_projs[away_id]
            home_p = week_projs[home_id]
            diff = round(away_p.projected_points - home_p.projected_points, 1)
            combined_std = math.sqrt(away_p.std_dev**2 + home_p.std_dev**2)
            away_prob = _normal_win_prob(diff, combined_std)
            home_prob = 1.0 - away_prob

            exp_add_wins[away_id] += away_prob
            exp_add_wins[home_id] += home_prob
            if diff > 0:
                add_wins[away_id] += 1
                add_losses[home_id] += 1
            elif diff < 0:
                add_wins[home_id] += 1
                add_losses[away_id] += 1
            else:
                add_ties[away_id] += 1
                add_ties[home_id] += 1

            if my_team_id in {away_id, home_id}:
                me_p = away_p if away_id == my_team_id else home_p
                opp_p = home_p if away_id == my_team_id else away_p
                my_margin = round(me_p.projected_points - opp_p.projected_points, 1)
                my_med_margin = round(me_p.projected_median_points - opp_p.projected_median_points, 1)
                my_prob = away_prob if away_id == my_team_id else home_prob
                if my_margin > 0:
                    proj_h2h_wins += 1
                elif my_margin < 0:
                    proj_h2h_losses += 1

                med_margin_me = round(me_p.projected_points - league_med, 1) if has_league_median else 0.0
                med_prob_me = _normal_win_prob(med_margin_me, me_p.std_dev) if has_league_median else 0.0

                opp_stream = streaming_by_id.get(opp_p.team_id)
                my_forecasts.append(
                    MatchupForecast(
                        period=period.period,
                        period_label=period.label,
                        days_in_period=len(period.game_dates),
                        opponent_id=opp_p.team_id,
                        opponent_name=opp_p.team_name,
                        my_points=me_p.projected_points,
                        my_median_points=me_p.projected_median_points,
                        opp_points=opp_p.projected_points,
                        opp_median_points=opp_p.projected_median_points,
                        margin=my_margin,
                        median_margin=my_med_margin,
                        win_prob=round(my_prob, 4),
                        my_games_started=me_p.games_started,
                        opp_games_started=opp_p.games_started,
                        my_injured_missed=me_p.injured_games_missed,
                        opp_injured_missed=opp_p.injured_games_missed,
                        is_close=abs(my_margin) <= close_margin_threshold,
                        has_league_median=has_league_median,
                        league_median_points=league_med,
                        league_median_margin=med_margin_me,
                        league_median_win_prob=round(med_prob_me, 4),
                        my_std_dev=me_p.std_dev,
                        opp_std_dev=opp_p.std_dev,
                        opp_claims_per_week=opp_stream.claims_per_week if opp_stream else None,
                        opp_stream_tier=opp_stream.activity_tier if opp_stream else "",
                    )
                )

    # Compute dense current rankings (1..N) across active teams
    def _cur_sort_key(tid: str) -> tuple[int, int, int, float]:
        cur_s = standing_by_id.get(tid)
        if cur_s is None:
            return (999, 0, 0, 0.0)
        return (cur_s.rank if cur_s.rank > 0 else 999, -cur_s.wins, -cur_s.ties, -cur_s.total_points_for)

    current_rank_by_id = {tid: idx for idx, tid in enumerate(sorted(active_team_ids, key=_cur_sort_key), start=1)}

    # Assemble projected final standings sorted by (projected_wins, projected_points_for)
    raw_proj_standings: list[ProjectedStanding] = []
    for tid in active_team_ids:
        cur = standing_by_id.get(tid)
        cur_w = cur.wins if cur else 0
        cur_l = cur.losses if cur else 0
        cur_t = cur.ties if cur else 0
        cur_pf = cur.total_points_for if cur else 0.0
        tname = rosters[tid].team_name if tid in rosters else (cur.team_name if cur else tid)

        fin_w = cur_w + add_wins[tid]
        fin_l = cur_l + add_losses[tid]
        fin_t = cur_t + add_ties[tid]
        exp_w = round(cur_w + 0.5 * cur_t + exp_add_wins[tid], 1)
        proj_pf = round(cur_pf + add_points_for[tid], 1)

        stream_prof = streaming_by_id.get(tid)
        raw_proj_standings.append(
            ProjectedStanding(
                team_id=tid,
                team_name=tname,
                is_my_team=(tid == my_team_id),
                current_wins=cur_w,
                current_losses=cur_l,
                current_ties=cur_t,
                proj_add_wins=add_wins[tid],
                proj_add_losses=add_losses[tid],
                proj_add_ties=add_ties[tid],
                projected_wins=fin_w,
                projected_losses=fin_l,
                projected_ties=fin_t,
                expected_wins=exp_w,
                projected_points_for=proj_pf,
                projected_rank=0,
                makes_playoffs=False,
                current_rank=current_rank_by_id[tid],
                rank_change=0,
                claims_per_week=stream_prof.claims_per_week if stream_prof else None,
                stream_tier=stream_prof.activity_tier if stream_prof else "",
            )
        )

    raw_proj_standings.sort(key=lambda s: (s.projected_wins, s.projected_ties, s.projected_points_for), reverse=True)
    final_standings = [
        replace(
            s,
            projected_rank=idx,
            makes_playoffs=(idx <= playoff_spots),
            rank_change=s.current_rank - idx,
        )
        for idx, s in enumerate(raw_proj_standings, start=1)
    ]

    my_standing = next(s for s in final_standings if s.is_my_team)
    # Games above/below playoff cutline (compare to first team OUT if we're IN, or last team IN if we're OUT)
    if len(final_standings) > playoff_spots:
        if my_standing.makes_playoffs:
            cutline_wins = float(final_standings[playoff_spots].projected_wins)
        else:
            cutline_wins = float(final_standings[playoff_spots - 1].projected_wins)
        games_above_cutline = round(float(my_standing.projected_wins) - cutline_wins, 1)
    else:
        games_above_cutline = 0.0

    # Roster-upgrade sensitivity: how many H2H/Median/Expected wins flip at +10, +25, +50, +75, +100 FP/wk
    sensitivity: list[SensitivityPoint] = []
    base_exp_wins = sum(f.win_prob + (f.league_median_win_prob if f.has_league_median else 0.0) for f in my_forecasts)
    for delta_wk in (10.0, 25.0, 50.0, 75.0, 100.0):
        h2h_flips: list[int] = []
        med_flips = 0
        new_exp_wins = 0.0
        for f in my_forecasts:
            period_boost = delta_wk * (f.days_in_period / 7.0)
            new_margin = f.margin + period_boost
            if f.margin <= 0 < new_margin:
                h2h_flips.append(f.period)
            comb_std = math.sqrt(f.my_std_dev**2 + f.opp_std_dev**2)
            new_exp_wins += _normal_win_prob(new_margin, comb_std)
            if f.has_league_median:
                new_med_margin = f.league_median_margin + period_boost
                if f.league_median_margin <= 0 < new_med_margin:
                    med_flips += 1
                new_exp_wins += _normal_win_prob(new_med_margin, f.my_std_dev)

        sensitivity.append(
            SensitivityPoint(
                delta_fp_week=delta_wk,
                h2h_wins_flipped=len(h2h_flips),
                median_wins_flipped=med_flips,
                expected_wins_gained=round(new_exp_wins - base_exp_wins, 2),
                flipped_periods=tuple(h2h_flips),
            )
        )

    return SeasonSimulationResult(
        my_team_id=my_team_id,
        my_team_name=my_standing.team_name,
        fppg_source=fppg_source,
        playoff_spots=playoff_spots,
        close_margin_threshold=close_margin_threshold,
        has_league_median=has_league_median,
        remaining_periods_count=len(my_forecasts),
        current_wins=my_standing.current_wins,
        current_losses=my_standing.current_losses,
        current_ties=my_standing.current_ties,
        proj_h2h_wins=proj_h2h_wins,
        proj_h2h_losses=proj_h2h_losses,
        proj_median_wins=proj_median_wins,
        proj_median_losses=proj_median_losses,
        projected_final_wins=my_standing.projected_wins,
        projected_final_losses=my_standing.projected_losses,
        projected_final_ties=my_standing.projected_ties,
        expected_final_wins=my_standing.expected_wins,
        projected_seed=my_standing.projected_rank,
        games_above_playoff_cutline=games_above_cutline,
        close_matchup_count=sum(1 for f in my_forecasts if f.is_close),
        forecasts=my_forecasts,
        standings=final_standings,
        sensitivity=sensitivity,
        my_injury_notes=my_injury_notes,
        opponent_injury_notes=opp_injury_notes,
        streaming_profiles=sorted(streaming_by_id.values(), key=lambda p: (-p.claims_per_week, -p.total_claims, p.team_name)),
        modeled_streaming=(model_streaming and bool(streaming_by_id)),
    )


def format_season_sim_report(result: SeasonSimulationResult) -> str:
    """Format the rest-of-season matchup forecast, standings, and decision sensitivity report."""
    playoff_status = f"IN (Seed #{result.projected_seed} of Top {result.playoff_spots})"
    if result.projected_seed > result.playoff_spots:
        playoff_status = f"OUT (Seed #{result.projected_seed}, need Top {result.playoff_spots})"

    cut_verb = "ahead of" if result.games_above_playoff_cutline >= 0 else "behind"
    cut_target = f"#{result.playoff_spots + 1}" if result.projected_seed <= result.playoff_spots else f"#{result.playoff_spots}"

    cur_rec = f"{result.current_wins}-{result.current_losses}" + (f"-{result.current_ties}" if result.current_ties else "")
    fin_rec = f"{result.projected_final_wins}-{result.projected_final_losses}" + (
        f"-{result.projected_final_ties}" if result.projected_final_ties else ""
    )

    stream_mode_note = " + streaming lift modeled" if result.modeled_streaming else ""
    lines = [
        f"Rest-of-Season Matchup Simulation: {result.my_team_name}",
        (
            f"Remaining: {result.remaining_periods_count} regular-season periods | "
            f"Scoring model: {result.fppg_source} FP/G + ESPN return dates{stream_mode_note}"
        ),
        f"Record Projection: {cur_rec} now -> {fin_rec} projected (E[W]: {result.expected_final_wins:.1f}) | {playoff_status}",
        f"Playoff Cushion: {abs(result.games_above_playoff_cutline):.1f} games {cut_verb} {cut_target} | "
        f"Close H2H matchups (within +/-{result.close_margin_threshold:.0f} pts): "
        f"{result.close_matchup_count}/{result.remaining_periods_count}",
    ]
    if result.has_league_median:
        lines.append(
            f"Projected Remaining Split: {result.proj_h2h_wins}-{result.proj_h2h_losses} H2H | "
            f"{result.proj_median_wins}-{result.proj_median_losses} vs. League Median"
        )

    has_stream_info = bool(result.streaming_profiles)
    lines.append("")
    lines.append("REMAINING MATCHUPS:")
    if result.has_league_median:
        hdr = (
            f"{'Per':<4} {'Dates':<14} {'Opponent':<20} {'MyPts':>7} {'OppPts':>7} "
            f"{'Margin':>8} {'MedMgn':>8} {'Win%':>5} {'Res':<4} {'vsLgMed':>8} {'Gms':>7}"
        )
    else:
        hdr = (
            f"{'Per':<4} {'Dates':<14} {'Opponent':<20} {'MyPts':>7} {'OppPts':>7} "
            f"{'Margin':>8} {'MedMgn':>8} {'Win%':>5} {'Res':<4} {'Gms':>7}"
        )
    if has_stream_info:
        hdr += f"  {'OppAdds':<12}"
    lines.append(hdr)
    lines.append("-" * len(hdr))

    for f in result.forecasts:
        res_tag = "W" if f.margin > 0 else ("L" if f.margin < 0 else "T")
        if f.is_close:
            res_tag += "*"
        gms_str = f"{f.my_games_started}/{f.opp_games_started}"
        if result.has_league_median:
            lg_res = "W" if f.league_median_margin > 0 else ("L" if f.league_median_margin < 0 else "T")
            lg_str = f"{f.league_median_margin:+.0f} {lg_res}"
            row_str = (
                f"P{f.period:<3} {f.period_label[:14]:<14} {f.opponent_name[:20]:<20} "
                f"{f.my_points:>7.1f} {f.opp_points:>7.1f} {f.margin:>+8.1f} {f.median_margin:>+8.1f} "
                f"{f.win_prob * 100:>4.0f}% {res_tag:<4} {lg_str:>8} {gms_str:>7}"
            )
        else:
            row_str = (
                f"P{f.period:<3} {f.period_label[:14]:<14} {f.opponent_name[:20]:<20} "
                f"{f.my_points:>7.1f} {f.opp_points:>7.1f} {f.margin:>+8.1f} {f.median_margin:>+8.1f} "
                f"{f.win_prob * 100:>4.0f}% {res_tag:<4} {gms_str:>7}"
            )
        if has_stream_info:
            if f.opp_claims_per_week is not None:
                st_str = f"{f.opp_claims_per_week:.1f}/wk {f.opp_stream_tier[:4]}"
            else:
                st_str = "-"
            row_str += f"  {st_str:<12}"
        lines.append(row_str)

    lines.append(f"  (* = close matchup within +/-{result.close_margin_threshold:.0f} pts; MedMgn = 50th-percentile median margin)")

    # Margin distribution summary
    within_10 = sum(1 for f in result.forecasts if abs(f.margin) <= 10.0)
    within_25 = sum(1 for f in result.forecasts if abs(f.margin) <= 25.0)
    within_50 = sum(1 for f in result.forecasts if abs(f.margin) <= 50.0)
    within_100 = sum(1 for f in result.forecasts if abs(f.margin) <= 100.0)
    lines.append("")
    lines.append("ROSTER DECISION SENSITIVITY (HOW MUCH DO WEEKLY UPGRADES MATTER?):")
    lines.append(
        f"  H2H Margin Spread: {within_10} within +/-10 pts | {within_25} within +/-25 pts | "
        f"{within_50} within +/-50 pts | {within_100} within +/-100 pts"
    )
    for sp in result.sensitivity:
        flip_note = f" (flips {', '.join(f'P{p}' for p in sp.flipped_periods)})" if sp.flipped_periods else ""
        if result.has_league_median:
            lines.append(
                f"  +{sp.delta_fp_week:>5.0f} FP/wk upgrade: +{sp.h2h_wins_flipped} H2H win(s){flip_note}, "
                f"+{sp.median_wins_flipped} League Median win(s) | {sp.expected_wins_gained:+.2f} Expected Wins"
            )
        else:
            lines.append(
                f"  +{sp.delta_fp_week:>5.0f} FP/wk upgrade: +{sp.h2h_wins_flipped} H2H win(s){flip_note} | "
                f"{sp.expected_wins_gained:+.2f} Expected Wins"
            )

    # Projected Final Standings
    lines.append("")
    lines.append(f"PROJECTED FINAL REGULAR-SEASON STANDINGS (TOP {result.playoff_spots} MAKE PLAYOFFS):")
    s_hdr = f"{'Rk':<3} {'Chg':>4}  {'Team':<24} {'Now':<8} {'Rem':<8} {'Final':<8} {'E[W]':>5} {'Proj PF':>9}  Playoffs"
    lines.append(s_hdr)
    lines.append("-" * len(s_hdr))
    for st in result.standings:
        marker = "*" if st.is_my_team else " "
        chg_s = f"{st.rank_change:+d}" if st.rank_change != 0 else "--"
        now_s = f"{st.current_wins}-{st.current_losses}" + (f"-{st.current_ties}" if st.current_ties else "")
        rem_s = f"{st.proj_add_wins}-{st.proj_add_losses}" + (f"-{st.proj_add_ties}" if st.proj_add_ties else "")
        fin_s = f"{st.projected_wins}-{st.projected_losses}" + (f"-{st.projected_ties}" if st.projected_ties else "")
        po_s = "IN" if st.makes_playoffs else "OUT"
        lines.append(
            f"{st.projected_rank:<2}{marker} {chg_s:>4}  {st.team_name[:24]:<24} {now_s:<8} {rem_s:<8} {fin_s:<8} "
            f"{st.expected_wins:>5.1f} {st.projected_points_for:>9.1f}  {po_s}"
        )
        if st.projected_rank == result.playoff_spots and st.projected_rank < len(result.standings):
            lines.append("-" * len(s_hdr) + "  <-- Playoff Cutline")

    # Biggest movers up and down from current standings
    risers = sorted([s for s in result.standings if s.rank_change > 0], key=lambda s: (-s.rank_change, s.projected_rank))
    fallers = sorted([s for s in result.standings if s.rank_change < 0], key=lambda s: (s.rank_change, -s.projected_rank))
    lines.append("")
    lines.append("BIGGEST MOVERS (CURRENT -> PROJECTED RANK):")
    if not risers and not fallers:
        lines.append("  - No rank changes projected from current standings.")
    else:
        for st in risers[:3]:
            now_s = f"{st.current_wins}-{st.current_losses}"
            fin_s = f"{st.projected_wins}-{st.projected_losses}"
            po_flip = " [climbs into Playoffs!]" if (st.current_rank > result.playoff_spots and st.makes_playoffs) else ""
            lines.append(
                f"  UP   {st.team_name}: #{st.current_rank} -> #{st.projected_rank} ({st.rank_change:+d} | {now_s} -> {fin_s}){po_flip}"
            )
        for st in fallers[:3]:
            now_s = f"{st.current_wins}-{st.current_losses}"
            fin_s = f"{st.projected_wins}-{st.projected_losses}"
            po_flip = " [drops out of Playoffs!]" if (st.current_rank <= result.playoff_spots and not st.makes_playoffs) else ""
            lines.append(
                f"  DOWN {st.team_name}: #{st.current_rank} -> #{st.projected_rank} ({st.rank_change:+d} | {now_s} -> {fin_s}){po_flip}"
            )

    if result.streaming_profiles:
        lines.append("")
        mode_hint = (
            "APPLIED to projected scores (--model-streaming)"
            if result.modeled_streaming
            else "observational only; pass --model-streaming to apply lift to scores"
        )
        lines.append(f"LEAGUE STREAMING ACTIVITY (WAIVER/FA CLAIMS - {mode_hint}):")
        st_hdr = f"{'Team':<25} {'Total':>6} {'Adds/wk':>8} {'Last14d':>8} {'Tier':<9} {'EstLift':>10}"
        lines.append(st_hdr)
        lines.append("-" * len(st_hdr))
        for sp_row in result.streaming_profiles:
            mark = "*" if sp_row.team_id == result.my_team_id else " "
            lines.append(
                f"{sp_row.team_name[:24]:<24}{mark} {sp_row.total_claims:>6} {sp_row.claims_per_week:>7.1f} "
                f"{sp_row.recent_claims_14d:>8} {sp_row.activity_tier:<9} {sp_row.est_stream_boost_fp_week:>+7.1f}/wk"
            )

    if result.my_injury_notes:
        lines.append("")
        lines.append("YOUR TEAM INJURY & IR TIMELINE MODELED:")
        for note in result.my_injury_notes:
            lines.append(f"  - {note}")

    return "\n".join(lines)
