"""Roster positional balance simulator with return-date-aware timeline and counterfactual rebalance."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from statistics import median

from fantrax_nba_assistant.analyzer import can_fill_slot
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name
from fantrax_nba_assistant.trade import TradePlayerProfile, find_best_waiver_pickups, resolve_player_name


@dataclass(frozen=True)
class SimPlayer:
    """Lightweight player representation for multi-week daily schedule simulation."""

    name: str
    nba_team: str
    primary_pos: str
    eligible_positions: tuple[str, ...]
    fppg: float
    median_fppg: float | None = None
    is_ir: bool = False
    is_out: bool = False
    available_from: date | None = None
    dropped_on: date | None = None

    def is_available_on(self, day: date) -> bool:
        """Return True if the player is on the active roster and healthy on `day`."""
        if self.is_out:
            return False
        if self.available_from is not None and day < self.available_from:
            return False
        if self.dropped_on is not None and day >= self.dropped_on:
            return False
        return True

    def is_rostered_non_ir_on(self, day: date) -> bool:
        """Return True if the player occupies one of the non-IR roster spots on `day`."""
        if self.dropped_on is not None and day >= self.dropped_on:
            return False
        if self.is_ir:
            return self.available_from is not None and day >= self.available_from
        return True


@dataclass(frozen=True)
class PlayerUtilization:
    """Simulated starting vs. benched utilization and marginal value for one player."""

    name: str
    nba_team: str
    primary_pos: str
    raw_fppg: float
    scheduled_games: int
    started_games: int
    benched_games: int
    utilization_pct: float
    effective_fppg: float
    captured_fp_week: float
    stranded_fp_week: float
    marginal_fp_week: float
    is_ir: bool = False
    median_fppg: float | None = None


@dataclass(frozen=True)
class PositionBalanceSummary:
    """Aggregated utilization and bench-overflow metrics for one position (G, F, or C)."""

    position: str
    current_count: int
    target_count: int
    active_limit: int
    scheduled_games: int
    started_games: int
    benched_games: int
    utilization_pct: float
    captured_fp_week: float
    stranded_fp_week: float
    empty_slot_days: int


@dataclass(frozen=True)
class RebalanceScenario:
    """Counterfactual analysis of swapping a surplus-position player to a deficit position."""

    from_pos: str
    to_pos: str
    candidate_out_name: str
    candidate_out_fppg: float
    candidate_out_marginal_fp_week: float
    equal_talent_gain_fp_week: float
    breakeven_fppg: float
    positional_tax_fppg: float
    waiver_pickup_name: str = ""
    waiver_pickup_fppg: float = 0.0
    waiver_gain_fp_week: float | None = None
    waiver_pickup_median_fppg: float | None = None


@dataclass(frozen=True)
class BalanceAnalysisResult:
    """Full schedule-based roster balance and counterfactual rebalance report."""

    team_name: str
    days_simulated: int
    included_ir: bool
    total_captured_fp_week: float
    total_stranded_fp_week: float
    total_benched_games: int
    total_empty_slot_days: int
    use_return_dates: bool = True
    timeline_events: list[str] = field(default_factory=list)
    dropped_players: list[str] = field(default_factory=list)
    positions: list[PositionBalanceSummary] = field(default_factory=list)
    players: list[PlayerUtilization] = field(default_factory=list)
    scenarios: list[RebalanceScenario] = field(default_factory=list)


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except ValueError:
        return None


def _expand_slots(active_limits: dict[str, int]) -> list[str]:
    slots: list[str] = []
    for pos in sorted(active_limits.keys()):
        slots.extend([pos] * max(0, int(active_limits[pos])))
    return slots


def _match_day_optimal(
    playing: list[SimPlayer],
    slots: list[str],
) -> tuple[list[SimPlayer], list[SimPlayer], list[str]]:
    """Assign playing players to active slots for max daily FPTS (matroid greedy + augmenting paths).

    Returns `(started_players, benched_players, unused_slots)`.
    """
    ordered = sorted(playing, key=lambda p: p.fppg, reverse=True)
    slot_to_player: list[int] = [-1] * len(slots)
    started_indices: set[int] = set()

    def _augment(p_idx: int, visited: set[int]) -> bool:
        elig = ordered[p_idx].eligible_positions or (ordered[p_idx].primary_pos,)
        for s_idx, slot_name in enumerate(slots):
            if s_idx in visited or not can_fill_slot(elig, slot_name):
                continue
            visited.add(s_idx)
            if slot_to_player[s_idx] == -1 or _augment(slot_to_player[s_idx], visited):
                slot_to_player[s_idx] = p_idx
                return True
        return False

    for p_idx in range(len(ordered)):
        if _augment(p_idx, set()):
            started_indices.add(p_idx)

    started = [ordered[i] for i in range(len(ordered)) if i in started_indices]
    benched = [ordered[i] for i in range(len(ordered)) if i not in started_indices]
    unused = [slots[s_idx] for s_idx, p_idx in enumerate(slot_to_player) if p_idx == -1]
    return started, benched, unused


def simulate_schedule(
    players: list[SimPlayer],
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int],
    *,
    start_date: date | None = None,
) -> tuple[
    float,
    float,
    dict[str, dict[str, float]],
    dict[str, int],
]:
    """Simulate optimal daily lineups across `daily_playing_teams` respecting return/drop dates."""
    base_date = start_date or date.today()
    slots = _expand_slots(active_limits)
    per_player: dict[str, dict[str, float]] = {
        p.name: {"sched": 0.0, "starts": 0.0, "benched": 0.0, "captured": 0.0, "stranded": 0.0} for p in players
    }
    empty_days: dict[str, int] = {pos: 0 for pos in active_limits}
    total_captured = 0.0
    total_stranded = 0.0

    for offset, teams_today in enumerate(daily_playing_teams):
        day = base_date + timedelta(days=offset)
        playing = [p for p in players if p.nba_team in teams_today and p.is_available_on(day)]
        started, benched, unused = _match_day_optimal(playing, slots)

        for p in started:
            m = per_player[p.name]
            m["sched"] += 1
            m["starts"] += 1
            m["captured"] += p.fppg
            total_captured += p.fppg

        for p in benched:
            m = per_player[p.name]
            m["sched"] += 1
            m["benched"] += 1
            m["stranded"] += p.fppg
            total_stranded += p.fppg

        for slot_pos in unused:
            empty_days[slot_pos] = empty_days.get(slot_pos, 0) + 1

    return total_captured, total_stranded, per_player, empty_days


def _median_swap_gain_fp_week(
    base_players: list[SimPlayer],
    remove_name: str,
    new_pos: str,
    new_fppg: float,
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int],
    baseline_captured_fpts: float,
    candidate_teams: list[str],
    *,
    start_date: date,
) -> float:
    """Compute median weekly FP gain of replacing `remove_name` with a `new_pos` player of `new_fppg`."""
    weeks = max(len(daily_playing_teams) / 7.0, 1e-6)
    removed = next((p for p in base_players if p.name == remove_name), None)
    without_player = [p for p in base_players if p.name != remove_name]
    gains: list[float] = []

    for team_code in candidate_teams:
        incoming = SimPlayer(
            name="__COUNTERFACTUAL__",
            nba_team=team_code,
            primary_pos=new_pos,
            eligible_positions=(new_pos,),
            fppg=new_fppg,
            available_from=removed.available_from if removed else None,
            dropped_on=removed.dropped_on if removed else None,
        )
        cap, _, _, _ = simulate_schedule(
            without_player + [incoming],
            daily_playing_teams,
            active_limits,
            start_date=start_date,
        )
        gains.append((cap - baseline_captured_fpts) / weeks)

    return round(median(gains), 2) if gains else 0.0


def _solve_breakeven_fppg(
    base_players: list[SimPlayer],
    remove_name: str,
    new_pos: str,
    candidate_out_fppg: float,
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int],
    baseline_captured_fpts: float,
    candidate_teams: list[str],
    *,
    start_date: date,
) -> float:
    """Binary-search the FP/G at `new_pos` that yields 0.0 net weekly FP gain vs. keeping `remove_name`."""
    lo = 0.0
    hi = max(candidate_out_fppg * 1.6, 50.0)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        gain = _median_swap_gain_fp_week(
            base_players=base_players,
            remove_name=remove_name,
            new_pos=new_pos,
            new_fppg=mid,
            daily_playing_teams=daily_playing_teams,
            active_limits=active_limits,
            baseline_captured_fpts=baseline_captured_fpts,
            candidate_teams=candidate_teams,
            start_date=start_date,
        )
        if gain < 0.0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 2)


def analyze_roster_balance(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    daily_playing_teams: list[set[str]],
    *,
    active_limits: dict[str, int] | None = None,
    target_roster: dict[str, int] | None = None,
    max_roster_size: int | None = None,
    drop_queries: list[str] | None = None,
    fppg_source: str = "recent",
    include_ir: bool = False,
    use_return_dates: bool = True,
    start_date: date | None = None,
    all_rosters: dict[str, TeamRoster] | None = None,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
) -> BalanceAnalysisResult:
    """Simulate multi-week roster utilization, return-date timeline, bench overflow, and rebalance impact."""
    limits = dict(active_limits or {"G": 4, "F": 4, "C": 2})
    targets = dict(target_roster or {"G": 6, "F": 6, "C": 3})
    base_date = start_date or date.today()
    days_count = len(daily_playing_teams)
    end_date = base_date + timedelta(days=max(days_count - 1, 0))
    weeks = max(days_count / 7.0, 1e-6)
    out_statuses = {"OUT", "O", "SUSPENDED", "INJ", "IR"}

    explicit_drop_keys: list[str] = [resolve_player_name(q, stats_by_name, {roster.team_id: roster}) for q in (drop_queries or [])]
    explicit_drop_set = set(explicit_drop_keys)

    timeline_events: list[str] = []
    dropped_notes: list[str] = []
    sim_players: list[SimPlayer] = []

    for entry in roster.entries:
        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        key = normalize_player_name(entry.name)
        stats = stats_by_name.get(key)
        injury = injuries_by_name.get(key)
        ret_date = _parse_iso_date(injury.return_date if injury else None)
        is_hard_out = injury is not None and injury.status.strip().upper() in out_statuses

        fppg = 0.0
        median_fppg: float | None = None
        if fppg_source == "season" and stats and stats.season_fppg is not None:
            fppg = stats.season_fppg
            median_fppg = stats.season_median_fpts
        elif fppg_source == "fantrax" and entry.fantrax_fppg is not None:
            fppg = entry.fantrax_fppg
            median_fppg = stats.season_median_fpts if stats else None
        elif stats and stats.recent_fppg is not None:
            fppg = stats.recent_fppg
            median_fppg = stats.recent_median_fpts if stats.recent_median_fpts is not None else stats.season_median_fpts
        elif stats and stats.season_fppg is not None:
            fppg = stats.season_fppg
            median_fppg = stats.season_median_fpts
        elif entry.fantrax_fppg is not None:
            fppg = entry.fantrax_fppg
        if median_fppg is not None:
            median_fppg = round(median_fppg, 2)

        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (stats.nba_team if stats else "")

        if use_return_dates:
            if is_ir:
                # Only activate IR players whose expected return falls inside the simulation window
                if ret_date is not None and ret_date <= end_date:
                    eff_ret = max(ret_date, base_date)
                    if fppg <= 0:
                        timeline_events.append(
                            f"{eff_ret.isoformat()}: {entry.name} ({primary}) est. return from IR (0 games played — excluded from FP/G sim)"
                        )
                        continue
                    sim_players.append(
                        SimPlayer(
                            name=entry.name,
                            nba_team=nba_team,
                            primary_pos=primary,
                            eligible_positions=eligible,
                            fppg=round(fppg, 2),
                            median_fppg=median_fppg,
                            is_ir=True,
                            is_out=False,
                            available_from=eff_ret,
                        )
                    )
                    timeline_events.append(f"{eff_ret.isoformat()}: {entry.name} ({primary}) returns from IR")
                elif include_ir and fppg > 0:
                    sim_players.append(
                        SimPlayer(
                            name=entry.name,
                            nba_team=nba_team,
                            primary_pos=primary,
                            eligible_positions=eligible,
                            fppg=round(fppg, 2),
                            median_fppg=median_fppg,
                            is_ir=True,
                            is_out=False,
                            available_from=base_date,
                        )
                    )
                    timeline_events.append(f"{base_date.isoformat()}: {entry.name} ({primary}) activated from IR (no return date)")
                continue

            # Non-IR player
            if fppg <= 0:
                continue
            if is_hard_out:
                if ret_date is not None and ret_date <= end_date:
                    eff_ret = max(ret_date, base_date)
                    sim_players.append(
                        SimPlayer(
                            name=entry.name,
                            nba_team=nba_team,
                            primary_pos=primary,
                            eligible_positions=eligible,
                            fppg=round(fppg, 2),
                            median_fppg=median_fppg,
                            is_ir=False,
                            is_out=False,
                            available_from=eff_ret,
                        )
                    )
                    if eff_ret > base_date:
                        timeline_events.append(
                            f"{eff_ret.isoformat()}: {entry.name} ({primary}) returns from {injury.status if injury else 'Out'}"
                        )
                else:
                    sim_players.append(
                        SimPlayer(
                            name=entry.name,
                            nba_team=nba_team,
                            primary_pos=primary,
                            eligible_positions=eligible,
                            fppg=round(fppg, 2),
                            median_fppg=median_fppg,
                            is_ir=False,
                            is_out=True,
                        )
                    )
            else:
                sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=round(fppg, 2),
                        median_fppg=median_fppg,
                        is_ir=False,
                        is_out=False,
                    )
                )
        else:
            # Steady-state mode (Day 1 through end)
            if is_ir and not include_ir:
                continue
            if fppg <= 0:
                continue
            sim_players.append(
                SimPlayer(
                    name=entry.name,
                    nba_team=nba_team,
                    primary_pos=primary,
                    eligible_positions=eligible,
                    fppg=round(fppg, 2),
                    median_fppg=median_fppg,
                    is_ir=is_ir,
                    is_out=(not include_ir and is_hard_out),
                    available_from=base_date if is_ir else None,
                )
            )

    # Identify chronological IR activation dates inside the simulation window
    ir_activations = sorted(
        [p for p in sim_players if p.is_ir and p.available_from is not None],
        key=lambda p: p.available_from or base_date,
    )

    # Apply explicit --drop players: if IR activations exist in return-date mode, drop on the first
    # activation date so the player still contributes up until the IR star returns.
    if explicit_drop_set:
        drop_date = (
            ir_activations[0].available_from
            if (use_return_dates and ir_activations and ir_activations[0].available_from is not None)
            else base_date
        )
        updated_players: list[SimPlayer] = []
        for p in sim_players:
            if normalize_player_name(p.name) in explicit_drop_set:
                updated_players.append(replace(p, dropped_on=drop_date))
                date_note = f" on {drop_date.isoformat()}" if drop_date > base_date else ""
                dropped_notes.append(f"{p.name} (manual{date_note})")
                if drop_date > base_date:
                    timeline_events.append(f"{drop_date.isoformat()}: drop {p.name} ({p.primary_pos}, manual) for IR activation")
            else:
                updated_players.append(p)
        sim_players = updated_players

    # Enforce roster cap chronologically on each IR activation date (or Day 1 in steady-state)
    if max_roster_size is not None and max_roster_size > 0:
        check_dates = sorted({p.available_from for p in ir_activations if p.available_from is not None} | {base_date})
        for event_date in check_dates:
            while sum(1 for p in sim_players if p.is_rostered_non_ir_on(event_date)) > max_roster_size:
                rem_offset = max(0, (event_date - base_date).days)
                rem_schedule = daily_playing_teams[rem_offset:]
                if not rem_schedule:
                    break
                rem_weeks = max(len(rem_schedule) / 7.0, 1e-6)
                curr_cap, _, _, _ = simulate_schedule(sim_players, rem_schedule, limits, start_date=event_date)

                droppable = [p for p in sim_players if p.is_rostered_non_ir_on(event_date) and not p.is_ir]
                if not droppable:
                    droppable = [p for p in sim_players if p.is_rostered_non_ir_on(event_date)]

                lowest_player: SimPlayer | None = None
                lowest_marginal = float("inf")
                for cand in droppable:
                    test_players = [
                        (
                            SimPlayer(
                                name=p.name,
                                nba_team=p.nba_team,
                                primary_pos=p.primary_pos,
                                eligible_positions=p.eligible_positions,
                                fppg=p.fppg,
                                is_ir=p.is_ir,
                                is_out=p.is_out,
                                available_from=p.available_from,
                                dropped_on=event_date,
                            )
                            if p.name == cand.name
                            else p
                        )
                        for p in sim_players
                    ]
                    cap_without, _, _, _ = simulate_schedule(test_players, rem_schedule, limits, start_date=event_date)
                    marg = (curr_cap - cap_without) / rem_weeks
                    if marg < lowest_marginal or (marg == lowest_marginal and lowest_player is not None and cand.fppg < lowest_player.fppg):
                        lowest_marginal = marg
                        lowest_player = cand

                if lowest_player is None:
                    break

                sim_players = [replace(p, dropped_on=event_date) if p.name == lowest_player.name else p for p in sim_players]
                date_note = f" on {event_date.isoformat()}" if event_date > base_date else ""
                dropped_notes.append(
                    f"{lowest_player.name} ({lowest_player.primary_pos}, auto-dropped{date_note} at {lowest_marginal:.1f} marg FP/wk)"
                )
                timeline_events.append(
                    f"{event_date.isoformat()}: auto-drop {lowest_player.name} "
                    f"({lowest_player.primary_pos}, {lowest_marginal:.1f} marg FP/wk remaining) to fit {max_roster_size}-man cap"
                )

    timeline_events.sort()

    # Remove players dropped on Day 1 from active display list
    active_sim_players = [p for p in sim_players if p.dropped_on is None or p.dropped_on > base_date]

    total_cap, total_stranded, per_player_raw, empty_days = simulate_schedule(
        active_sim_players, daily_playing_teams, limits, start_date=base_date
    )

    # Leave-one-out marginal weekly value across the full simulated window
    player_utils: list[PlayerUtilization] = []
    for p in active_sim_players:
        without_p = [other for other in active_sim_players if other.name != p.name]
        cap_without, _, _, _ = simulate_schedule(without_p, daily_playing_teams, limits, start_date=base_date)
        marginal_wk = round((total_cap - cap_without) / weeks, 1)

        m = per_player_raw[p.name]
        sched = int(m["sched"])
        starts = int(m["starts"])
        benched = int(m["benched"])
        util_pct = round((starts / sched) * 100.0, 1) if sched > 0 else 0.0
        eff_fppg = round(m["captured"] / sched, 2) if sched > 0 else 0.0

        player_utils.append(
            PlayerUtilization(
                name=p.name,
                nba_team=p.nba_team,
                primary_pos=p.primary_pos,
                raw_fppg=p.fppg,
                scheduled_games=sched,
                started_games=starts,
                benched_games=benched,
                utilization_pct=util_pct,
                effective_fppg=eff_fppg,
                captured_fp_week=round(m["captured"] / weeks, 1),
                stranded_fp_week=round(m["stranded"] / weeks, 1),
                marginal_fp_week=marginal_wk,
                is_ir=p.is_ir,
                median_fppg=p.median_fppg,
            )
        )

    player_utils.sort(key=lambda u: (u.primary_pos, -u.marginal_fp_week))

    # Position summaries (current_count reflects end-of-window roster composition after IR activations/drops)
    pos_order = [pos_key for pos_key in ("G", "F", "C") if pos_key in limits or pos_key in targets]
    for pos_key in sorted(set(limits) | set(targets)):
        if pos_key not in pos_order:
            pos_order.append(pos_key)

    end_rostered_names = {p.name for p in active_sim_players if p.is_rostered_non_ir_on(end_date)}
    pos_summaries: list[PositionBalanceSummary] = []
    for pos in pos_order:
        group = [u for u in player_utils if u.primary_pos == pos]
        end_count = sum(1 for u in group if u.name in end_rostered_names)
        sched = sum(u.scheduled_games for u in group)
        starts = sum(u.started_games for u in group)
        benched = sum(u.benched_games for u in group)
        util_pct = round((starts / sched) * 100.0, 1) if sched > 0 else 0.0
        cap_wk = round(sum(u.captured_fp_week for u in group), 1)
        str_wk = round(sum(u.stranded_fp_week for u in group), 1)
        pos_summaries.append(
            PositionBalanceSummary(
                position=pos,
                current_count=end_count,
                target_count=targets.get(pos, limits.get(pos, 0)),
                active_limit=limits.get(pos, 0),
                scheduled_games=sched,
                started_games=starts,
                benched_games=benched,
                utilization_pct=util_pct,
                captured_fp_week=cap_wk,
                stranded_fp_week=str_wk,
                empty_slot_days=empty_days.get(pos, 0),
            )
        )

    # Counterfactual rebalance scenarios: surplus positions -> deficit positions
    all_sched_teams = sorted({t for day in daily_playing_teams for t in day})
    roster_lookup = {}
    for r in (all_rosters or {}).values():
        for entry in r.entries:
            roster_lookup[normalize_player_name(entry.name)] = (entry, r)

    surplus_positions = [s.position for s in pos_summaries if s.current_count > s.target_count or s.stranded_fp_week > 0]
    deficit_positions = [s.position for s in pos_summaries if s.current_count < s.target_count]
    if not deficit_positions:
        deficit_positions = [s.position for s in pos_summaries if s.position not in surplus_positions and s.empty_slot_days > 0]

    full_window_names = {
        p.name for p in active_sim_players if p.available_from is None and p.dropped_on is None and not p.is_ir and not p.is_out
    }

    scenarios: list[RebalanceScenario] = []
    for from_pos in surplus_positions:
        # Prefer healthy full-window players for apples-to-apples counterfactual swaps
        pos_candidates = [u for u in player_utils if u.primary_pos == from_pos and u.scheduled_games > 0 and u.name in full_window_names]
        if not pos_candidates:
            pos_candidates = [
                u for u in player_utils if u.primary_pos == from_pos and u.scheduled_games > 0 and u.name in end_rostered_names
            ]
        if not pos_candidates:
            pos_candidates = [u for u in player_utils if u.primary_pos == from_pos and u.scheduled_games > 0]
        if not pos_candidates:
            continue
        weakest = min(pos_candidates, key=lambda u: (u.marginal_fp_week, u.raw_fppg))

        for to_pos in deficit_positions:
            if to_pos == from_pos:
                continue
            eq_gain = _median_swap_gain_fp_week(
                base_players=active_sim_players,
                remove_name=weakest.name,
                new_pos=to_pos,
                new_fppg=weakest.raw_fppg,
                daily_playing_teams=daily_playing_teams,
                active_limits=limits,
                baseline_captured_fpts=total_cap,
                candidate_teams=all_sched_teams,
                start_date=base_date,
            )
            breakeven = _solve_breakeven_fppg(
                base_players=active_sim_players,
                remove_name=weakest.name,
                new_pos=to_pos,
                candidate_out_fppg=weakest.raw_fppg,
                daily_playing_teams=daily_playing_teams,
                active_limits=limits,
                baseline_captured_fpts=total_cap,
                candidate_teams=all_sched_teams,
                start_date=base_date,
            )
            tax = round(weakest.raw_fppg - breakeven, 2)

            waiver_name = ""
            waiver_fppg = 0.0
            waiver_median_fppg: float | None = None
            waiver_gain: float | None = None
            if all_rosters:
                waiver_pool: list[TradePlayerProfile] = find_best_waiver_pickups(
                    stats_by_name=stats_by_name,
                    injuries_by_name=injuries_by_name,
                    roster_lookup=roster_lookup,
                    player_positions_by_name=player_positions_by_name,
                    needed_positions={to_pos},
                    limit=20,
                )
                pos_waivers = [w for w in waiver_pool if to_pos in w.positions]
                if pos_waivers:
                    best_w = pos_waivers[0]
                    waiver_name = best_w.name
                    waiver_fppg = best_w.recent_fppg if fppg_source == "recent" else best_w.season_fppg
                    waiver_median_fppg = best_w.recent_median_fpts if fppg_source == "recent" else best_w.season_median_fpts
                    removed_obj = next((p for p in active_sim_players if p.name == weakest.name), None)
                    without_weakest = [p for p in active_sim_players if p.name != weakest.name]
                    w_sim = SimPlayer(
                        name=best_w.name,
                        nba_team=best_w.nba_team,
                        primary_pos=to_pos,
                        eligible_positions=best_w.positions or (to_pos,),
                        fppg=waiver_fppg,
                        median_fppg=waiver_median_fppg,
                        dropped_on=removed_obj.dropped_on if removed_obj else None,
                    )
                    w_cap, _, _, _ = simulate_schedule(without_weakest + [w_sim], daily_playing_teams, limits, start_date=base_date)
                    waiver_gain = round((w_cap - total_cap) / weeks, 1)

            scenarios.append(
                RebalanceScenario(
                    from_pos=from_pos,
                    to_pos=to_pos,
                    candidate_out_name=weakest.name,
                    candidate_out_fppg=weakest.raw_fppg,
                    candidate_out_marginal_fp_week=weakest.marginal_fp_week,
                    equal_talent_gain_fp_week=eq_gain,
                    breakeven_fppg=breakeven,
                    positional_tax_fppg=tax,
                    waiver_pickup_name=waiver_name,
                    waiver_pickup_fppg=waiver_fppg,
                    waiver_gain_fp_week=waiver_gain,
                    waiver_pickup_median_fppg=waiver_median_fppg,
                )
            )

    scenarios.sort(key=lambda s: s.equal_talent_gain_fp_week, reverse=True)

    return BalanceAnalysisResult(
        team_name=roster.team_name,
        days_simulated=days_count,
        included_ir=include_ir,
        total_captured_fp_week=round(total_cap / weeks, 1),
        total_stranded_fp_week=round(total_stranded / weeks, 1),
        total_benched_games=sum(s.benched_games for s in pos_summaries),
        total_empty_slot_days=sum(s.empty_slot_days for s in pos_summaries),
        use_return_dates=use_return_dates,
        timeline_events=timeline_events,
        dropped_players=dropped_notes,
        positions=pos_summaries,
        players=player_utils,
        scenarios=scenarios,
    )


def format_balance_report(result: BalanceAnalysisResult) -> str:
    """Format a readable roster balance, injury timeline, bench-overflow, and rebalance report."""
    if result.use_return_dates:
        mode_note = " (return-date-aware timeline)"
    elif result.included_ir:
        mode_note = " (steady-state all healthy)"
    else:
        mode_note = " (active/bench only)"

    lines = [
        f"Roster Balance & Positional Overflow Analysis: {result.team_name}",
        f"Simulated next {result.days_simulated} days ({result.days_simulated / 7.0:.1f} wks){mode_note}",
    ]
    if result.timeline_events:
        lines.append("")
        lines.append("INJURY & ROSTER TIMELINE:")
        for ev in result.timeline_events:
            lines.append(f"  - {ev}")
    elif result.dropped_players:
        lines.append(f"Dropped to fit roster cap: {', '.join(result.dropped_players)}")

    lines.extend(
        [
            "",
            f"Team Output: {result.total_captured_fp_week:.1f} FP/wk captured | "
            f"{result.total_stranded_fp_week:.1f} FP/wk left on bench ({result.total_benched_games} stranded games) | "
            f"{result.total_empty_slot_days} empty active slot-days",
            "",
            "BY POSITION:",
            f"{'Pos':<4} {'Roster':<9} {'Active':<7} {'Sched':>5} {'Start':>5} {'Bench':>5} "
            f"{'Util%':>6} {'Cap/wk':>8} {'Left/wk':>8} {'Empty':>6}",
            "-" * 74,
        ]
    )
    for s in result.positions:
        roster_str = f"{s.current_count}/{s.target_count}"
        lines.append(
            f"{s.position:<4} {roster_str:<9} {s.active_limit:<7} {s.scheduled_games:>5} {s.started_games:>5} "
            f"{s.benched_games:>5} {s.utilization_pct:>5.1f}% {s.captured_fp_week:>8.1f} "
            f"{s.stranded_fp_week:>8.1f} {s.empty_slot_days:>6}"
        )

    lines.append("")
    lines.append("PER-PLAYER UTILIZATION & TRUE MARGINAL VALUE:")
    lines.append(f"{'Pos':<4} {'Player':<22} {'Avg':>6} {'Med':>6} {'Eff':>6} {'Start%':>7} {'Benched':>7} {'Marg/wk':>8}")
    lines.append("-" * 75)
    for u in result.players:
        ir_tag = " [IR]" if u.is_ir else ""
        med_str = f"{u.median_fppg:>6.1f}" if u.median_fppg is not None else f"{'-':>6}"
        lines.append(
            f"{u.primary_pos:<4} {(u.name + ir_tag)[:22]:<22} {u.raw_fppg:>6.1f} {med_str} {u.effective_fppg:>6.1f} "
            f"{u.utilization_pct:>6.1f}% {u.benched_games:>7} {u.marginal_fp_week:>8.1f}"
        )

    if result.scenarios:
        lines.append("")
        lines.append("COUNTERFACTUAL REBALANCE IMPACT (BPA vs. POSITIONAL FIT):")
        for sc in result.scenarios:
            lines.append(
                f"- {sc.from_pos} -> {sc.to_pos} (swapping out {sc.candidate_out_name}, "
                f"{sc.candidate_out_fppg:.1f} FP/G, {sc.candidate_out_marginal_fp_week:.1f} marg FP/wk):"
            )
            lines.append(f"    Equal-talent {sc.to_pos} ({sc.candidate_out_fppg:.1f} FP/G): " f"{sc.equal_talent_gain_fp_week:+.1f} FP/wk")
            if sc.positional_tax_fppg > 0:
                lines.append(
                    f"    Breakeven {sc.to_pos}: {sc.breakeven_fppg:.1f} FP/G "
                    f"({sc.positional_tax_fppg:+.1f} FP/G positional tax you can afford in a trade)"
                )
            else:
                lines.append(
                    f"    Breakeven {sc.to_pos}: {sc.breakeven_fppg:.1f} FP/G " "(no positional penalty; keep best player available)"
                )
            if sc.waiver_pickup_name and sc.waiver_gain_fp_week is not None:
                med_note = f" / {sc.waiver_pickup_median_fppg:.1f} med" if sc.waiver_pickup_median_fppg is not None else ""
                lines.append(
                    f"    Best waiver {sc.to_pos} right now: {sc.waiver_pickup_name} "
                    f"({sc.waiver_pickup_fppg:.1f} avg{med_note} FP/G) -> {sc.waiver_gain_fp_week:+.1f} FP/wk net"
                )

    return "\n".join(lines)
