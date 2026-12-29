"""Roster positional balance simulator and counterfactual rebalance analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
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
    is_ir: bool = False
    is_out: bool = False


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
    dropped_players: list[str] = field(default_factory=list)
    positions: list[PositionBalanceSummary] = field(default_factory=list)
    players: list[PlayerUtilization] = field(default_factory=list)
    scenarios: list[RebalanceScenario] = field(default_factory=list)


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
) -> tuple[
    float,
    float,
    dict[str, dict[str, float]],
    dict[str, int],
]:
    """Simulate optimal daily lineups across `daily_playing_teams`.

    Returns:
        total_captured_fpts, total_stranded_fpts, per_player_metrics, empty_slot_days_by_pos
    """
    slots = _expand_slots(active_limits)
    per_player: dict[str, dict[str, float]] = {
        p.name: {"sched": 0.0, "starts": 0.0, "benched": 0.0, "captured": 0.0, "stranded": 0.0} for p in players
    }
    empty_days: dict[str, int] = {pos: 0 for pos in active_limits}
    total_captured = 0.0
    total_stranded = 0.0

    for teams_today in daily_playing_teams:
        playing = [p for p in players if p.nba_team in teams_today and not p.is_out]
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
) -> float:
    """Compute median weekly FP gain of replacing `remove_name` with a `new_pos` player of `new_fppg`."""
    weeks = max(len(daily_playing_teams) / 7.0, 1e-6)
    without_player = [p for p in base_players if p.name != remove_name]
    gains: list[float] = []

    for team_code in candidate_teams:
        incoming = SimPlayer(
            name="__COUNTERFACTUAL__",
            nba_team=team_code,
            primary_pos=new_pos,
            eligible_positions=(new_pos,),
            fppg=new_fppg,
        )
        cap, _, _, _ = simulate_schedule(without_player + [incoming], daily_playing_teams, active_limits)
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
    all_rosters: dict[str, TeamRoster] | None = None,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
) -> BalanceAnalysisResult:
    """Simulate multi-week roster utilization, bench overflow, marginal value, and positional swaps."""
    limits = dict(active_limits or {"G": 4, "F": 4, "C": 2})
    targets = dict(target_roster or {"G": 6, "F": 6, "C": 3})
    days_count = len(daily_playing_teams)
    weeks = max(days_count / 7.0, 1e-6)
    out_statuses = {"OUT", "O", "SUSPENDED", "INJ", "IR"}

    explicit_drop_keys: set[str] = set()
    dropped_notes: list[str] = []
    for query in drop_queries or []:
        resolved_key = resolve_player_name(query, stats_by_name, {roster.team_id: roster})
        explicit_drop_keys.add(resolved_key)

    sim_players: list[SimPlayer] = []
    for entry in roster.entries:
        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        if is_ir and not include_ir:
            continue

        key = normalize_player_name(entry.name)
        if key in explicit_drop_keys:
            dropped_notes.append(f"{entry.name} (manual)")
            continue
        stats = stats_by_name.get(key)
        injury = injuries_by_name.get(key)
        is_out = not include_ir and injury is not None and injury.status.strip().upper() in out_statuses

        fppg = 0.0
        if fppg_source == "season" and stats and stats.season_fppg is not None:
            fppg = stats.season_fppg
        elif fppg_source == "fantrax" and entry.fantrax_fppg is not None:
            fppg = entry.fantrax_fppg
        elif stats and stats.recent_fppg is not None:
            fppg = stats.recent_fppg
        elif stats and stats.season_fppg is not None:
            fppg = stats.season_fppg
        elif entry.fantrax_fppg is not None:
            fppg = entry.fantrax_fppg

        if fppg <= 0:
            continue

        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (stats.nba_team if stats else "")
        sim_players.append(
            SimPlayer(
                name=entry.name,
                nba_team=nba_team,
                primary_pos=primary,
                eligible_positions=eligible,
                fppg=round(fppg, 2),
                is_ir=is_ir,
                is_out=is_out,
            )
        )

    # Enforce roster size cap (e.g. 15 players when activating IR players) by auto-dropping
    # the player with the lowest leave-one-out marginal weekly value.
    if max_roster_size is not None and max_roster_size > 0:
        while len(sim_players) > max_roster_size:
            curr_cap, _, _, _ = simulate_schedule(sim_players, daily_playing_teams, limits)
            # Prefer dropping non-IR players if available (since the user asked to activate IR)
            droppable = [p for p in sim_players if not p.is_ir] or list(sim_players)
            lowest_player: SimPlayer | None = None
            lowest_marginal = float("inf")
            for cand in droppable:
                without_c = [other for other in sim_players if other.name != cand.name]
                cap_without, _, _, _ = simulate_schedule(without_c, daily_playing_teams, limits)
                marg = (curr_cap - cap_without) / weeks
                if marg < lowest_marginal or (marg == lowest_marginal and lowest_player is not None and cand.fppg < lowest_player.fppg):
                    lowest_marginal = marg
                    lowest_player = cand
            if lowest_player is None:
                break
            sim_players = [p for p in sim_players if p.name != lowest_player.name]
            dropped_notes.append(f"{lowest_player.name} ({lowest_player.primary_pos}, auto-dropped at {lowest_marginal:.1f} marg FP/wk)")

    total_cap, total_stranded, per_player_raw, empty_days = simulate_schedule(sim_players, daily_playing_teams, limits)

    # Leave-one-out marginal weekly value for each simulated player
    player_utils: list[PlayerUtilization] = []
    for p in sim_players:
        without_p = [other for other in sim_players if other.name != p.name]
        cap_without, _, _, _ = simulate_schedule(without_p, daily_playing_teams, limits)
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
            )
        )

    player_utils.sort(key=lambda u: (u.primary_pos, -u.marginal_fp_week))

    # Position summaries
    pos_order = [pos_key for pos_key in ("G", "F", "C") if pos_key in limits or pos_key in targets]
    for pos_key in sorted(set(limits) | set(targets)):
        if pos_key not in pos_order:
            pos_order.append(pos_key)

    pos_summaries: list[PositionBalanceSummary] = []
    for pos in pos_order:
        group = [u for u in player_utils if u.primary_pos == pos]
        sched = sum(u.scheduled_games for u in group)
        starts = sum(u.started_games for u in group)
        benched = sum(u.benched_games for u in group)
        util_pct = round((starts / sched) * 100.0, 1) if sched > 0 else 0.0
        cap_wk = round(sum(u.captured_fp_week for u in group), 1)
        str_wk = round(sum(u.stranded_fp_week for u in group), 1)
        pos_summaries.append(
            PositionBalanceSummary(
                position=pos,
                current_count=len(group),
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

    scenarios: list[RebalanceScenario] = []
    for from_pos in surplus_positions:
        # Lowest marginal weekly value healthy player at surplus position
        pos_candidates = [u for u in player_utils if u.primary_pos == from_pos and u.scheduled_games > 0]
        if not pos_candidates:
            continue
        weakest = min(pos_candidates, key=lambda u: (u.marginal_fp_week, u.raw_fppg))

        for to_pos in deficit_positions:
            if to_pos == from_pos:
                continue
            eq_gain = _median_swap_gain_fp_week(
                base_players=sim_players,
                remove_name=weakest.name,
                new_pos=to_pos,
                new_fppg=weakest.raw_fppg,
                daily_playing_teams=daily_playing_teams,
                active_limits=limits,
                baseline_captured_fpts=total_cap,
                candidate_teams=all_sched_teams,
            )
            breakeven = _solve_breakeven_fppg(
                base_players=sim_players,
                remove_name=weakest.name,
                new_pos=to_pos,
                candidate_out_fppg=weakest.raw_fppg,
                daily_playing_teams=daily_playing_teams,
                active_limits=limits,
                baseline_captured_fpts=total_cap,
                candidate_teams=all_sched_teams,
            )
            tax = round(weakest.raw_fppg - breakeven, 2)

            waiver_name = ""
            waiver_fppg = 0.0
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
                    without_weakest = [p for p in sim_players if p.name != weakest.name]
                    w_sim = SimPlayer(
                        name=best_w.name,
                        nba_team=best_w.nba_team,
                        primary_pos=to_pos,
                        eligible_positions=best_w.positions or (to_pos,),
                        fppg=waiver_fppg,
                    )
                    w_cap, _, _, _ = simulate_schedule(without_weakest + [w_sim], daily_playing_teams, limits)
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
                )
            )

    scenarios.sort(key=lambda s: s.equal_talent_gain_fp_week, reverse=True)

    return BalanceAnalysisResult(
        team_name=roster.team_name,
        days_simulated=days_count,
        included_ir=include_ir,
        dropped_players=dropped_notes,
        total_captured_fp_week=round(total_cap / weeks, 1),
        total_stranded_fp_week=round(total_stranded / weeks, 1),
        total_benched_games=sum(s.benched_games for s in pos_summaries),
        total_empty_slot_days=sum(s.empty_slot_days for s in pos_summaries),
        positions=pos_summaries,
        players=player_utils,
        scenarios=scenarios,
    )


def format_balance_report(result: BalanceAnalysisResult) -> str:
    """Format a readable roster balance, bench-overflow, and counterfactual rebalance report."""
    ir_note = " (incl. IR)" if result.included_ir else " (active/bench only)"
    lines = [
        f"Roster Balance & Positional Overflow Analysis: {result.team_name}",
        f"Simulated next {result.days_simulated} days ({result.days_simulated / 7.0:.1f} wks){ir_note}",
    ]
    if result.dropped_players:
        lines.append(f"Dropped to fit roster cap: {', '.join(result.dropped_players)}")
    lines.extend(
        [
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
    lines.append(f"{'Pos':<4} {'Player':<22} {'Raw':>6} {'Eff':>6} {'Start%':>7} {'Benched':>7} {'Marg/wk':>8}")
    lines.append("-" * 68)
    for u in result.players:
        ir_tag = " [IR]" if u.is_ir else ""
        lines.append(
            f"{u.primary_pos:<4} {(u.name + ir_tag)[:22]:<22} {u.raw_fppg:>6.1f} {u.effective_fppg:>6.1f} "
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
                lines.append(
                    f"    Best waiver {sc.to_pos} right now: {sc.waiver_pickup_name} "
                    f"({sc.waiver_pickup_fppg:.1f} FP/G) -> {sc.waiver_gain_fp_week:+.1f} FP/wk net"
                )

    return "\n".join(lines)
