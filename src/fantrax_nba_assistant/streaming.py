"""Waiver-wire streaming optimizer: empty active slot-days, net usable points, and multi-add chains."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from statistics import median

from fantrax_nba_assistant.balance import SimPlayer, _expand_slots, _match_day_optimal, _parse_iso_date
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name
from fantrax_nba_assistant.trade import resolve_player_name

_HARD_OUT_STATUSES = {"OUT", "O", "SUSPENDED", "INJ", "IR"}
_SOFT_INJURY_STATUSES = {"DAY-TO-DAY", "DTD", "QUESTIONABLE", "GTD", "DOUBTFUL"}
_DEFAULT_ACTIVE_LIMITS: dict[str, int] = {"G": 4, "F": 4, "C": 2}


@dataclass(frozen=True)
class DaySlotAvailability:
    """Active slot utilization and open streaming capacity on one calendar day."""

    day: date
    started_count: int
    benched_count: int
    open_slots: tuple[str, ...]
    open_slots_by_pos: dict[str, int] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Short readable date label (e.g. 'Tue 12/29')."""
        return f"{self.day.strftime('%a')} {self.day.month}/{self.day.day}"


@dataclass(frozen=True)
class StreamCandidate:
    """Evaluated waiver-wire streaming target for the active matchup window."""

    name: str
    nba_team: str
    positions: tuple[str, ...]
    fppg: float
    median_fppg: float
    season_gp: int
    games_in_window: int
    usable_games: int
    off_night_games: int
    game_dates: tuple[date, ...]
    has_b2b: bool
    net_fpts_added: float
    net_median_added: float
    raw_add_fpts: float
    injury_status: str = ""


@dataclass(frozen=True)
class StreamChainStep:
    """One leg of a streaming plan across the matchup window."""

    player_name: str
    nba_team: str
    positions: tuple[str, ...]
    fppg: float
    start_day: date
    end_day: date
    game_dates: tuple[date, ...]
    usable_games: int
    net_fpts_added: float
    slot_index: int = 1


@dataclass(frozen=True)
class StreamFinderResult:
    """Full waiver streaming analysis for a target matchup period or date window."""

    team_name: str
    window_label: str
    start_date: date
    end_date: date
    fppg_source: str
    dropped_player_name: str
    dropped_player_fppg: float
    dropped_player_marginal_pts: float
    baseline_points: float
    total_open_slot_days: int
    stream_slots: int = 1
    requested_stream_slots: int = 1
    waiver_cutline_fppg: float = 0.0
    max_drop_fppg: float = 0.0
    protected_keepers: list[tuple[str, float]] = field(default_factory=list)
    drop_warnings: list[str] = field(default_factory=list)
    dropped_players: list[tuple[str, float, float]] = field(default_factory=list)
    total_dropped_marginal_pts: float = 0.0
    day_availability: list[DaySlotAvailability] = field(default_factory=list)
    candidates: list[StreamCandidate] = field(default_factory=list)
    chain_steps: list[StreamChainStep] = field(default_factory=list)
    chain_total_net_fpts: float = 0.0
    chain_total_usable_games: int = 0
    claims_remaining: int | None = None
    pending_claims_count: int = 0
    reserved_claims: int = 0
    usable_claims: int | None = None
    pending_claim_details: list[str] = field(default_factory=list)
    effective_max_adds: int = 0
    locked_games_note: str = ""


def _resolve_fppg_and_median(
    stats: PlayerStats | None,
    fantrax_fppg: float | None,
    fppg_source: str,
) -> tuple[float, float]:
    src = fppg_source.strip().lower()
    seas = stats.season_fppg if (stats and stats.season_fppg is not None) else None
    rec = stats.recent_fppg if (stats and stats.recent_fppg is not None) else None
    seas_med = stats.season_median_fpts if (stats and stats.season_median_fpts is not None) else None
    rec_med = stats.recent_median_fpts if (stats and stats.recent_median_fpts is not None) else None

    if src == "season":
        avg = seas if seas is not None else (rec if rec is not None else (fantrax_fppg or 0.0))
        med = seas_med if seas_med is not None else (rec_med if rec_med is not None else avg)
    elif src == "blended":
        if seas is not None and rec is not None:
            avg = 0.5 * seas + 0.5 * rec
        else:
            avg = seas if seas is not None else (rec if rec is not None else (fantrax_fppg or 0.0))
        if seas_med is not None and rec_med is not None:
            med = 0.5 * seas_med + 0.5 * rec_med
        else:
            med = seas_med if seas_med is not None else (rec_med if rec_med is not None else avg)
    else:
        avg = rec if rec is not None else (seas if seas is not None else (fantrax_fppg or 0.0))
        med = rec_med if rec_med is not None else (seas_med if seas_med is not None else avg)

    return round(avg, 2), round(med, 2)


def _simulate_window_totals(
    players: list[SimPlayer],
    window_days: list[date],
    schedule_by_date: dict[date, set[str]],
    slots: list[str],
    *,
    track_player: str = "",
) -> tuple[float, float, int]:
    """Return (total_mean_fpts, total_median_fpts, tracked_player_starts) over `window_days`."""
    total_mean = 0.0
    total_med = 0.0
    tracked_starts = 0
    for day in window_days:
        teams_today = schedule_by_date.get(day, set())
        if not teams_today:
            continue
        playing = [p for p in players if p.nba_team in teams_today and p.is_available_on(day)]
        started, _, _ = _match_day_optimal(playing, slots)
        for sp in started:
            total_mean += sp.fppg
            total_med += sp.median_fppg if sp.median_fppg is not None else sp.fppg
            if track_player and sp.name == track_player:
                tracked_starts += 1
    return total_mean, total_med, tracked_starts


def _has_back_to_back(dates: list[date]) -> bool:
    for idx in range(len(dates) - 1):
        if (dates[idx + 1] - dates[idx]).days == 1:
            return True
    return False


def _build_streaming_chain(
    base_without_drop: list[SimPlayer],
    baseline_points: float,
    window_days: list[date],
    schedule_by_date: dict[date, set[str]],
    slots: list[str],
    pool: list[SimPlayer],
    max_adds: int,
    slot_index: int = 1,
) -> tuple[list[StreamChainStep], float, int]:
    """Find an optimal 1-roster-slot streaming sequence of up to `max_adds` sequential pickups.

    Uses exact dynamic programming over `(day_idx, adds_used)` where each leg holds one
    waiver player for a contiguous sub-range of days `[start_idx, end_idx]` (inclusive).
    """
    if max_adds <= 0 or not window_days or not pool:
        return [], 0.0, 0

    n_days = len(window_days)
    # Precompute daily marginal value of holding each candidate on day d (relative to base_without_drop)
    base_daily: list[float] = []
    for day in window_days:
        teams_today = schedule_by_date.get(day, set())
        playing = [p for p in base_without_drop if p.nba_team in teams_today and p.is_available_on(day)]
        started, _, _ = _match_day_optimal(playing, slots)
        base_daily.append(sum(p.fppg for p in started))

    # Restrict DP pool to top 35 candidates by raw points in window to keep DP instantaneous (<20ms)
    cand_daily_gain: list[list[float]] = []
    cand_daily_used: list[list[bool]] = []
    ranked_pool: list[tuple[float, SimPlayer, list[float], list[bool]]] = []
    for cand in pool:
        gains: list[float] = []
        used: list[bool] = []
        for idx, day in enumerate(window_days):
            teams_today = schedule_by_date.get(day, set())
            if cand.nba_team not in teams_today or not cand.is_available_on(day):
                gains.append(0.0)
                used.append(False)
                continue
            playing = [p for p in base_without_drop if p.nba_team in teams_today and p.is_available_on(day)] + [cand]
            started, _, _ = _match_day_optimal(playing, slots)
            new_pts = sum(p.fppg for p in started)
            did_start = any(p.name == cand.name for p in started)
            gains.append(max(0.0, new_pts - base_daily[idx]))
            used.append(did_start)
        total_g = sum(gains)
        if total_g > 0:
            ranked_pool.append((total_g, cand, gains, used))

    ranked_pool.sort(key=lambda item: item[0], reverse=True)
    top_pool = ranked_pool[:35]
    if not top_pool:
        return [], 0.0, 0

    cands = [item[1] for item in top_pool]
    cand_daily_gain = [item[2] for item in top_pool]
    cand_daily_used = [item[3] for item in top_pool]

    # Prefix sums for O(1) segment queries
    n_cands = len(cands)
    prefix_gain = [[0.0] * (n_days + 1) for _ in range(n_cands)]
    prefix_used = [[0] * (n_days + 1) for _ in range(n_cands)]
    for c_idx in range(n_cands):
        for d in range(n_days):
            prefix_gain[c_idx][d + 1] = prefix_gain[c_idx][d] + cand_daily_gain[c_idx][d]
            prefix_used[c_idx][d + 1] = prefix_used[c_idx][d] + (1 if cand_daily_used[c_idx][d] else 0)

    # Best single candidate for any half-open interval [i, j) (top 3 kept so we never re-add a dropped player)
    best_seg_top: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for i in range(n_days):
        for j in range(i + 1, n_days + 1):
            ranked_seg = sorted(
                ((prefix_gain[c_idx][j] - prefix_gain[c_idx][i], c_idx) for c_idx in range(n_cands)),
                key=lambda item: item[0],
                reverse=True,
            )
            best_seg_top[(i, j)] = [(val, c_idx) for val, c_idx in ranked_seg[: max(3, max_adds + 1)] if val > 0]

    # DP[k][j] = max raw gain over days [0, j) using at most k distinct sequential adds
    dp: list[list[float]] = [[0.0] * (n_days + 1) for _ in range(max_adds + 1)]
    parent: list[list[tuple[int, int] | None]] = [[None] * (n_days + 1) for _ in range(max_adds + 1)]

    def _prior_players(k_idx: int, j_idx: int) -> set[int]:
        used: set[int] = set()
        ck, cj = k_idx, j_idx
        while ck > 0 and cj > 0:
            st = parent[ck][cj]
            if st is None:
                ck -= 1
                continue
            used.add(st[1])
            cj = st[0]
            ck -= 1
        return used

    for k in range(1, max_adds + 1):
        for j in range(1, n_days + 1):
            # Option 1: use fewer adds
            dp[k][j] = dp[k - 1][j]
            parent[k][j] = None
            # Option 2: add a player not already dropped earlier for [i, j)
            for i in range(j):
                already_used = _prior_players(k - 1, i)
                for seg_val, seg_c in best_seg_top[(i, j)]:
                    if seg_c in already_used:
                        continue
                    total_val = dp[k - 1][i] + seg_val
                    if total_val > dp[k][j] + 1e-6:
                        dp[k][j] = total_val
                        parent[k][j] = (i, seg_c)
                    break

    # Reconstruct segments
    raw_segments: list[tuple[int, int, int]] = []
    cur_k = max_adds
    cur_j = n_days
    while cur_k > 0 and cur_j > 0:
        step = parent[cur_k][cur_j]
        if step is None:
            cur_k -= 1
            continue
        prev_i, c_idx = step
        raw_segments.append((prev_i, cur_j, c_idx))
        cur_j = prev_i
        cur_k -= 1
    raw_segments.reverse()

    # Merge adjacent segments if they picked the same player
    merged: list[tuple[int, int, int]] = []
    for seg in raw_segments:
        if merged and merged[-1][2] == seg[2]:
            merged[-1] = (merged[-1][0], seg[1], seg[2])
        else:
            merged.append(seg)

    steps: list[StreamChainStep] = []
    total_stream_gain_over_empty = 0.0
    total_usable = 0
    for start_i, end_j, c_idx in merged:
        cand = cands[c_idx]
        leg_gain = prefix_gain[c_idx][end_j] - prefix_gain[c_idx][start_i]
        leg_used = prefix_used[c_idx][end_j] - prefix_used[c_idx][start_i]
        if leg_used <= 0 or leg_gain <= 0:
            continue
        leg_dates = tuple(window_days[d] for d in range(start_i, end_j) if cand_daily_used[c_idx][d])
        total_stream_gain_over_empty += leg_gain
        total_usable += leg_used
        steps.append(
            StreamChainStep(
                player_name=cand.name,
                nba_team=cand.nba_team,
                positions=cand.eligible_positions,
                fppg=cand.fppg,
                start_day=window_days[start_i],
                end_day=window_days[end_j - 1],
                game_dates=leg_dates,
                usable_games=leg_used,
                net_fpts_added=round(leg_gain, 1),
                slot_index=slot_index,
            )
        )

    base_without_pts = sum(base_daily)
    net_vs_current_roster = round((base_without_pts + total_stream_gain_over_empty) - baseline_points, 1)
    return steps, net_vs_current_roster, total_usable


def _generate_add_splits(stream_slots: int, max_adds: int) -> list[tuple[int, ...]]:
    """Generate sensible allocations of `max_adds` across `stream_slots` streaming spots."""
    if stream_slots <= 1:
        return [(max_adds,)]
    if max_adds <= stream_slots:
        # 1 add per active slot up to max_adds
        return [tuple(1 if i < max_adds else 0 for i in range(stream_slots))]
    if stream_slots == 2:
        # Test every valid (k1, k2) split with k1 >= 1 and k2 >= 1
        return [(k1, max_adds - k1) for k1 in range(1, max_adds)]
    # For 3+ slots, distribute evenly with remainder on earlier slots
    base = max_adds // stream_slots
    rem = max_adds % stream_slots
    return [tuple(base + (1 if i < rem else 0) for i in range(stream_slots))]


def _build_multi_slot_streaming_plan(
    base_without_drops: list[SimPlayer],
    baseline_points: float,
    window_days: list[date],
    schedule_by_date: dict[date, set[str]],
    slots: list[str],
    pool: list[SimPlayer],
    *,
    stream_slots: int,
    max_adds: int,
) -> tuple[list[StreamChainStep], float, int]:
    """Optimize up to `stream_slots` concurrent streaming spots sharing `max_adds` total adds.

    Sequentially commits each slot's chosen players onto their active date ranges before
    optimizing the next slot so daily 4G/4F/2C limits and uniqueness are respected exactly.
    """
    if stream_slots <= 1:
        return _build_streaming_chain(
            base_without_drop=base_without_drops,
            baseline_points=baseline_points,
            window_days=window_days,
            schedule_by_date=schedule_by_date,
            slots=slots,
            pool=pool,
            max_adds=max_adds,
            slot_index=1,
        )

    best_steps: list[StreamChainStep] = []
    best_net = -1e9
    best_usable = 0

    for split in _generate_add_splits(stream_slots, max_adds):
        working_roster = list(base_without_drops)
        used_names: set[str] = set()
        plan_steps: list[StreamChainStep] = []

        for s_idx, slot_adds in enumerate(split, start=1):
            if slot_adds <= 0:
                continue
            avail_pool = [p for p in pool if p.name not in used_names]
            slot_steps, _, _ = _build_streaming_chain(
                base_without_drop=working_roster,
                baseline_points=baseline_points,
                window_days=window_days,
                schedule_by_date=schedule_by_date,
                slots=slots,
                pool=avail_pool,
                max_adds=slot_adds,
                slot_index=s_idx,
            )
            for st in slot_steps:
                used_names.add(st.player_name)
                plan_steps.append(st)
                # Commit this leg onto working_roster for its exact active dates
                working_roster.append(
                    SimPlayer(
                        name=st.player_name,
                        nba_team=st.nba_team,
                        primary_pos=st.positions[0] if st.positions else "G",
                        eligible_positions=st.positions,
                        fppg=st.fppg,
                        available_from=st.start_day,
                        dropped_on=st.end_day + timedelta(days=1),
                    )
                )

        # Verify exact joint window total against current baseline roster
        joint_mean, _, _ = _simulate_window_totals(working_roster, window_days, schedule_by_date, slots)
        net_vs_base = round(joint_mean - baseline_points, 1)
        total_usable = sum(st.usable_games for st in plan_steps)
        if net_vs_base > best_net + 1e-6 or (abs(net_vs_base - best_net) <= 1e-6 and total_usable > best_usable):
            best_net = net_vs_base
            best_steps = plan_steps
            best_usable = total_usable

    if not best_steps:
        return [], 0.0, 0
    return best_steps, best_net, best_usable


def find_streaming_targets(
    *,
    my_roster: TeamRoster,
    all_rosters: dict[str, TeamRoster],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    schedule_by_date: dict[date, set[str]],
    window_days: list[date],
    window_label: str = "",
    active_limits: dict[str, int] | None = None,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    drop_query: str = "",
    position_filter: str = "",
    fppg_source: str = "recent",
    stream_slots: int = 1,
    max_adds: int | None = None,
    max_drop_fppg: float | None = None,
    min_games: int = 5,
    top: int = 15,
    include_dtd: bool = False,
    claims_remaining: int | None = None,
    pending_claims_count: int = 0,
    reserve_claims: int = 0,
    pending_claim_details: list[str] | None = None,
    pending_claim_names: list[str] | None = None,
    pending_drop_names: list[str] | None = None,
    locked_teams_by_date: dict[date, set[str]] | None = None,
) -> StreamFinderResult:
    """Identify optimal waiver-wire streamers for your exact open active slots in `window_days`."""
    if not window_days:
        raise ValueError("No days in target streaming window.")

    limits = dict(active_limits or _DEFAULT_ACTIVE_LIMITS)
    slots = _expand_slots(limits)

    # Tipoff-aware lock handling: skip today entirely if every scheduled game today has already tipped off
    active_window = list(window_days)
    locked_map = locked_teams_by_date or {}
    locked_games_note = ""
    if len(active_window) > 1 and active_window[0] in locked_map:
        first_d = active_window[0]
        locked_first = locked_map.get(first_d) or set()
        sched_first = schedule_by_date.get(first_d, set())
        if locked_first:
            unlocked_first = sorted(sched_first - locked_first)
            if not unlocked_first:
                active_window = active_window[1:]
                locked_games_note = (
                    f"Skipped {first_d.strftime('%a')} {first_d.month}/{first_d.day} "
                    f"(all {len(sched_first)} scheduled teams already tipped off)"
                )
            else:
                locked_games_note = (
                    f"Tipoff lock ({first_d.strftime('%a')} {first_d.month}/{first_d.day}): "
                    f"{len(locked_first & sched_first)} teams locked; still open today: {', '.join(unlocked_first)}"
                )

    window_days = active_window
    start_d = window_days[0]
    end_d = window_days[-1]
    if window_label and locked_games_note.startswith("Skipped ") and ":" in window_label:
        prefix = window_label.split(":", 1)[0]
        label = f"{prefix}: {start_d.strftime('%b')} {start_d.day}-{end_d.strftime('%b')} {end_d.day}"
    else:
        label = window_label or f"{start_d.strftime('%b')} {start_d.day}-{end_d.strftime('%b')} {end_d.day}"

    locked_start_teams = locked_map.get(start_d) or set()
    tomorrow_d = start_d + timedelta(days=1)

    def _apply_drop(roster_list: list[SimPlayer], victim: SimPlayer) -> list[SimPlayer]:
        """Drop `victim`, preserving today's game if their NBA team already tipped off today."""
        if victim.nba_team in locked_start_teams:
            return [replace(p, dropped_on=tomorrow_d) if p.name == victim.name else p for p in roster_list]
        return [p for p in roster_list if p.name != victim.name]

    # Build current roster simulation objects (respecting injuries & return dates)
    my_sim_players: list[SimPlayer] = []
    for entry in my_roster.entries:
        name_key = normalize_player_name(entry.name)
        stats = stats_by_name.get(name_key)
        injury = injuries_by_name.get(name_key)
        fppg, med_fppg = _resolve_fppg_and_median(stats, entry.fantrax_fppg, fppg_source)
        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (stats.nba_team if stats else "")

        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        inj_status = (injury.status if injury else (entry.fantrax_injury_status or "")).strip().upper()
        is_hard_out = inj_status in _HARD_OUT_STATUSES
        is_soft_inj = inj_status in _SOFT_INJURY_STATUSES
        ret_date = _parse_iso_date(injury.return_date if injury else None)

        if is_ir:
            if ret_date is not None and ret_date <= end_d and fppg > 0:
                my_sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        median_fppg=med_fppg,
                        is_ir=True,
                        is_out=False,
                        available_from=max(ret_date, start_d),
                    )
                )
            continue

        if fppg <= 0:
            continue
        if is_hard_out:
            if ret_date is not None and ret_date <= end_d:
                my_sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        median_fppg=med_fppg,
                        is_ir=False,
                        is_out=False,
                        available_from=max(ret_date, start_d),
                    )
                )
            else:
                # Keep non-IR Out players with is_out=True so injured streamers (<= cutline) can be auto-dropped
                my_sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        median_fppg=med_fppg,
                        is_ir=False,
                        is_out=True,
                    )
                )
            continue
        if is_soft_inj and ret_date is not None and start_d < ret_date <= end_d:
            my_sim_players.append(
                SimPlayer(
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
            )
            continue

        my_sim_players.append(
            SimPlayer(
                name=entry.name,
                nba_team=nba_team,
                primary_pos=primary,
                eligible_positions=eligible,
                fppg=fppg,
                median_fppg=med_fppg,
                is_ir=False,
                is_out=False,
            )
        )

    # Baseline daily availability & total points before streaming
    day_availability: list[DaySlotAvailability] = []
    off_night_dates: set[date] = set()
    baseline_mean = 0.0
    baseline_med = 0.0
    for day in window_days:
        teams_today = schedule_by_date.get(day, set())
        playing = [p for p in my_sim_players if p.nba_team in teams_today and p.is_available_on(day)]
        started, benched, unused = _match_day_optimal(playing, slots)
        baseline_mean += sum(p.fppg for p in started)
        baseline_med += sum(p.median_fppg if p.median_fppg is not None else p.fppg for p in started)
        if unused:
            off_night_dates.add(day)
        day_availability.append(
            DaySlotAvailability(
                day=day,
                started_count=len(started),
                benched_count=len(benched),
                open_slots=tuple(unused),
                open_slots_by_pos=dict(Counter(unused)),
            )
        )

    # Collect all rostered players across the league and compute the dynamic waiver-wire cutline
    # (median blended FP/G of the top 10 healthy free agents -> represents "in the mix of waiver wire players")
    rostered_keys = {normalize_player_name(e.name) for r in all_rosters.values() for e in r.entries}
    waiver_blended_scores: list[float] = []
    for name_key, stats in stats_by_name.items():
        if name_key in rostered_keys:
            continue
        season_gp = stats.season_games_played if stats.season_games_played is not None else stats.games_played
        if season_gp < min_games:
            continue
        inj = injuries_by_name.get(name_key)
        if inj and inj.status.strip().upper() in (_HARD_OUT_STATUSES | _SOFT_INJURY_STATUSES):
            continue
        blended_val, _ = _resolve_fppg_and_median(stats, None, "blended")
        if blended_val > 0:
            waiver_blended_scores.append(blended_val)
    waiver_blended_scores.sort(reverse=True)
    top_waivers = waiver_blended_scores[:10]
    waiver_cutline = round(float(median(top_waivers)), 1) if top_waivers else 25.0
    effective_max_drop = round(max_drop_fppg, 1) if max_drop_fppg is not None else waiver_cutline

    # Long-term blended FP/G per rostered player (used for keeper protection so 2-game weeks don't drop stars)
    long_term_fppg_by_name: dict[str, float] = {}
    for entry in my_roster.entries:
        st_obj = stats_by_name.get(normalize_player_name(entry.name))
        lt_val, _ = _resolve_fppg_and_median(st_obj, entry.fantrax_fppg, "blended")
        long_term_fppg_by_name[entry.name] = lt_val

    # Choose players being dropped to open streaming spots while protecting keepers above `effective_max_drop`
    drop_queries = [q.strip() for q in drop_query.split(",") if q.strip()]
    requested_slots = max(1, stream_slots, len(drop_queries))

    dropped_sim_players: list[SimPlayer] = []
    dropped_records: list[tuple[str, float, float]] = []
    drop_warnings: list[str] = []
    remaining_for_drop = [p for p in my_sim_players if not p.is_ir]
    working_drop_roster = list(my_sim_players)
    working_pts = baseline_mean

    for dq in drop_queries:
        resolved_key = resolve_player_name(dq, stats_by_name, {my_roster.team_id: my_roster})
        matched = next((p for p in working_drop_roster if normalize_player_name(p.name) == resolved_key), None)
        if matched is not None and matched not in dropped_sim_players:
            next_roster = _apply_drop(working_drop_roster, matched)
            pts_after, _, _ = _simulate_window_totals(next_roster, window_days, schedule_by_date, slots)
            marg = round(working_pts - pts_after, 1)
            if abs(marg) < 0.05:
                marg = 0.0
            dropped_sim_players.append(matched)
            dropped_records.append((matched.name, matched.fppg, marg))
            working_drop_roster = next_roster
            working_pts = pts_after
            remaining_for_drop = [p for p in remaining_for_drop if p.name != matched.name]
            lt_score = long_term_fppg_by_name.get(matched.name, matched.fppg)
            if lt_score > effective_max_drop:
                drop_warnings.append(
                    f"Manual drop {matched.name} ({lt_score:.1f} blended FP/G) exceeds waiver cutline "
                    f"({effective_max_drop:.1f} FP/G) — high risk of being claimed by another GM."
                )

    # Auto-drop only players whose long-term value is in the waiver-wire mix (<= effective_max_drop)
    droppable_pool = [p for p in remaining_for_drop if long_term_fppg_by_name.get(p.name, p.fppg) <= effective_max_drop]
    protected_keepers = sorted(
        [
            (p.name, long_term_fppg_by_name.get(p.name, p.fppg))
            for p in remaining_for_drop
            if long_term_fppg_by_name.get(p.name, p.fppg) > effective_max_drop
        ],
        key=lambda item: item[1],
    )

    while len(dropped_sim_players) < requested_slots and droppable_pool:
        best_drop: tuple[float, float, SimPlayer] | None = None
        for cand_drop in droppable_pool:
            without_c = _apply_drop(working_drop_roster, cand_drop)
            pts_without, _, _ = _simulate_window_totals(without_c, window_days, schedule_by_date, slots)
            marg = working_pts - pts_without
            key_tuple = (marg, long_term_fppg_by_name.get(cand_drop.name, cand_drop.fppg))
            if best_drop is None or key_tuple < (best_drop[0], best_drop[1]):
                best_drop = (marg, key_tuple[1], cand_drop)
        if best_drop is None:
            break
        chosen_marg, _, chosen_p = best_drop
        dropped_sim_players.append(chosen_p)
        chosen_marg_rounded = round(chosen_marg, 1)
        if abs(chosen_marg_rounded) < 0.05:
            chosen_marg_rounded = 0.0
        dropped_records.append((chosen_p.name, chosen_p.fppg, chosen_marg_rounded))
        working_drop_roster = _apply_drop(working_drop_roster, chosen_p)
        working_pts -= chosen_marg
        droppable_pool = [p for p in droppable_pool if p.name != chosen_p.name]

    effective_slots = len(dropped_sim_players)
    if effective_slots < requested_slots:
        next_up = ", ".join(f"{name} ({val:.1f})" for name, val in protected_keepers[:3])
        next_note = f" Next-weakest protected keepers: {next_up}." if next_up else ""
        drop_warnings.append(
            f"Requested {requested_slots} streaming spot(s), but only {effective_slots} rostered player(s) "
            f"are at/below the waiver cutline (<= {effective_max_drop:.1f} blended FP/G).{next_note} "
            "Use --max-drop-fppg or --drop to override."
        )

    # Weekly claim-budget constraint (Claims Remaining - Pending Transactions - Manual Reserve)
    pending_cnt = max(0, int(pending_claims_count))
    reserve_cnt = max(0, int(reserve_claims))
    reserved_total = pending_cnt + reserve_cnt
    usable_claims: int | None = None
    if claims_remaining is not None:
        usable_claims = max(0, int(claims_remaining) - reserved_total)

    # Default adds: 2 per streaming slot, capped by usable weekly claims when known
    default_adds = 2 * max(1, effective_slots)
    if usable_claims is not None:
        if max_adds is not None and max_adds > usable_claims:
            drop_warnings.append(
                f"Requested {max_adds} add(s), capped to {usable_claims} usable weekly claim(s) "
                f"({claims_remaining} remaining - {reserved_total} pending/reserved)."
            )
        resolved_max_adds = min(max_adds if max_adds is not None else default_adds, usable_claims)
        if usable_claims == 0:
            drop_warnings.append(
                f"0 usable streaming claims remaining this week ({claims_remaining} remaining - "
                f"{reserved_total} pending/reserved); showing candidates for reference only."
            )
        elif effective_slots > usable_claims:
            drop_warnings.append(
                f"Reduced active streaming spots from {effective_slots} to {usable_claims} "
                f"to stay within your {usable_claims} usable weekly claim(s)."
            )
            effective_slots = usable_claims
            dropped_sim_players = dropped_sim_players[:effective_slots]
            dropped_records = dropped_records[:effective_slots]
            working_drop_roster = list(my_sim_players)
            for dp_keep in dropped_sim_players:
                working_drop_roster = _apply_drop(working_drop_roster, dp_keep)
            working_pts, _, _ = _simulate_window_totals(working_drop_roster, window_days, schedule_by_date, slots)
    else:
        resolved_max_adds = max_adds if max_adds is not None else default_adds

    # Warn if a recommended streaming drop is also the drop target of a pending waiver claim
    pending_drop_keys = {normalize_player_name(n) for n in (pending_drop_names or []) if n.strip()}
    for d_name, _, _ in dropped_records:
        if normalize_player_name(d_name) in pending_drop_keys:
            drop_warnings.append(
                f"{d_name} is the drop target on a pending waiver claim — if you drop them to stream now, "
                "update your pending claim's drop target to the newly streamed player."
            )

    dropped_player = dropped_sim_players[0] if dropped_sim_players else None
    dropped_marginal = dropped_records[0][2] if dropped_records else 0.0
    total_dropped_marginal = round(baseline_mean - working_pts, 1)

    # Single-add table compares 1-for-1 (dropping the first/weakest safe drop, or open spot if none droppable)
    base_without_first_drop = _apply_drop(my_sim_players, dropped_player) if dropped_player is not None else list(my_sim_players)
    base_without_all_drops = working_drop_roster
    first_drop_locked_today = dropped_player is not None and dropped_player.nba_team in locked_start_teams
    all_drops_locked_today = bool(dropped_sim_players) and all(p.nba_team in locked_start_teams for p in dropped_sim_players)

    pos_filter_upper = position_filter.strip().upper()
    pending_claim_keys = {normalize_player_name(n) for n in (pending_claim_names or []) if n.strip()}

    # Evaluate every healthy unrostered NBA player with games in the window
    waiver_sim_pool: list[SimPlayer] = []
    candidates: list[StreamCandidate] = []
    for name_key, stats in stats_by_name.items():
        if name_key in rostered_keys or name_key in pending_claim_keys:
            continue
        season_gp = stats.season_games_played if stats.season_games_played is not None else stats.games_played
        if season_gp < min_games:
            continue

        injury = injuries_by_name.get(name_key)
        inj_status = injury.status.strip() if injury else ""
        inj_upper = inj_status.upper()
        if inj_upper in _HARD_OUT_STATUSES:
            continue
        if inj_upper in _SOFT_INJURY_STATUSES and not include_dtd:
            continue

        positions = (player_positions_by_name or {}).get(name_key) or ()
        if pos_filter_upper and positions and pos_filter_upper not in {p.upper() for p in positions}:
            continue

        fppg, med_fppg = _resolve_fppg_and_median(stats, None, fppg_source)
        if fppg <= 0:
            continue

        nba_team = stats.nba_team
        # Cannot add a player for today if their team already tipped off, or if the dropped player is locked today
        single_avail_from = tomorrow_d if (nba_team in locked_start_teams or first_drop_locked_today) else None
        chain_avail_from = tomorrow_d if (nba_team in locked_start_teams or all_drops_locked_today) else None
        g_dates = [
            d for d in window_days if nba_team in schedule_by_date.get(d, set()) and (single_avail_from is None or d >= single_avail_from)
        ]
        if not g_dates:
            continue

        primary = positions[0] if positions else "G"
        elig = positions if positions else ()
        w_sim = SimPlayer(
            name=stats.player_name,
            nba_team=nba_team,
            primary_pos=primary,
            eligible_positions=elig,
            fppg=fppg,
            median_fppg=med_fppg,
            available_from=single_avail_from,
        )
        waiver_sim_pool.append(replace(w_sim, available_from=chain_avail_from))

        new_mean, new_med, usable = _simulate_window_totals(
            base_without_first_drop + [w_sim],
            window_days,
            schedule_by_date,
            slots,
            track_player=w_sim.name,
        )
        if usable <= 0:
            continue

        net_added = round(new_mean - baseline_mean, 1)
        net_med_added = round(new_med - baseline_med, 1)
        raw_add_pts = round(usable * fppg, 1)
        off_nights = sum(1 for d in g_dates if d in off_night_dates)

        candidates.append(
            StreamCandidate(
                name=stats.player_name,
                nba_team=nba_team,
                positions=positions,
                fppg=fppg,
                median_fppg=med_fppg,
                season_gp=season_gp,
                games_in_window=len(g_dates),
                usable_games=usable,
                off_night_games=off_nights,
                game_dates=tuple(g_dates),
                has_b2b=_has_back_to_back(g_dates),
                net_fpts_added=net_added,
                net_median_added=net_med_added,
                raw_add_fpts=raw_add_pts,
                injury_status=inj_status,
            )
        )

    candidates.sort(key=lambda c: (c.net_fpts_added, c.usable_games, c.fppg), reverse=True)

    # Optimal multi-slot / multi-add streaming chain across the window (only when >= 1 safe spot and >= 1 add)
    if effective_slots > 0 and resolved_max_adds > 0:
        chain_steps, chain_net, chain_usable = _build_multi_slot_streaming_plan(
            base_without_drops=base_without_all_drops,
            baseline_points=baseline_mean,
            window_days=window_days,
            schedule_by_date=schedule_by_date,
            slots=slots,
            pool=waiver_sim_pool,
            stream_slots=effective_slots,
            max_adds=resolved_max_adds,
        )
    else:
        chain_steps, chain_net, chain_usable = [], 0.0, 0

    return StreamFinderResult(
        team_name=my_roster.team_name,
        window_label=label,
        start_date=start_d,
        end_date=end_d,
        fppg_source=fppg_source,
        dropped_player_name=dropped_player.name if dropped_player else "",
        dropped_player_fppg=dropped_player.fppg if dropped_player else 0.0,
        dropped_player_marginal_pts=dropped_marginal,
        baseline_points=round(baseline_mean, 1),
        total_open_slot_days=sum(len(d.open_slots) for d in day_availability),
        stream_slots=effective_slots,
        requested_stream_slots=requested_slots,
        waiver_cutline_fppg=waiver_cutline,
        max_drop_fppg=effective_max_drop,
        protected_keepers=protected_keepers,
        drop_warnings=drop_warnings,
        dropped_players=dropped_records,
        total_dropped_marginal_pts=total_dropped_marginal,
        day_availability=day_availability,
        candidates=candidates[:top],
        chain_steps=chain_steps,
        chain_total_net_fpts=chain_net,
        chain_total_usable_games=chain_usable,
        claims_remaining=claims_remaining,
        pending_claims_count=pending_cnt,
        reserved_claims=reserve_cnt,
        usable_claims=usable_claims,
        pending_claim_details=list(pending_claim_details or []),
        effective_max_adds=resolved_max_adds,
        locked_games_note=locked_games_note,
    )


def format_stream_finder_report(result: StreamFinderResult) -> str:
    """Format open active slot-days, ranked single-add streamers, and optimal multi-slot/multi-add chain."""
    if len(result.dropped_players) > 1:
        drops_str = ", ".join(f"{name} ({fppg:.1f} FP/G, {marg:.1f} marg)" for name, fppg, marg in result.dropped_players)
        drop_note = (
            f"Streaming {result.stream_slots} spots via dropping: {drops_str} "
            f"(combined {result.total_dropped_marginal_pts:.1f} marg pts in window)"
        )
    elif result.dropped_player_name:
        drop_note = (
            f"Streaming 1 spot via dropping: {result.dropped_player_name} "
            f"({result.dropped_player_fppg:.1f} FP/G, {result.dropped_player_marginal_pts:.1f} marg pts in window)"
        )
    else:
        drop_note = (
            f"No rostered players are at/below the waiver cutline (<= {result.max_drop_fppg:.1f} blended FP/G) — "
            "showing raw addition value into an open spot"
        )

    cutline_note = f"Waiver-wire drop guard: <= {result.max_drop_fppg:.1f} blended FP/G"
    if abs(result.max_drop_fppg - result.waiver_cutline_fppg) > 0.05:
        cutline_note += f" (override; league waiver mix = {result.waiver_cutline_fppg:.1f})"
    else:
        cutline_note += " (auto: median of top 10 healthy free agents)"

    lines = [
        f"Waiver Streaming Optimizer: {result.team_name} ({result.window_label})",
        f"Projection model: {result.fppg_source} FP/G | Baseline window output: {result.baseline_points:.1f} FPTS | "
        f"Open active slot-days: {result.total_open_slot_days}",
        cutline_note,
    ]
    if result.locked_games_note:
        lines.append(result.locked_games_note)
    if result.claims_remaining is not None and result.usable_claims is not None:
        budget_parts = [f"{result.claims_remaining} remaining (week)"]
        if result.pending_claims_count > 0:
            pend_detail = f" ({'; '.join(result.pending_claim_details)})" if result.pending_claim_details else ""
            budget_parts.append(f"- {result.pending_claims_count} pending{pend_detail}")
        if result.reserved_claims > 0:
            budget_parts.append(f"- {result.reserved_claims} reserved")
        lines.append(
            f"Weekly claim budget: {' '.join(budget_parts)} = "
            f"{result.usable_claims} usable streaming add{'s' if result.usable_claims != 1 else ''}"
        )
    elif result.pending_claims_count > 0 or result.reserved_claims > 0:
        pend_detail = f" ({'; '.join(result.pending_claim_details)})" if result.pending_claim_details else ""
        lines.append(
            f"Pending/reserved claims: {result.pending_claims_count} pending{pend_detail}, " f"{result.reserved_claims} manual reserve"
        )
    lines.append(drop_note)
    for warn in result.drop_warnings:
        lines.append(f"  [!] {warn}")
    lines.extend(["", "OPEN ACTIVE SLOTS BY DAY:"])

    for d in result.day_availability:
        if d.open_slots:
            pos_parts = [f"{cnt}{pos}" for pos, cnt in sorted(d.open_slots_by_pos.items())]
            slot_desc = f"{len(d.open_slots)} open ({', '.join(pos_parts)})"
        else:
            slot_desc = f"FULL (0 open, {d.benched_count} benched)"
        lines.append(f"  {d.label:<10} -> {d.started_count:>2} starters | {slot_desc}")

    lines.append("")
    lines.append("TOP SINGLE-ADD STREAMERS (RANKED BY NET USABLE POINTS ADDED):")
    hdr = f"{'Rk':<3} {'Player':<22} {'Tm':<4} {'Pos':<4} {'Avg':>5} {'Med':>5} " f"{'Use/G':>6} {'NetPts':>7} {'NetMed':>7}  Schedule"
    lines.append(hdr)
    lines.append("-" * len(hdr))

    if not result.candidates:
        lines.append("  No healthy waiver candidates can crack your active lineup in this window.")
    else:
        for idx, c in enumerate(result.candidates, start=1):
            pos_s = "/".join(c.positions)[:4] if c.positions else "-"
            sched_days = ",".join(d.strftime("%a")[:2] for d in c.game_dates)
            b2b_tag = " [B2B]" if c.has_b2b else ""
            inj_tag = f" [{c.injury_status}]" if c.injury_status else ""
            use_str = f"{c.usable_games}/{c.games_in_window}"
            lines.append(
                f"{idx:<3} {c.name[:22]:<22} {c.nba_team:<4} {pos_s:<4} {c.fppg:>5.1f} {c.median_fppg:>5.1f} "
                f"{use_str:>6} {c.net_fpts_added:>+7.1f} {c.net_median_added:>+7.1f}  {sched_days}{b2b_tag}{inj_tag}"
            )

    if result.chain_steps:
        lines.append("")
        n_adds = len(result.chain_steps)
        slot_hdr = f"{result.stream_slots}-SLOT"
        lines.append(
            f"OPTIMAL {slot_hdr} STREAMING CHAIN ({n_adds} add{'s' if n_adds != 1 else ''}, "
            f"{result.chain_total_usable_games} usable games -> {result.chain_total_net_fpts:+.1f} net FPTS vs. current roster):"
        )
        if result.stream_slots > 1:
            slot_indices = sorted({st.slot_index for st in result.chain_steps})
            for s_idx in slot_indices:
                drop_lbl = ""
                if s_idx - 1 < len(result.dropped_players):
                    d_name, d_fppg, d_marg = result.dropped_players[s_idx - 1]
                    drop_lbl = f" (replacing {d_name}, {d_fppg:.1f} FP/G / {d_marg:.1f} marg)"
                lines.append(f"  Spot {s_idx}{drop_lbl}:")
                slot_steps = [st for st in result.chain_steps if st.slot_index == s_idx]
                for leg_i, step in enumerate(slot_steps, start=1):
                    pos_s = "/".join(step.positions) if step.positions else "-"
                    dates_s = ", ".join(f"{d.strftime('%a')} {d.month}/{d.day}" for d in step.game_dates)
                    lines.append(
                        f"    Add {leg_i}: {step.player_name} ({step.nba_team}, {pos_s}, {step.fppg:.1f} FP/G) "
                        f"for {step.usable_games} game{'s' if step.usable_games != 1 else ''} [{dates_s}] "
                        f"-> +{step.net_fpts_added:.1f} gross slot pts"
                    )
        else:
            for idx, step in enumerate(result.chain_steps, start=1):
                pos_s = "/".join(step.positions) if step.positions else "-"
                dates_s = ", ".join(f"{d.strftime('%a')} {d.month}/{d.day}" for d in step.game_dates)
                lines.append(
                    f"  Add {idx}: {step.player_name} ({step.nba_team}, {pos_s}, {step.fppg:.1f} FP/G) "
                    f"for {step.usable_games} game{'s' if step.usable_games != 1 else ''} [{dates_s}] "
                    f"-> +{step.net_fpts_added:.1f} gross slot pts"
                )

    return "\n".join(lines)
