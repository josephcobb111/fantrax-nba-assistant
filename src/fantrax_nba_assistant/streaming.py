"""Waiver-wire streaming optimizer: empty active slot-days, net usable points, and multi-add chains."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date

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
    """One leg of a single-slot multi-add streaming plan across the matchup window."""

    player_name: str
    nba_team: str
    positions: tuple[str, ...]
    fppg: float
    start_day: date
    end_day: date
    game_dates: tuple[date, ...]
    usable_games: int
    net_fpts_added: float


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
    day_availability: list[DaySlotAvailability] = field(default_factory=list)
    candidates: list[StreamCandidate] = field(default_factory=list)
    chain_steps: list[StreamChainStep] = field(default_factory=list)
    chain_total_net_fpts: float = 0.0
    chain_total_usable_games: int = 0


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
            if cand.nba_team not in teams_today:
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
            )
        )

    base_without_pts = sum(base_daily)
    net_vs_current_roster = round((base_without_pts + total_stream_gain_over_empty) - baseline_points, 1)
    return steps, net_vs_current_roster, total_usable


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
    max_adds: int = 2,
    min_games: int = 5,
    top: int = 15,
    include_dtd: bool = False,
) -> StreamFinderResult:
    """Identify optimal waiver-wire streamers for your exact open active slots in `window_days`."""
    if not window_days:
        raise ValueError("No days in target streaming window.")

    limits = dict(active_limits or _DEFAULT_ACTIVE_LIMITS)
    slots = _expand_slots(limits)
    start_d = window_days[0]
    end_d = window_days[-1]
    label = window_label or f"{start_d.strftime('%b')} {start_d.day}-{end_d.strftime('%b')} {end_d.day}"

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

    # Choose the player being dropped to open the streaming slot (manual --drop or lowest marginal non-IR player)
    non_ir_players = [p for p in my_sim_players if not p.is_ir]
    dropped_player: SimPlayer | None = None
    dropped_marginal = 0.0
    if drop_query.strip():
        resolved_key = resolve_player_name(drop_query, stats_by_name, {my_roster.team_id: my_roster})
        dropped_player = next((p for p in my_sim_players if normalize_player_name(p.name) == resolved_key), None)
        if dropped_player is not None:
            without_drop = [p for p in my_sim_players if p.name != dropped_player.name]
            pts_without, _, _ = _simulate_window_totals(without_drop, window_days, schedule_by_date, slots)
            dropped_marginal = round(baseline_mean - pts_without, 1)
    elif non_ir_players:
        best_drop: tuple[float, float, SimPlayer] | None = None
        for cand_drop in non_ir_players:
            without_c = [p for p in my_sim_players if p.name != cand_drop.name]
            pts_without, _, _ = _simulate_window_totals(without_c, window_days, schedule_by_date, slots)
            marg = baseline_mean - pts_without
            key_tuple = (marg, cand_drop.fppg)
            if best_drop is None or key_tuple < (best_drop[0], best_drop[1]):
                best_drop = (marg, cand_drop.fppg, cand_drop)
        if best_drop is not None:
            dropped_marginal = round(best_drop[0], 1)
            dropped_player = best_drop[2]

    base_without_drop = [p for p in my_sim_players if dropped_player is None or p.name != dropped_player.name]

    # Collect all rostered players across the league
    rostered_keys = {normalize_player_name(e.name) for r in all_rosters.values() for e in r.entries}
    pos_filter_upper = position_filter.strip().upper()

    # Evaluate every healthy unrostered NBA player with games in the window
    waiver_sim_pool: list[SimPlayer] = []
    candidates: list[StreamCandidate] = []
    for name_key, stats in stats_by_name.items():
        if name_key in rostered_keys:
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
        g_dates = [d for d in window_days if nba_team in schedule_by_date.get(d, set())]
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
        )
        waiver_sim_pool.append(w_sim)

        new_mean, new_med, usable = _simulate_window_totals(
            base_without_drop + [w_sim],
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

    # Optimal multi-add 1-slot streaming chain across the window
    chain_steps, chain_net, chain_usable = _build_streaming_chain(
        base_without_drop=base_without_drop,
        baseline_points=baseline_mean,
        window_days=window_days,
        schedule_by_date=schedule_by_date,
        slots=slots,
        pool=waiver_sim_pool,
        max_adds=max_adds,
    )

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
        day_availability=day_availability,
        candidates=candidates[:top],
        chain_steps=chain_steps,
        chain_total_net_fpts=chain_net,
        chain_total_usable_games=chain_usable,
    )


def format_stream_finder_report(result: StreamFinderResult) -> str:
    """Format open active slot-days, ranked single-add streamers, and optimal multi-add chain."""
    drop_note = (
        f"Streaming slot via dropping: {result.dropped_player_name} "
        f"({result.dropped_player_fppg:.1f} FP/G, {result.dropped_player_marginal_pts:.1f} marg pts in window)"
        if result.dropped_player_name
        else "Streaming into open roster spot (no drop needed)"
    )

    lines = [
        f"Waiver Streaming Optimizer: {result.team_name} ({result.window_label})",
        f"Projection model: {result.fppg_source} FP/G | Baseline window output: {result.baseline_points:.1f} FPTS | "
        f"Open active slot-days: {result.total_open_slot_days}",
        drop_note,
        "",
        "OPEN ACTIVE SLOTS BY DAY:",
    ]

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
        lines.append(
            f"OPTIMAL 1-SLOT STREAMING CHAIN ({n_adds} add{'s' if n_adds != 1 else ''}, "
            f"{result.chain_total_usable_games} usable games -> {result.chain_total_net_fpts:+.1f} net FPTS vs. current roster):"
        )
        for idx, step in enumerate(result.chain_steps, start=1):
            pos_s = "/".join(step.positions) if step.positions else "-"
            dates_s = ", ".join(f"{d.strftime('%a')} {d.month}/{d.day}" for d in step.game_dates)
            lines.append(
                f"  Add {idx}: {step.player_name} ({step.nba_team}, {pos_s}, {step.fppg:.1f} FP/G) "
                f"for {step.usable_games} game{'s' if step.usable_games != 1 else ''} [{dates_s}] "
                f"-> +{step.net_fpts_added:.1f} gross slot pts"
            )

    return "\n".join(lines)
