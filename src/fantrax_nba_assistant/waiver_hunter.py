"""Long-term waiver-wire talent hunter: role surges, hot ramps, injury stashes, and teammate usage bumps."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from fantrax_nba_assistant.balance import SimPlayer, _parse_iso_date, simulate_schedule
from fantrax_nba_assistant.models import InjuryReport, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name, normalize_team_abbrev
from fantrax_nba_assistant.trade import resolve_player_name

_HARD_OUT_STATUSES = {"OUT", "O", "SUSPENDED", "INJ", "IR"}
_DEFAULT_ACTIVE_LIMITS: dict[str, int] = {"G": 4, "F": 4, "C": 2}
_DEFAULT_TARGET_ROSTER: dict[str, int] = {"G": 6, "F": 6, "C": 3}


@dataclass(frozen=True)
class PlayerTrendMetrics:
    """Season, L14, and L5 fantasy production and minutes-trend metrics for one NBA player."""

    player_name: str
    nba_team: str
    season_gp: int
    season_min: float
    l14_min: float
    l5_min: float
    min_delta: float
    season_fppg: float
    season_median: float
    l14_fppg: float
    l14_median: float
    l5_fppg: float
    l5_median: float
    blended_fppg: float
    blended_median: float
    fppg_ramp_l5: float
    fppg_ramp_l14: float
    mean_fpm: float
    p10_fpts: float
    p90_fpts: float
    cv_fpts_pct: float
    last_game_date: date | None = None


@dataclass(frozen=True)
class WaiverHuntTarget:
    """A recommended waiver-wire pickup with signal tags, best drop, and net weekly FPTS gain."""

    name: str
    nba_team: str
    positions: tuple[str, ...]
    season_gp: int
    season_fppg: float
    l14_fppg: float
    l5_fppg: float
    median_fppg: float
    season_min: float
    l5_min: float
    min_delta: float
    mean_fpm: float
    signals: tuple[str, ...]
    reasons: tuple[str, ...]
    hunt_score: float
    drop_player_name: str
    drop_player_fppg: float
    net_fp_week_gain: float
    post_return_fp_week_gain: float | None = None
    injury_status: str = ""
    return_date: str | None = None
    is_injury_stash: bool = False
    roster_pct: float | None = None
    roster_pct_change: float | None = None


@dataclass(frozen=True)
class WaiverHunterResult:
    """Full long-term waiver-wire hunt report."""

    team_name: str
    days_simulated: int
    baseline_fp_week: float
    weakest_drop_name: str
    weakest_drop_fppg: float
    deficit_positions: tuple[str, ...]
    targets: list[WaiverHuntTarget] = field(default_factory=list)
    injury_stashes: list[WaiverHuntTarget] = field(default_factory=list)
    trending_adds: list[WaiverHuntTarget] = field(default_factory=list)


def compute_player_trend_metrics(
    scored_logs: pd.DataFrame,
    *,
    lookback_games: int = 14,
    recent_surge_games: int = 5,
) -> dict[str, PlayerTrendMetrics]:
    """Compute season, L14, and L5 minutes/FPTS trend metrics for every NBA player in `scored_logs`."""
    if scored_logs.empty:
        return {}

    df = scored_logs.copy()
    if "GAME_DATE" in df.columns:
        df = df.sort_values("GAME_DATE")

    metrics_map: dict[str, PlayerTrendMetrics] = {}
    for player_name, group in df.groupby("PLAYER_NAME", sort=False):
        name_str = str(player_name).strip()
        if not name_str:
            continue

        season_gp = int(len(group))
        season_min = float(group["MIN"].mean())
        season_fppg = float(group["FPTS"].mean())
        season_med = float(group["FPTS"].median())
        std_fpts = float(group["FPTS"].std(ddof=1)) if season_gp > 1 else 0.0
        p10 = float(group["FPTS"].quantile(0.10))
        p90 = float(group["FPTS"].quantile(0.90))
        mean_fpm = float(group["FPTS_PER_MIN"].mean())
        cv_pct = round((std_fpts / season_fppg) * 100.0, 1) if season_fppg else 0.0

        l14 = group.tail(lookback_games)
        l14_min = float(l14["MIN"].mean())
        l14_fppg = float(l14["FPTS"].mean())
        l14_med = float(l14["FPTS"].median())

        l5 = group.tail(recent_surge_games)
        l5_min = float(l5["MIN"].mean())
        l5_fppg = float(l5["FPTS"].mean())
        l5_med = float(l5["FPTS"].median())

        blended_avg = 0.5 * season_fppg + 0.5 * l14_fppg
        blended_med = 0.5 * season_med + 0.5 * l14_med
        latest_team = normalize_team_abbrev(str(group["TEAM_ABBREVIATION"].iloc[-1]))

        last_game: date | None = None
        if "GAME_DATE" in group.columns:
            last_game = _parse_iso_date(str(group["GAME_DATE"].iloc[-1]))

        key = normalize_player_name(name_str)
        metrics_map[key] = PlayerTrendMetrics(
            player_name=name_str,
            nba_team=latest_team,
            season_gp=season_gp,
            season_min=round(season_min, 1),
            l14_min=round(l14_min, 1),
            l5_min=round(l5_min, 1),
            min_delta=round(l5_min - season_min, 1),
            season_fppg=round(season_fppg, 2),
            season_median=round(season_med, 2),
            l14_fppg=round(l14_fppg, 2),
            l14_median=round(l14_med, 2),
            l5_fppg=round(l5_fppg, 2),
            l5_median=round(l5_med, 2),
            blended_fppg=round(blended_avg, 2),
            blended_median=round(blended_med, 2),
            fppg_ramp_l5=round(l5_fppg - season_fppg, 2),
            fppg_ramp_l14=round(l14_fppg - season_fppg, 2),
            mean_fpm=round(mean_fpm, 3),
            p10_fpts=round(p10, 1),
            p90_fpts=round(p90, 1),
            cv_fpts_pct=cv_pct,
            last_game_date=last_game,
        )

    return metrics_map


def _find_injured_star_teammates(
    trends: dict[str, PlayerTrendMetrics],
    injuries_by_name: dict[str, InjuryReport],
    *,
    star_threshold_fppg: float = 32.0,
) -> dict[str, list[tuple[str, float, str | None]]]:
    """Map NBA team abbreviation -> list of high-usage injured stars currently Out on that team."""
    out_stars_by_team: dict[str, list[tuple[str, float, str | None]]] = {}
    for name_key, injury in injuries_by_name.items():
        if injury.status.strip().upper() not in _HARD_OUT_STATUSES:
            continue
        tm = trends.get(name_key)
        if tm is None or tm.blended_fppg < star_threshold_fppg:
            continue
        team_code = tm.nba_team or injury.nba_team
        if not team_code:
            continue
        out_stars_by_team.setdefault(team_code, []).append((tm.player_name, tm.blended_fppg, injury.return_date))
    for team_code in out_stars_by_team:
        out_stars_by_team[team_code].sort(key=lambda item: item[1], reverse=True)
    return out_stars_by_team


def _detect_signals_and_reasons(
    tm: PlayerTrendMetrics,
    *,
    positions: tuple[str, ...],
    deficit_positions: set[str],
    injury: InjuryReport | None,
    out_star_teammates: list[tuple[str, float, str | None]],
    weakest_drop_fppg: float,
    today: date,
    roster_pct: float | None = None,
    roster_pct_change: float | None = None,
) -> tuple[list[str], list[str], float, bool]:
    """Identify all waiver-add signals and compute a composite hunt priority score."""
    signals: list[str] = []
    reasons: list[str] = []
    bonus = 0.0

    inj_upper = injury.status.strip().upper() if injury else ""
    is_hard_out = inj_upper in _HARD_OUT_STATUSES
    ret_date = _parse_iso_date(injury.return_date if injury else None)

    if is_hard_out:
        if ret_date is not None and ret_date <= today + timedelta(days=21) and tm.season_fppg >= max(24.0, weakest_drop_fppg):
            days_until = max(0, (ret_date - today).days)
            signals.append("INJURY_STASH")
            reasons.append(
                f"Returning from {injury.status if injury else 'Out'} on {ret_date.isoformat()} "
                f"({days_until}d away) with {tm.season_fppg:.1f} season FP/G"
            )
            bonus += 8.0 + max(0.0, 14 - days_until) * 0.3
            return signals, reasons, bonus, True
        return [], [], 0.0, False

    # 1. Role change / Minutes surge (last 5 games vs season average)
    if tm.season_gp >= 8 and tm.min_delta >= 4.0 and tm.l5_min >= 24.0 and tm.l5_fppg >= tm.season_fppg:
        signals.append("ROLE_SURGE")
        reasons.append(f"Minutes jumped {tm.season_min:.1f} -> {tm.l5_min:.1f} min/g ({tm.min_delta:+.1f} L5); L5 {tm.l5_fppg:.1f} FP/G")
        bonus += min(10.0, tm.min_delta * 1.2)

    # 2. Hot ramp / Playing significantly better recently (guarded by median so 1 explosion doesn't fool us)
    if tm.season_gp >= 6 and (
        (tm.fppg_ramp_l5 >= 6.0 and tm.l5_median >= tm.season_median + 3.0)
        or (tm.fppg_ramp_l14 >= 4.0 and tm.l14_median >= tm.season_median + 2.0)
    ):
        signals.append("RAMPING_UP")
        reasons.append(
            f"Ramping up: {tm.season_fppg:.1f} seas -> {tm.l14_fppg:.1f} L14 -> {tm.l5_fppg:.1f} L5 " f"(L5 med {tm.l5_median:.1f})"
        )
        bonus += min(9.0, max(tm.fppg_ramp_l5 * 0.6, tm.fppg_ramp_l14 * 0.9))

    # 3. High per-minute producer (elite FPTS/min efficiency)
    if tm.season_gp >= 8 and tm.mean_fpm >= 1.15 and tm.l5_min >= 20.0:
        signals.append("PER_MIN")
        reasons.append(f"Elite per-minute efficiency: {tm.mean_fpm:.2f} FP/min in {tm.l5_min:.1f} L5 min/g")
        bonus += min(6.0, (tm.mean_fpm - 1.05) * 20.0)

    # 4. Teammate injury usage bump
    if out_star_teammates and tm.l5_min >= 24.0:
        star_name, star_fppg, star_ret = out_star_teammates[0]
        ret_note = f" (est. return {star_ret})" if star_ret else " (no return date)"
        signals.append("USAGE_BUMP")
        reasons.append(f"Teammate usage bump: {star_name} ({star_fppg:.1f} FP/G) Out{ret_note}")
        bonus += 4.5

    # 5. Positional deficit fit
    if positions and (set(p.upper() for p in positions) & deficit_positions):
        matched_pos = "/".join(p for p in positions if p.upper() in deficit_positions)
        signals.append("POS_FIT")
        reasons.append(f"Fills positional need ({matched_pos}) to reduce bench overflow")
        bonus += 3.0

    # 6. Pure undervalued talent / steady floor beating weakest rostered player
    if tm.blended_fppg >= weakest_drop_fppg + 2.5 and tm.blended_median >= weakest_drop_fppg:
        signals.append("VALUE")
        reasons.append(
            f"Clear value upgrade: {tm.blended_fppg:.1f} blended ({tm.blended_median:.1f} med) vs. "
            f"drop candidate ({weakest_drop_fppg:.1f} FP/G)"
        )
        bonus += min(8.0, (tm.blended_fppg - weakest_drop_fppg) * 0.5)

    # 7. Fantrax crowd-wisdom signals: rising %Ros (+/-) and widely-rostered players left on waivers
    if roster_pct_change is not None and roster_pct_change >= 2.0:
        ros_disp = f"{roster_pct:.0f}%" if roster_pct is not None else "?"
        signals.append("TRENDING_ADD")
        reasons.append(f"Trending on Fantrax: {ros_disp} rostered ({roster_pct_change:+.0f}% recently — GMs actively adding)")
        bonus += min(8.0, roster_pct_change * 0.8)

    if roster_pct is not None and roster_pct >= 65.0:
        chg_disp = f", {roster_pct_change:+.0f}%" if roster_pct_change is not None else ""
        signals.append("HIGH_ROS")
        reasons.append(f"Widely rostered across Fantrax ({roster_pct:.0f}% Ros{chg_disp}) yet available in your league")
        bonus += min(5.0, (roster_pct - 60.0) * 0.12)

    return signals, reasons, bonus, False


def _estimate_forward_fppg(tm: PlayerTrendMetrics, signals: list[str]) -> float:
    """Estimate forward-looking FP/G: weight recent production higher when a role/minutes surge is active."""
    if "ROLE_SURGE" in signals or "RAMPING_UP" in signals:
        # 35% season, 40% L14, 25% L5 -> credits confirmed role/minutes surges without overreacting to 1 game
        return round(0.35 * tm.season_fppg + 0.40 * tm.l14_fppg + 0.25 * tm.l5_fppg, 2)
    return tm.blended_fppg


def hunt_waiver_targets(
    *,
    my_roster: TeamRoster,
    all_rosters: dict[str, TeamRoster],
    scored_logs: pd.DataFrame,
    injuries_by_name: dict[str, InjuryReport],
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int] | None = None,
    target_roster: dict[str, int] | None = None,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    roster_trends: dict[str, dict[str, Any]] | None = None,
    drop_query: str = "",
    position_filter: str = "",
    category: str = "all",
    min_games: int = 5,
    top: int = 15,
    start_date: date | None = None,
) -> WaiverHunterResult:
    """Scan all unrostered NBA players for breakouts, role surges, value upgrades, and injury stashes."""
    today = start_date or date.today()
    days_count = max(1, len(daily_playing_teams))
    weeks = days_count / 7.0
    end_date = today + timedelta(days=days_count - 1)
    limits = dict(active_limits or _DEFAULT_ACTIVE_LIMITS)
    targets = dict(target_roster or _DEFAULT_TARGET_ROSTER)

    trends = compute_player_trend_metrics(scored_logs)
    rostered_keys = {normalize_player_name(e.name) for r in all_rosters.values() for e in r.entries}

    # Build baseline return-date-aware roster simulation for my team
    my_sim_players: list[SimPlayer] = []
    pos_counts: dict[str, int] = {}
    for entry in my_roster.entries:
        name_key = normalize_player_name(entry.name)
        tm = trends.get(name_key)
        injury = injuries_by_name.get(name_key)
        fppg = tm.blended_fppg if tm else (entry.fantrax_fppg or 0.0)
        med = tm.blended_median if tm else fppg
        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (tm.nba_team if tm else "")

        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        if not is_ir and primary:
            pos_counts[primary.upper()] = pos_counts.get(primary.upper(), 0) + 1

        inj_upper = (injury.status if injury else (entry.fantrax_injury_status or "")).strip().upper()
        is_hard_out = inj_upper in _HARD_OUT_STATUSES
        ret_date = _parse_iso_date(injury.return_date if injury else None)

        if fppg <= 0:
            continue
        if is_ir:
            if ret_date is not None and ret_date <= end_date:
                my_sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=round(fppg, 2),
                        median_fppg=round(med, 2),
                        is_ir=True,
                        is_out=False,
                        available_from=max(ret_date, today),
                    )
                )
            continue

        if is_hard_out:
            if ret_date is not None and ret_date <= end_date:
                my_sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=round(fppg, 2),
                        median_fppg=round(med, 2),
                        is_ir=False,
                        is_out=False,
                        available_from=max(ret_date, today),
                    )
                )
            else:
                my_sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=round(fppg, 2),
                        median_fppg=round(med, 2),
                        is_ir=False,
                        is_out=True,
                    )
                )
        else:
            my_sim_players.append(
                SimPlayer(
                    name=entry.name,
                    nba_team=nba_team,
                    primary_pos=primary,
                    eligible_positions=eligible,
                    fppg=round(fppg, 2),
                    median_fppg=round(med, 2),
                    is_ir=False,
                    is_out=False,
                )
            )

    deficit_positions = {pos.upper() for pos, tgt in targets.items() if pos_counts.get(pos.upper(), 0) < tgt}

    baseline_cap, _, _, _ = simulate_schedule(my_sim_players, daily_playing_teams, limits, start_date=today)
    baseline_fp_week = round(baseline_cap / weeks, 1)

    # Identify candidate drop pool on my roster (either explicit --drop or bottom 3 lowest-marginal healthy non-IR players)
    non_ir_healthy = [p for p in my_sim_players if not p.is_ir and not p.is_out]
    drop_candidates: list[tuple[SimPlayer, float]] = []

    if drop_query.strip():
        stats_like = {normalize_player_name(p.name): p for p in my_sim_players}
        # Resolve via my_roster entries
        resolved_key = resolve_player_name(drop_query, {}, {my_roster.team_id: my_roster})
        matched = stats_like.get(resolved_key)
        if matched is not None:
            without_m = [p for p in my_sim_players if p.name != matched.name]
            cap_wo, _, _, _ = simulate_schedule(without_m, daily_playing_teams, limits, start_date=today)
            drop_candidates = [(matched, round((baseline_cap - cap_wo) / weeks, 1))]
    else:
        scored_drops: list[tuple[float, float, SimPlayer]] = []
        for cand_p in non_ir_healthy:
            without_p = [p for p in my_sim_players if p.name != cand_p.name]
            cap_wo, _, _, _ = simulate_schedule(without_p, daily_playing_teams, limits, start_date=today)
            marg_wk = (baseline_cap - cap_wo) / weeks
            scored_drops.append((marg_wk, cand_p.fppg, cand_p))
        scored_drops.sort(key=lambda item: (item[0], item[1]))
        drop_candidates = [(item[2], round(item[0], 1)) for item in scored_drops[:3]]

    weakest_drop = drop_candidates[0][0] if drop_candidates else None
    weakest_drop_fppg = weakest_drop.fppg if weakest_drop else 20.0

    # Teammate injury map for usage-bump detection
    out_stars_by_team = _find_injured_star_teammates(trends, injuries_by_name)
    pos_filter_upper = position_filter.strip().upper()
    cat_lower = category.strip().lower()
    stale_cutoff = today - timedelta(days=21)

    healthy_targets: list[WaiverHuntTarget] = []
    stash_targets: list[WaiverHuntTarget] = []
    trending_pool: list[WaiverHuntTarget] = []
    trends_lookup = roster_trends or {}

    for name_key, tm in trends.items():
        if name_key in rostered_keys:
            continue
        if tm.season_gp < min_games:
            continue

        trend_meta = trends_lookup.get(name_key) or {}
        ros_pct: float | None = trend_meta.get("roster_pct")
        ros_chg: float | None = trend_meta.get("roster_pct_change")

        positions = (player_positions_by_name or {}).get(name_key) or trend_meta.get("positions") or ()
        if pos_filter_upper and positions and pos_filter_upper not in {p.upper() for p in positions}:
            continue

        injury = injuries_by_name.get(name_key)
        inj_upper = injury.status.strip().upper() if injury else ""
        is_hard_out = inj_upper in _HARD_OUT_STATUSES

        # Skip healthy players who haven't played in >21 days (out of rotation / G-League / waived)
        if not is_hard_out and tm.last_game_date is not None and tm.last_game_date < stale_cutoff:
            continue

        signals, reasons, sig_bonus, is_stash = _detect_signals_and_reasons(
            tm,
            positions=positions,
            deficit_positions=deficit_positions,
            injury=injury,
            out_star_teammates=out_stars_by_team.get(tm.nba_team, []),
            weakest_drop_fppg=weakest_drop_fppg,
            today=today,
            roster_pct=ros_pct,
            roster_pct_change=ros_chg,
        )
        is_rising_ros = ros_chg is not None and ros_chg >= 1.0 and not is_hard_out
        if not signals and not is_rising_ros:
            continue

        # Category filter
        if cat_lower == "injury" and not is_stash:
            continue
        if cat_lower == "role" and "ROLE_SURGE" not in signals and "USAGE_BUMP" not in signals:
            continue
        if cat_lower == "breakout" and not ({"ROLE_SURGE", "RAMPING_UP", "PER_MIN"} & set(signals)):
            continue
        if cat_lower == "value" and "VALUE" not in signals:
            continue
        if cat_lower == "trending" and not ({"TRENDING_ADD", "HIGH_ROS"} & set(signals)) and not is_rising_ros:
            continue

        forward_fppg = _estimate_forward_fppg(tm, signals)
        primary_pos = positions[0] if positions else "G"
        elig_pos = positions if positions else ()
        ret_date = _parse_iso_date(injury.return_date if injury else None)

        # Evaluate best drop candidate for this specific pickup using exact 28-day lineup simulation
        best_drop_name = weakest_drop.name if weakest_drop else ""
        best_drop_fppg = weakest_drop_fppg
        best_net_wk = -1e9
        post_ret_wk: float | None = None

        if drop_candidates:
            for d_player, _ in drop_candidates:
                without_d = [p for p in my_sim_players if p.name != d_player.name]
                add_sim = SimPlayer(
                    name=tm.player_name,
                    nba_team=tm.nba_team,
                    primary_pos=primary_pos,
                    eligible_positions=elig_pos,
                    fppg=forward_fppg,
                    median_fppg=tm.blended_median,
                    available_from=max(ret_date, today) if (is_stash and ret_date is not None) else None,
                )
                new_cap, _, _, _ = simulate_schedule(without_d + [add_sim], daily_playing_teams, limits, start_date=today)
                net_wk = round((new_cap - baseline_cap) / weeks, 1)
                if net_wk > best_net_wk:
                    best_net_wk = net_wk
                    best_drop_name = d_player.name
                    best_drop_fppg = d_player.fppg

            # For injury stashes, also compute steady-state weekly gain once healthy from Day 1
            if is_stash:
                without_best = [p for p in my_sim_players if p.name != best_drop_name]
                healthy_sim = SimPlayer(
                    name=tm.player_name,
                    nba_team=tm.nba_team,
                    primary_pos=primary_pos,
                    eligible_positions=elig_pos,
                    fppg=tm.season_fppg,
                    median_fppg=tm.season_median,
                )
                ss_cap, _, _, _ = simulate_schedule(without_best + [healthy_sim], daily_playing_teams, limits, start_date=today)
                post_ret_wk = round((ss_cap - baseline_cap) / weeks, 1)
        else:
            best_net_wk = round(forward_fppg * 3.3, 1)

        # Composite hunt score blends actual simulated weekly gain + breakout/signal strength
        effective_gain_term = post_ret_wk if (is_stash and post_ret_wk is not None) else best_net_wk
        hunt_score = round(effective_gain_term + sig_bonus * 2.0, 1)

        target_obj = WaiverHuntTarget(
            name=tm.player_name,
            nba_team=tm.nba_team,
            positions=positions,
            season_gp=tm.season_gp,
            season_fppg=tm.season_fppg,
            l14_fppg=tm.l14_fppg,
            l5_fppg=tm.l5_fppg,
            median_fppg=tm.blended_median,
            season_min=tm.season_min,
            l5_min=tm.l5_min,
            min_delta=tm.min_delta,
            mean_fpm=tm.mean_fpm,
            signals=tuple(signals),
            reasons=tuple(reasons),
            hunt_score=hunt_score,
            drop_player_name=best_drop_name,
            drop_player_fppg=round(best_drop_fppg, 1),
            net_fp_week_gain=best_net_wk,
            post_return_fp_week_gain=post_ret_wk,
            injury_status=injury.status if injury else "",
            return_date=injury.return_date if injury else None,
            is_injury_stash=is_stash,
            roster_pct=ros_pct,
            roster_pct_change=ros_chg,
        )
        if is_rising_ros:
            trending_pool.append(target_obj)

        if not signals:
            continue
        # Skip healthy targets that are clear net downgrades unless they have a major breakout/role/trending signal
        if not is_stash and best_net_wk < -5.0 and not ({"ROLE_SURGE", "RAMPING_UP", "TRENDING_ADD"} & set(signals)):
            continue

        if is_stash:
            stash_targets.append(target_obj)
        else:
            healthy_targets.append(target_obj)

    healthy_targets.sort(key=lambda t: (t.net_fp_week_gain, t.hunt_score), reverse=True)
    stash_targets.sort(key=lambda t: (t.post_return_fp_week_gain or t.net_fp_week_gain, t.hunt_score), reverse=True)
    trending_pool.sort(key=lambda t: (t.roster_pct_change or 0.0, t.net_fp_week_gain, t.l5_fppg), reverse=True)

    return WaiverHunterResult(
        team_name=my_roster.team_name,
        days_simulated=days_count,
        baseline_fp_week=baseline_fp_week,
        weakest_drop_name=weakest_drop.name if weakest_drop else "",
        weakest_drop_fppg=round(weakest_drop_fppg, 1),
        deficit_positions=tuple(sorted(deficit_positions)),
        targets=healthy_targets[:top],
        injury_stashes=stash_targets[: min(8, top)],
        trending_adds=trending_pool[: min(10, top)],
    )


def format_waiver_hunter_report(result: WaiverHunterResult) -> str:
    """Format the waiver-wire breakout, role-change, value, and injury-stash report."""
    deficit_note = f"Positional needs: {', '.join(result.deficit_positions)}" if result.deficit_positions else "Roster positions balanced"
    drop_note = (
        f"Primary drop candidate: {result.weakest_drop_name} ({result.weakest_drop_fppg:.1f} blended FP/G)"
        if result.weakest_drop_name
        else "No drop candidate selected"
    )

    lines = [
        f"Waiver Wire Talent Hunter: {result.team_name}",
        f"Simulated next {result.days_simulated} days ({result.days_simulated / 7.0:.1f} wks) | "
        f"Baseline: {result.baseline_fp_week:.1f} FP/wk | {deficit_note}",
        drop_note,
    ]

    has_ros_col = any(t.roster_pct is not None for t in result.targets)

    if result.targets:
        lines.append("")
        lines.append("TOP WAIVER-WIRE TARGETS (RANKED BY SCHEDULE-ADJUSTED WEEKLY GAIN):")
        ros_hdr = f" {'Ros%(+/-)':>10}" if has_ros_col else ""
        hdr = (
            f"{'Rk':<3} {'Player':<21} {'Tm':<4} {'Pos':<4} {'Seas':>5} {'L14':>5} {'L5':>5} {'Med':>5} "
            f"{'Min(d)':>11}{ros_hdr} {'Net/wk':>8}  {'Drop':<18}  Signals"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for idx, t in enumerate(result.targets, start=1):
            pos_s = "/".join(t.positions)[:4] if t.positions else "-"
            min_s = f"{t.l5_min:.0f}({t.min_delta:+.1f})"
            sigs_s = ",".join(t.signals[:3])
            if has_ros_col:
                if t.roster_pct is not None:
                    chg_s = f"{t.roster_pct_change:+.0f}%" if t.roster_pct_change is not None else ""
                    ros_val_s = f" {t.roster_pct:.0f}%({chg_s})"
                else:
                    ros_val_s = " -"
                ros_cell = f"{ros_val_s:>11}"
            else:
                ros_cell = ""
            lines.append(
                f"{idx:<3} {t.name[:21]:<21} {t.nba_team:<4} {pos_s:<4} {t.season_fppg:>5.1f} {t.l14_fppg:>5.1f} "
                f"{t.l5_fppg:>5.1f} {t.median_fppg:>5.1f} {min_s:>11}{ros_cell} {t.net_fp_week_gain:>+7.1f}  "
                f"{t.drop_player_name[:18]:<18}  {sigs_s}"
            )

        lines.append("")
        lines.append("WHY ADD (TOP BREAKDOWN):")
        for idx, t in enumerate(result.targets[:8], start=1):
            pos_s = "/".join(t.positions) if t.positions else "-"
            lines.append(
                f"  {idx}. ADD {t.name} ({t.nba_team}, {pos_s}) / DROP {t.drop_player_name} " f"-> {t.net_fp_week_gain:+.1f} FP/wk:"
            )
            for reason in t.reasons:
                lines.append(f"     - {reason}")
    else:
        lines.append("")
        lines.append("No healthy waiver-wire upgrades matched your filters.")

    if result.trending_adds:
        lines.append("")
        lines.append("TRENDING ON FANTRAX (RISING %ROSTERED — GMs ACTIVELY ADDING):")
        for idx, t in enumerate(result.trending_adds, start=1):
            pos_s = "/".join(t.positions) if t.positions else "-"
            ros_s = f"{t.roster_pct:.0f}%" if t.roster_pct is not None else "?"
            chg_s = f"{t.roster_pct_change:+.0f}%" if t.roster_pct_change is not None else ""
            lines.append(
                f"  {idx}. {t.name} ({t.nba_team}, {pos_s}) - Ros {ros_s} ({chg_s}) | "
                f"{t.season_fppg:.1f} Seas / {t.l5_fppg:.1f} L5 ({t.l5_min:.0f} min, {t.min_delta:+.1f}) | "
                f"drop {t.drop_player_name} -> {t.net_fp_week_gain:+.1f} FP/wk"
            )

    if result.injury_stashes:
        lines.append("")
        lines.append("INJURED STASHES RETURNING SOON (BUY-LOW BEFORE LEAGUE MATES NOTICE):")
        for idx, st in enumerate(result.injury_stashes, start=1):
            pos_s = "/".join(st.positions) if st.positions else "-"
            ss_note = (
                f" | post-return steady-state: {st.post_return_fp_week_gain:+.1f} FP/wk" if st.post_return_fp_week_gain is not None else ""
            )
            lines.append(
                f"  {idx}. {st.name} ({st.nba_team}, {pos_s}) - {st.season_fppg:.1f} Seas / {st.median_fppg:.1f} Med | "
                f"est. return {st.return_date or 'TBD'} | drop {st.drop_player_name} -> "
                f"{st.net_fp_week_gain:+.1f} FP/wk (next {result.days_simulated}d){ss_note}"
            )

    return "\n".join(lines)
