"""Schedule-aware trade proposal finder: surfaces realistic win-win 2-for-1, 1-for-1, and 2-for-2 deals."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import combinations

from fantrax_nba_assistant.balance import SimPlayer, _parse_iso_date, simulate_schedule
from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name
from fantrax_nba_assistant.trade import TradePlayerProfile, find_best_waiver_pickups

_HARD_OUT_STATUSES = {"OUT", "O", "SUSPENDED", "INJ", "IR"}
_DEFAULT_ACTIVE_LIMITS: dict[str, int] = {"G": 4, "F": 4, "C": 2}


@dataclass(frozen=True)
class TradeProposal:
    """One realistic, schedule-verified trade proposal with mutual weekly scoring impact."""

    trade_type: str  # "2-for-1" | "1-for-1" | "2-for-2"
    partner_team_id: str
    partner_team_name: str
    give_names: tuple[str, ...]
    give_fppgs: tuple[float, ...]
    give_positions: tuple[str, ...]
    get_names: tuple[str, ...]
    get_fppgs: tuple[float, ...]
    get_positions: tuple[str, ...]
    my_net_fp_week: float
    opp_net_fp_week: float
    raw_fppg_delta: float
    median_fppg_delta: float
    waiver_add_name: str = ""
    waiver_add_fppg: float = 0.0
    waiver_add_pos: str = ""
    opp_drop_name: str = ""
    opp_drop_fppg: float = 0.0
    fairness_tag: str = "FAIR"  # "WIN-WIN" | "FAIR" | "SLIGHT STRETCH"
    pitch: str = ""
    score: float = 0.0


@dataclass(frozen=True)
class TradeFinderResult:
    """Ranked trade proposals discovered across the league."""

    my_team_name: str
    days_simulated: int
    fppg_source: str
    my_baseline_fp_week: float
    best_waiver_name: str
    best_waiver_fppg: float
    trade_type_filter: str
    proposals: list[TradeProposal] = field(default_factory=list)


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
    elif src == "recent":
        avg = rec if rec is not None else (seas if seas is not None else (fantrax_fppg or 0.0))
        med = rec_med if rec_med is not None else (seas_med if seas_med is not None else avg)
    else:
        if seas is not None and rec is not None:
            avg = 0.5 * seas + 0.5 * rec
        else:
            avg = seas if seas is not None else (rec if rec is not None else (fantrax_fppg or 0.0))
        if seas_med is not None and rec_med is not None:
            med = 0.5 * seas_med + 0.5 * rec_med
        else:
            med = seas_med if seas_med is not None else (rec_med if rec_med is not None else avg)

    return round(avg, 2), round(med, 2)


def _build_team_sim_players(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    *,
    start_date: date,
    end_date: date,
    fppg_source: str,
) -> list[SimPlayer]:
    """Build return-date-aware SimPlayers for one fantasy team over [start_date, end_date]."""
    sim_players: list[SimPlayer] = []
    for entry in roster.entries:
        name_key = normalize_player_name(entry.name)
        stats = stats_by_name.get(name_key)
        injury = injuries_by_name.get(name_key)
        fppg, med = _resolve_fppg_and_median(stats, entry.fantrax_fppg, fppg_source)
        if fppg <= 0:
            continue

        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (stats.nba_team if stats else "")
        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        inj_upper = (injury.status if injury else (entry.fantrax_injury_status or "")).strip().upper()
        is_hard_out = inj_upper in _HARD_OUT_STATUSES
        ret_date = _parse_iso_date(injury.return_date if injury else None)

        if is_ir:
            if ret_date is not None and ret_date <= end_date:
                sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        median_fppg=med,
                        is_ir=True,
                        is_out=False,
                        available_from=max(ret_date, start_date),
                    )
                )
            continue

        if is_hard_out:
            if ret_date is not None and ret_date <= end_date:
                sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        median_fppg=med,
                        is_ir=False,
                        is_out=False,
                        available_from=max(ret_date, start_date),
                    )
                )
            else:
                sim_players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        median_fppg=med,
                        is_ir=False,
                        is_out=True,
                    )
                )
            continue

        sim_players.append(
            SimPlayer(
                name=entry.name,
                nba_team=nba_team,
                primary_pos=primary,
                eligible_positions=eligible,
                fppg=fppg,
                median_fppg=med,
                is_ir=False,
                is_out=False,
            )
        )
    return sim_players


def _fairness_tag(opp_net_wk: float) -> str:
    if opp_net_wk >= 5.0:
        return "WIN-WIN"
    if opp_net_wk >= -5.0:
        return "FAIR"
    return "SLIGHT STRETCH"


def find_trade_proposals(
    *,
    my_team_id: str,
    all_rosters: dict[str, TeamRoster],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int] | None = None,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    trade_type: str = "all",
    target_team_query: str = "",
    keep_queries: list[str] | None = None,
    fppg_source: str = "blended",
    min_my_gain_fp_week: float = 5.0,
    min_opp_gain_fp_week: float = -5.0,
    max_per_partner: int = 3,
    top: int = 12,
    start_date: date | None = None,
) -> TradeFinderResult:
    """Discover realistic 2-for-1, 1-for-1, and 2-for-2 trades that boost your projected weekly scoring."""
    if my_team_id not in all_rosters:
        raise ValueError(f"Team ID '{my_team_id}' not found in league rosters.")

    today = start_date or date.today()
    days_count = max(1, len(daily_playing_teams))
    weeks = days_count / 7.0
    end_date = today + timedelta(days=days_count - 1)
    limits = dict(active_limits or _DEFAULT_ACTIVE_LIMITS)
    tt_filter = trade_type.strip().lower()

    my_roster = all_rosters[my_team_id]
    my_sim = _build_team_sim_players(
        my_roster, stats_by_name, injuries_by_name, start_date=today, end_date=end_date, fppg_source=fppg_source
    )
    my_base_cap, _, _, _ = simulate_schedule(my_sim, daily_playing_teams, limits, start_date=today)
    my_base_wk = round(my_base_cap / weeks, 1)

    # Identify untouchable players on my roster (--keep)
    keep_needles = [normalize_player_name(q) for q in (keep_queries or []) if q.strip()]

    def _is_kept(name: str) -> bool:
        nk = normalize_player_name(name)
        return any(needle in nk for needle in keep_needles)

    # Tradable healthy/returning non-IR players on my roster (top 12 meaningful assets, excluding untouchables)
    my_tradable = [p for p in my_sim if not p.is_ir and not p.is_out and p.fppg >= 18.0 and not _is_kept(p.name)]
    my_tradable.sort(key=lambda p: p.fppg, reverse=True)

    # Find best available waiver pickups by position (used to value the open roster spot in 2-for-1 consolidations)
    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]] = {}
    for r in all_rosters.values():
        for e in r.entries:
            roster_lookup[normalize_player_name(e.name)] = (e, r)

    waiver_profiles: list[TradePlayerProfile] = find_best_waiver_pickups(
        stats_by_name=stats_by_name,
        injuries_by_name=injuries_by_name,
        roster_lookup=roster_lookup,
        player_positions_by_name=player_positions_by_name,
        limit=15,
    )
    waiver_sims: list[SimPlayer] = []
    for wp in waiver_profiles:
        w_fppg, w_med = _resolve_fppg_and_median(stats_by_name.get(normalize_player_name(wp.name)), None, fppg_source)
        if w_fppg <= 0:
            continue
        w_pos = wp.positions[0] if wp.positions else "F"
        waiver_sims.append(
            SimPlayer(
                name=wp.name,
                nba_team=wp.nba_team,
                primary_pos=w_pos,
                eligible_positions=wp.positions or (w_pos,),
                fppg=w_fppg,
                median_fppg=w_med,
            )
        )
    # Keep top 1 best waiver per position (G, F, C) + overall best to pick optimal fill for each 2-for-1
    top_waiver_options: list[SimPlayer] = []
    seen_pos: set[str] = set()
    for ws in sorted(waiver_sims, key=lambda p: p.fppg, reverse=True):
        if ws.primary_pos not in seen_pos or len(top_waiver_options) < 3:
            if ws.name not in {x.name for x in top_waiver_options}:
                top_waiver_options.append(ws)
                seen_pos.add(ws.primary_pos)
        if len(top_waiver_options) >= 4:
            break

    best_waiver = top_waiver_options[0] if top_waiver_options else None

    # Filter opponent teams
    team_needle = target_team_query.strip().lower()
    partner_rosters = [
        r
        for tid, r in all_rosters.items()
        if tid != my_team_id and len(r.entries) >= 3 and (not team_needle or team_needle in r.team_name.lower())
    ]

    all_proposals: list[TradeProposal] = []

    for opp_roster in partner_rosters:
        opp_sim = _build_team_sim_players(
            opp_roster, stats_by_name, injuries_by_name, start_date=today, end_date=end_date, fppg_source=fppg_source
        )
        if len(opp_sim) < 3:
            continue
        opp_base_cap, _, _, _ = simulate_schedule(opp_sim, daily_playing_teams, limits, start_date=today)

        opp_tradable = [p for p in opp_sim if not p.is_ir and not p.is_out and p.fppg >= 24.0]
        opp_tradable.sort(key=lambda p: p.fppg, reverse=True)
        opp_non_ir = [p for p in opp_sim if not p.is_ir and not p.is_out]
        if not opp_tradable or not opp_non_ir:
            continue

        # Opponent's weakest non-IR player (who they would drop in a 2-for-1 when receiving 2 players)
        opp_weakest = min(opp_non_ir, key=lambda p: p.fppg)
        partner_proposals: list[TradeProposal] = []

        # ------------------------------------------------------------------
        # 1. 2-FOR-1 CONSOLIDATIONS (give 2 good players, get 1 star + open slot/waiver fill)
        # ------------------------------------------------------------------
        if tt_filter in {"all", "2-for-1", "2for1"} and top_waiver_options:
            # Target opponent's top stars (top 5 players >= 38 FP/G)
            opp_stars = [p for p in opp_tradable[:6] if p.fppg >= 38.0]
            # Use up to 10 tradable players from my roster (focus on solid trade pieces >= 25 FP/G)
            my_pieces = [p for p in my_tradable if p.fppg >= 25.0][:11]

            for star in opp_stars:
                opp_drop = opp_weakest if opp_weakest.name != star.name else None
                if opp_drop is None:
                    alt_drops = [p for p in opp_non_ir if p.name != star.name]
                    opp_drop = min(alt_drops, key=lambda p: p.fppg) if alt_drops else None
                if opp_drop is None:
                    continue

                for p_a, p_b in combinations(my_pieces, 2):
                    # Star must genuinely upgrade over both pieces we send
                    if star.fppg < max(p_a.fppg, p_b.fppg) + 2.5:
                        continue
                    give_sum = p_a.fppg + p_b.fppg
                    opp_out_sum = star.fppg + opp_drop.fppg
                    # Realism window: opponent must get close to or better raw talent (not an insulting lowball or huge overpay)
                    if give_sum < opp_out_sum - 2.0 or give_sum > opp_out_sum + 18.0:
                        continue

                    # Pick the best waiver fill for our open slot
                    my_after_base = [p for p in my_sim if p.name not in {p_a.name, p_b.name}] + [star]
                    best_my_cap = -1e9
                    chosen_waiver = top_waiver_options[0]
                    for w_opt in top_waiver_options:
                        cap_val, _, _, _ = simulate_schedule(my_after_base + [w_opt], daily_playing_teams, limits, start_date=today)
                        if cap_val > best_my_cap:
                            best_my_cap = cap_val
                            chosen_waiver = w_opt

                    my_net_wk = round((best_my_cap - my_base_cap) / weeks, 1)
                    if my_net_wk < min_my_gain_fp_week:
                        continue

                    opp_after = [p for p in opp_sim if p.name not in {star.name, opp_drop.name}] + [p_a, p_b]
                    opp_new_cap, _, _, _ = simulate_schedule(opp_after, daily_playing_teams, limits, start_date=today)
                    opp_net_wk = round((opp_new_cap - opp_base_cap) / weeks, 1)
                    if opp_net_wk < min_opp_gain_fp_week:
                        continue

                    raw_delta = round((star.fppg + chosen_waiver.fppg) - give_sum, 1)
                    med_delta = round(
                        ((star.median_fppg or star.fppg) + (chosen_waiver.median_fppg or chosen_waiver.fppg))
                        - ((p_a.median_fppg or p_a.fppg) + (p_b.median_fppg or p_b.fppg)),
                        1,
                    )
                    ftag = _fairness_tag(opp_net_wk)
                    win_win_bonus = 12.0 if opp_net_wk >= 5.0 else 0.0
                    score = round(my_net_wk + 0.45 * min(opp_net_wk, 40.0) + win_win_bonus, 1)
                    pitch = (
                        f"You consolidate into star {star.name} ({star.fppg:.1f}) + add {chosen_waiver.name} "
                        f"({chosen_waiver.fppg:.1f}, {chosen_waiver.primary_pos}); "
                        f"{opp_roster.team_name} replaces {opp_drop.name} ({opp_drop.fppg:.1f}) with two starters "
                        f"({opp_net_wk:+.1f} FP/wk)."
                    )
                    partner_proposals.append(
                        TradeProposal(
                            trade_type="2-for-1",
                            partner_team_id=opp_roster.team_id,
                            partner_team_name=opp_roster.team_name,
                            give_names=(p_a.name, p_b.name),
                            give_fppgs=(p_a.fppg, p_b.fppg),
                            give_positions=(p_a.primary_pos, p_b.primary_pos),
                            get_names=(star.name,),
                            get_fppgs=(star.fppg,),
                            get_positions=(star.primary_pos,),
                            my_net_fp_week=my_net_wk,
                            opp_net_fp_week=opp_net_wk,
                            raw_fppg_delta=raw_delta,
                            median_fppg_delta=med_delta,
                            waiver_add_name=chosen_waiver.name,
                            waiver_add_fppg=chosen_waiver.fppg,
                            waiver_add_pos=chosen_waiver.primary_pos,
                            opp_drop_name=opp_drop.name,
                            opp_drop_fppg=opp_drop.fppg,
                            fairness_tag=ftag,
                            pitch=pitch,
                            score=score,
                        )
                    )

        # ------------------------------------------------------------------
        # 2. 1-FOR-1 POSITIONAL REBALANCE SWAPS (different primary positions, similar FP/G)
        # ------------------------------------------------------------------
        if tt_filter in {"all", "1-for-1", "1for1"}:
            for my_p in my_tradable[:10]:
                for opp_p in opp_tradable[:10]:
                    if my_p.primary_pos == opp_p.primary_pos:
                        continue
                    if abs(my_p.fppg - opp_p.fppg) > 5.5:
                        continue

                    my_after = [p for p in my_sim if p.name != my_p.name] + [opp_p]
                    my_new_cap, _, _, _ = simulate_schedule(my_after, daily_playing_teams, limits, start_date=today)
                    my_net_wk = round((my_new_cap - my_base_cap) / weeks, 1)
                    if my_net_wk < min_my_gain_fp_week:
                        continue

                    opp_after = [p for p in opp_sim if p.name != opp_p.name] + [my_p]
                    opp_new_cap, _, _, _ = simulate_schedule(opp_after, daily_playing_teams, limits, start_date=today)
                    opp_net_wk = round((opp_new_cap - opp_base_cap) / weeks, 1)
                    if opp_net_wk < min_opp_gain_fp_week:
                        continue

                    raw_delta = round(opp_p.fppg - my_p.fppg, 1)
                    med_delta = round((opp_p.median_fppg or opp_p.fppg) - (my_p.median_fppg or my_p.fppg), 1)
                    ftag = _fairness_tag(opp_net_wk)
                    win_win_bonus = 12.0 if opp_net_wk >= 5.0 else 0.0
                    score = round(my_net_wk + 0.45 * min(opp_net_wk, 40.0) + win_win_bonus, 1)
                    pitch = (
                        f"Positional swap ({my_p.primary_pos}->{opp_p.primary_pos}): equal-tier value "
                        f"({my_p.fppg:.1f} vs {opp_p.fppg:.1f}) that unlocks active slots for both teams "
                        f"(you {my_net_wk:+.1f} / {opp_roster.team_name} {opp_net_wk:+.1f} FP/wk)."
                    )
                    partner_proposals.append(
                        TradeProposal(
                            trade_type="1-for-1",
                            partner_team_id=opp_roster.team_id,
                            partner_team_name=opp_roster.team_name,
                            give_names=(my_p.name,),
                            give_fppgs=(my_p.fppg,),
                            give_positions=(my_p.primary_pos,),
                            get_names=(opp_p.name,),
                            get_fppgs=(opp_p.fppg,),
                            get_positions=(opp_p.primary_pos,),
                            my_net_fp_week=my_net_wk,
                            opp_net_fp_week=opp_net_wk,
                            raw_fppg_delta=raw_delta,
                            median_fppg_delta=med_delta,
                            fairness_tag=ftag,
                            pitch=pitch,
                            score=score,
                        )
                    )

        # ------------------------------------------------------------------
        # 3. 2-FOR-2 MUTUAL REBALANCE / UPGRADE SWAPS
        # ------------------------------------------------------------------
        if tt_filter in {"all", "2-for-2", "2for2"}:
            my_top8 = my_tradable[:8]
            opp_top8 = opp_tradable[:8]
            for p_a, p_b in combinations(my_top8, 2):
                give_sum = p_a.fppg + p_b.fppg
                give_pos_set = sorted((p_a.primary_pos, p_b.primary_pos))
                for q_x, q_y in combinations(opp_top8, 2):
                    get_sum = q_x.fppg + q_y.fppg
                    if abs(get_sum - give_sum) > 5.0:
                        continue
                    # Require meaningful structural change (either positional mix shifts or best-player upgrade)
                    get_pos_set = sorted((q_x.primary_pos, q_y.primary_pos))
                    best_upgrade = max(q_x.fppg, q_y.fppg) >= max(p_a.fppg, p_b.fppg) + 3.0
                    if give_pos_set == get_pos_set and not best_upgrade:
                        continue

                    my_after = [p for p in my_sim if p.name not in {p_a.name, p_b.name}] + [q_x, q_y]
                    my_new_cap, _, _, _ = simulate_schedule(my_after, daily_playing_teams, limits, start_date=today)
                    my_net_wk = round((my_new_cap - my_base_cap) / weeks, 1)
                    if my_net_wk < min_my_gain_fp_week:
                        continue

                    opp_after = [p for p in opp_sim if p.name not in {q_x.name, q_y.name}] + [p_a, p_b]
                    opp_new_cap, _, _, _ = simulate_schedule(opp_after, daily_playing_teams, limits, start_date=today)
                    opp_net_wk = round((opp_new_cap - opp_base_cap) / weeks, 1)
                    if opp_net_wk < min_opp_gain_fp_week:
                        continue

                    raw_delta = round(get_sum - give_sum, 1)
                    med_delta = round(
                        ((q_x.median_fppg or q_x.fppg) + (q_y.median_fppg or q_y.fppg))
                        - ((p_a.median_fppg or p_a.fppg) + (p_b.median_fppg or p_b.fppg)),
                        1,
                    )
                    ftag = _fairness_tag(opp_net_wk)
                    win_win_bonus = 12.0 if opp_net_wk >= 5.0 else 0.0
                    score = round(my_net_wk + 0.45 * min(opp_net_wk, 40.0) + win_win_bonus, 1)
                    pitch = (
                        f"Balanced 2-for-2 ({raw_delta:+.1f} raw FP/G) improving schedule & positional fit "
                        f"(you {my_net_wk:+.1f} / {opp_roster.team_name} {opp_net_wk:+.1f} FP/wk)."
                    )
                    partner_proposals.append(
                        TradeProposal(
                            trade_type="2-for-2",
                            partner_team_id=opp_roster.team_id,
                            partner_team_name=opp_roster.team_name,
                            give_names=(p_a.name, p_b.name),
                            give_fppgs=(p_a.fppg, p_b.fppg),
                            give_positions=(p_a.primary_pos, p_b.primary_pos),
                            get_names=(q_x.name, q_y.name),
                            get_fppgs=(q_x.fppg, q_y.fppg),
                            get_positions=(q_x.primary_pos, q_y.primary_pos),
                            my_net_fp_week=my_net_wk,
                            opp_net_fp_week=opp_net_wk,
                            raw_fppg_delta=raw_delta,
                            median_fppg_delta=med_delta,
                            fairness_tag=ftag,
                            pitch=pitch,
                            score=score,
                        )
                    )

        # Deduplicate per partner (avoid showing 5 near-identical offers for the exact same target star)
        partner_proposals.sort(key=lambda pr: (pr.score, pr.my_net_fp_week), reverse=True)
        chosen_for_partner: list[TradeProposal] = []
        seen_target_keys: set[tuple[str, tuple[str, ...]]] = set()
        for prop in partner_proposals:
            key = (prop.trade_type, prop.get_names)
            if key in seen_target_keys:
                continue
            seen_target_keys.add(key)
            chosen_for_partner.append(prop)
            if len(chosen_for_partner) >= max_per_partner:
                break
        all_proposals.extend(chosen_for_partner)

    all_proposals.sort(key=lambda pr: (pr.score, pr.my_net_fp_week), reverse=True)

    return TradeFinderResult(
        my_team_name=my_roster.team_name,
        days_simulated=days_count,
        fppg_source=fppg_source,
        my_baseline_fp_week=my_base_wk,
        best_waiver_name=best_waiver.name if best_waiver else "",
        best_waiver_fppg=best_waiver.fppg if best_waiver else 0.0,
        trade_type_filter=tt_filter,
        proposals=all_proposals[:top],
    )


def format_trade_finder_report(result: TradeFinderResult) -> str:
    """Format ranked schedule-verified win-win trade proposals."""
    waiver_note = (
        f"Top waiver fill for 2-for-1 open slots: {result.best_waiver_name} ({result.best_waiver_fppg:.1f} FP/G)"
        if result.best_waiver_name
        else "No waiver fill available"
    )
    lines = [
        f"Schedule-Aware Trade Proposal Finder: {result.my_team_name}",
        f"Simulated next {result.days_simulated} days ({result.days_simulated / 7.0:.1f} wks) | "
        f"Baseline: {result.my_baseline_fp_week:.1f} FP/wk | Model: {result.fppg_source} FP/G | Filter: {result.trade_type_filter}",
        waiver_note,
    ]

    if not result.proposals:
        lines.append("")
        lines.append("No realistic mutually beneficial trades matched your filters. Try lowering --min-opp-gain or --min-my-gain.")
        return "\n".join(lines)

    lines.append("")
    lines.append("TOP RECOMMENDED TRADE PROPOSALS (RANKED BY MUTUAL WEEKLY SCORING IMPACT):")
    for idx, p in enumerate(result.proposals, start=1):
        give_str = " + ".join(f"{n} ({pos}, {fp:.1f})" for n, pos, fp in zip(p.give_names, p.give_positions, p.give_fppgs))
        get_str = " + ".join(f"{n} ({pos}, {fp:.1f})" for n, pos, fp in zip(p.get_names, p.get_positions, p.get_fppgs))
        lines.append(
            f"  {idx}. [{p.trade_type} | {p.fairness_tag}] vs. {p.partner_team_name} -> "
            f"You: {p.my_net_fp_week:+.1f} FP/wk | Opp: {p.opp_net_fp_week:+.1f} FP/wk "
            f"(FP/G {p.raw_fppg_delta:+.1f} / Med {p.median_fppg_delta:+.1f})"
        )
        lines.append(f"     GIVE: {give_str}")
        lines.append(f"     GET:  {get_str}")
        if p.waiver_add_name:
            lines.append(
                f"     FILL: +Add {p.waiver_add_name} ({p.waiver_add_pos}, {p.waiver_add_fppg:.1f}) from waivers "
                f"| Opp drops {p.opp_drop_name} ({p.opp_drop_fppg:.1f})"
            )
        lines.append(f"     WHY:  {p.pitch}")

    return "\n".join(lines)
