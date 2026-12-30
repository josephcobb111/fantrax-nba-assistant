"""Fantasy basketball trade assessor, waiver pickup recommendations, and counter-offer finder."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from fantrax_nba_assistant.models import InjuryReport, PlayerStats, RosterEntry, RosterStatus, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name


@dataclass(frozen=True)
class TradePlayerProfile:
    """Evaluated stats, volatility, injury, and position info for one player in a trade."""

    name: str
    nba_team: str
    positions: tuple[str, ...]
    season_gp: int
    season_fppg: float
    recent_fppg: float
    blended_fppg: float
    mean_fpm: float
    p10_fpts: float
    p90_fpts: float
    cv_fpts_pct: float
    season_median_fpts: float = 0.0
    recent_median_fpts: float = 0.0
    injury: InjuryReport | None = None
    owner_team_id: str = ""
    owner_team_name: str = ""


@dataclass(frozen=True)
class CounterOfferSuggestion:
    """A suggested alternative trade with the same trade partner."""

    give_names: tuple[str, ...]
    get_names: tuple[str, ...]
    season_delta: float
    recent_delta: float
    adjusted_delta: float
    summary: str


@dataclass(frozen=True)
class TeamTradeSimResult:
    """Schedule-based active-lineup simulation impact of a trade for one fantasy team."""

    team_name: str
    before_fp_week: float
    after_fp_week: float
    net_fp_week: float
    before_benched_fp_week: float
    after_benched_fp_week: float
    empty_slots_before: dict[str, int] = field(default_factory=dict)
    empty_slots_after: dict[str, int] = field(default_factory=dict)
    outgoing_starts: list[tuple[str, int, int]] = field(default_factory=list)
    incoming_starts: list[tuple[str, int, int]] = field(default_factory=list)
    roster_counts_before: dict[str, int] = field(default_factory=dict)
    roster_counts_after: dict[str, int] = field(default_factory=dict)
    auto_drops: list[str] = field(default_factory=list)
    waiver_adds: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TradeContextSimulation:
    """Dual-team schedule and roster-health simulation for one evaluation horizon."""

    label: str
    days_simulated: int
    fppg_source: str
    my_team: TeamTradeSimResult
    partner_team: TeamTradeSimResult | None = None


@dataclass(frozen=True)
class TradeAssessment:
    """Full analytical evaluation of a proposed fantasy basketball trade."""

    give_players: list[TradePlayerProfile]
    get_players: list[TradePlayerProfile]
    give_season_total: float
    get_season_total: float
    season_delta: float
    give_recent_total: float
    get_recent_total: float
    recent_delta: float
    replacement_fppg: float
    adjusted_season_delta: float
    adjusted_recent_delta: float
    best_player_name: str
    best_player_side: str  # "GIVE" | "GET"
    verdict: str  # "STRONG ACCEPT" | "LEAN ACCEPT" | "FAIR / TOSS-UP" | "LEAN DECLINE" | "DECLINE"
    reasons: list[str] = field(default_factory=list)
    pos_before: dict[str, int] = field(default_factory=dict)
    pos_after: dict[str, int] = field(default_factory=dict)
    pos_limits: dict[str, int] = field(default_factory=dict)
    partner_team_name: str = ""
    waiver_pickups: list[TradePlayerProfile] = field(default_factory=list)
    drop_candidates: list[TradePlayerProfile] = field(default_factory=list)
    counters: list[CounterOfferSuggestion] = field(default_factory=list)
    give_median_total: float = 0.0
    get_median_total: float = 0.0
    median_delta: float = 0.0
    adjusted_median_delta: float = 0.0
    context_simulations: list[TradeContextSimulation] = field(default_factory=list)
    contextual_verdict: str = ""


def resolve_player_name(
    query: str,
    stats_by_name: dict[str, PlayerStats],
    rosters: dict[str, TeamRoster] | None = None,
) -> str:
    """Match an exact, token (first/last name), or substring player query."""
    needle = normalize_player_name(query)
    if not needle:
        raise ValueError("Player name cannot be empty.")

    if needle in stats_by_name:
        return needle

    candidates: dict[str, str] = {k: v.player_name for k, v in stats_by_name.items()}
    for roster in (rosters or {}).values():
        for entry in roster.entries:
            key = normalize_player_name(entry.name)
            candidates.setdefault(key, entry.name)

    if needle in candidates:
        return needle

    rostered_keys = {normalize_player_name(e.name) for r in (rosters or {}).values() for e in r.entries}

    # 1. Exact last-name match
    last_matches = [k for k in candidates if k.split() and k.split()[-1] == needle]
    if len(last_matches) == 1:
        return last_matches[0]
    if len(last_matches) > 1:
        rostered_last = [k for k in last_matches if k in rostered_keys]
        if len(rostered_last) == 1:
            return rostered_last[0]

    # 2. Exact first-name / word token match (e.g. "OG" -> "og anunoby")
    token_matches = [k for k in candidates if needle in k.split()]
    if len(token_matches) == 1:
        return token_matches[0]
    if len(token_matches) > 1:
        rostered_tok = [k for k in token_matches if k in rostered_keys]
        if len(rostered_tok) == 1:
            return rostered_tok[0]

    # 3. General substring match
    sub_matches = [k for k in candidates if needle in k]
    if len(sub_matches) == 1:
        return sub_matches[0]
    if len(sub_matches) > 1:
        rostered_sub = [k for k in sub_matches if k in rostered_keys]
        if len(rostered_sub) == 1:
            return rostered_sub[0]
        display = ", ".join(sorted(candidates[k] for k in sub_matches[:6]))
        raise ValueError(f"Ambiguous player name '{query}'. Matches: {display}")

    raise ValueError(f"Could not find player '{query}' in NBA stats or league rosters.")


def build_player_profile(
    name_key: str,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]],
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
) -> TradePlayerProfile:
    """Assemble a TradePlayerProfile from game-log stats, injuries, and Fantrax roster metadata."""
    stats = stats_by_name.get(name_key)
    injury = injuries_by_name.get(name_key)
    entry_pair = roster_lookup.get(name_key)
    entry = entry_pair[0] if entry_pair else None
    owner = entry_pair[1] if entry_pair else None

    if injury is None and entry is not None and entry.fantrax_injury_status:
        injury = InjuryReport(
            player_name=entry.name,
            nba_team=entry.nba_team,
            status=entry.fantrax_injury_status,
            comment="Flagged injured on Fantrax",
        )

    display_name = stats.player_name if stats else (entry.name if entry else name_key.title())
    nba_team = (stats.nba_team if stats else "") or (entry.nba_team if entry else "")
    positions = entry.eligible_positions if (entry and entry.eligible_positions) else ((player_positions_by_name or {}).get(name_key) or ())

    season_gp = (
        stats.season_games_played
        if (stats and stats.season_games_played is not None)
        else (stats.games_played if stats else (entry.fantrax_gp or 0 if entry else 0))
    )
    season_fppg = (
        stats.season_fppg
        if (stats and stats.season_fppg is not None)
        else (entry.fantrax_fppg if (entry and entry.fantrax_fppg is not None) else 0.0)
    )
    recent_fppg = stats.recent_fppg if (stats and stats.recent_fppg is not None) else season_fppg
    season_median = stats.season_median_fpts if (stats and stats.season_median_fpts is not None) else season_fppg
    recent_median = stats.recent_median_fpts if (stats and stats.recent_median_fpts is not None) else recent_fppg
    blended = round(0.5 * season_fppg + 0.5 * recent_fppg, 2)

    return TradePlayerProfile(
        name=display_name,
        nba_team=nba_team,
        positions=positions,
        season_gp=season_gp,
        season_fppg=round(season_fppg, 2),
        recent_fppg=round(recent_fppg, 2),
        blended_fppg=blended,
        mean_fpm=round(stats.mean_fpm, 3) if (stats and stats.mean_fpm is not None) else 0.0,
        p10_fpts=round(stats.p10_fpts, 1) if (stats and stats.p10_fpts is not None) else 0.0,
        p90_fpts=round(stats.p90_fpts, 1) if (stats and stats.p90_fpts is not None) else 0.0,
        cv_fpts_pct=round(stats.cv_fpts_pct, 1) if (stats and stats.cv_fpts_pct is not None) else 0.0,
        season_median_fpts=round(season_median, 2),
        recent_median_fpts=round(recent_median, 2),
        injury=injury,
        owner_team_id=owner.team_id if owner else "",
        owner_team_name=owner.team_name if owner else "",
    )


def find_best_waiver_pickups(
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]],
    *,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    needed_positions: set[str] | None = None,
    min_games: int = 5,
    limit: int = 5,
) -> list[TradePlayerProfile]:
    """Find the top healthy unrostered NBA players available on waivers/free agency."""
    candidates: list[tuple[float, TradePlayerProfile]] = []
    out_statuses = {"OUT", "O", "SUSPENDED", "INJ", "IR"}

    for name_key, stats in stats_by_name.items():
        if name_key in roster_lookup:
            continue
        gp = stats.season_games_played if stats.season_games_played is not None else stats.games_played
        if gp < min_games:
            continue
        injury = injuries_by_name.get(name_key)
        if injury is not None and injury.status.strip().upper() in out_statuses:
            continue

        profile = build_player_profile(
            name_key=name_key,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            player_positions_by_name=player_positions_by_name,
        )
        if profile.blended_fppg <= 0:
            continue

        # Small tiebreaker (+1.5) if the free agent fills a position your roster lost/needs
        pos_bonus = 1.5 if (needed_positions and (set(profile.positions) & needed_positions)) else 0.0
        # Slight penalty for Day-To-Day / Questionable waiver pickups
        dtd_penalty = -1.5 if injury is not None else 0.0
        rank_score = profile.blended_fppg + pos_bonus + dtd_penalty
        candidates.append((rank_score, profile))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates[:limit]]


def find_drop_candidates(
    my_roster: TeamRoster | None,
    excluded_names: set[str],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]],
    *,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    limit: int = 3,
) -> list[TradePlayerProfile]:
    """Identify the weakest non-IR players on your roster to drop in a 1-for-2 / 2-for-3 deal."""
    if my_roster is None:
        return []
    candidates: list[TradePlayerProfile] = []
    for entry in my_roster.entries:
        if entry.roster_status == RosterStatus.INJURED_RESERVE:
            continue
        key = normalize_player_name(entry.name)
        if key in excluded_names:
            continue
        profile = build_player_profile(
            name_key=key,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            player_positions_by_name=player_positions_by_name,
        )
        candidates.append(profile)
    candidates.sort(key=lambda p: p.blended_fppg)
    return candidates[:limit]


def estimate_replacement_fppg(
    my_roster: TeamRoster | None,
    stats_by_name: dict[str, PlayerStats],
    fallback: float = 26.0,
) -> float:
    """Estimate waiver/end-of-bench replacement FP/G when waiver pool data is unavailable."""
    if my_roster is None:
        return fallback
    non_ir_scores: list[float] = []
    for entry in my_roster.entries:
        if entry.roster_status == RosterStatus.INJURED_RESERVE:
            continue
        stats = stats_by_name.get(normalize_player_name(entry.name))
        val = stats.season_fppg if (stats and stats.season_fppg is not None) else entry.fantrax_fppg
        if val is not None and val > 0:
            non_ir_scores.append(val)
    if len(non_ir_scores) < 3:
        return fallback
    non_ir_scores.sort()
    return round(sum(non_ir_scores[:2]) / 2.0, 2)


def _count_positions(entries: list[RosterEntry]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        if entry.roster_status == RosterStatus.INJURED_RESERVE:
            continue
        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        if primary:
            counts[primary] = counts.get(primary, 0) + 1
    return counts


def _primary_pos(profile: TradePlayerProfile) -> str:
    return profile.positions[0] if profile.positions else ""


def evaluate_trade(
    give_queries: list[str],
    get_queries: list[str],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    *,
    rosters: dict[str, TeamRoster] | None = None,
    my_team_id: str = "",
    pos_limits: dict[str, int] | None = None,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    replacement_fppg: float | None = None,
    include_counters: bool = False,
    daily_playing_teams: list[set[str]] | None = None,
    near_term_days: int = 28,
    max_roster_size: int | None = None,
    fppg_source: str = "blended",
    start_date: date | None = None,
) -> TradeAssessment:
    """Evaluate a proposed fantasy basketball trade across value, trend, floor, injury, waivers, and roster fit."""
    if not give_queries or not get_queries:
        raise ValueError("Both --give and --get must contain at least one player.")

    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]] = {}
    for roster in (rosters or {}).values():
        for entry in roster.entries:
            roster_lookup[normalize_player_name(entry.name)] = (entry, roster)

    give_keys = [resolve_player_name(q, stats_by_name, rosters) for q in give_queries]
    get_keys = [resolve_player_name(q, stats_by_name, rosters) for q in get_queries]

    give_players = [build_player_profile(k, stats_by_name, injuries_by_name, roster_lookup, player_positions_by_name) for k in give_keys]
    get_players = [build_player_profile(k, stats_by_name, injuries_by_name, roster_lookup, player_positions_by_name) for k in get_keys]

    give_season = round(sum(p.season_fppg for p in give_players), 2)
    get_season = round(sum(p.season_fppg for p in get_players), 2)
    season_delta = round(get_season - give_season, 2)

    give_recent = round(sum(p.recent_fppg for p in give_players), 2)
    get_recent = round(sum(p.recent_fppg for p in get_players), 2)
    recent_delta = round(get_recent - give_recent, 2)

    give_median = round(sum(p.season_median_fpts for p in give_players), 2)
    get_median = round(sum(p.season_median_fpts for p in get_players), 2)
    median_delta = round(get_median - give_median, 2)

    my_roster = (rosters or {}).get(my_team_id) if my_team_id else None

    # Positional impact on your non-IR roster
    pos_before = _count_positions(my_roster.entries) if my_roster else {}
    pos_after = dict(pos_before)
    if my_roster:
        for p in give_players:
            pos = _primary_pos(p)
            if pos and pos_after.get(pos, 0) > 0:
                pos_after[pos] -= 1
        for p in get_players:
            pos = _primary_pos(p)
            if pos:
                pos_after[pos] = pos_after.get(pos, 0) + 1

    # Identify positions where post-trade depth is tight relative to active slot limits
    needed_positions: set[str] = set()
    for pos, limit_cnt in (pos_limits or {}).items():
        if pos_after.get(pos, 0) <= limit_cnt:
            needed_positions.add(pos)

    # Uneven trade handling: suggest real waiver pickups (when opening slots) or drop candidates (when adding slots)
    slot_diff = len(give_players) - len(get_players)
    waiver_pickups: list[TradePlayerProfile] = []
    drop_candidates: list[TradePlayerProfile] = []

    if slot_diff > 0 and rosters:
        waiver_pickups = find_best_waiver_pickups(
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            player_positions_by_name=player_positions_by_name,
            needed_positions=needed_positions or None,
            limit=max(5, slot_diff + 2),
        )
    elif slot_diff < 0 and my_roster is not None:
        drop_candidates = find_drop_candidates(
            my_roster=my_roster,
            excluded_names=set(give_keys),
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            player_positions_by_name=player_positions_by_name,
            limit=max(3, abs(slot_diff) + 1),
        )

    if replacement_fppg is not None:
        rep_fppg = round(replacement_fppg, 2)
        adjusted_season_delta = round(season_delta + slot_diff * rep_fppg, 2)
        adjusted_recent_delta = round(recent_delta + slot_diff * rep_fppg, 2)
        adjusted_median_delta = round(median_delta + slot_diff * rep_fppg, 2)
    elif slot_diff > 0 and len(waiver_pickups) >= slot_diff:
        chosen_waivers = waiver_pickups[:slot_diff]
        waiver_season_add = sum(p.season_fppg for p in chosen_waivers)
        waiver_recent_add = sum(p.recent_fppg for p in chosen_waivers)
        waiver_median_add = sum(p.season_median_fpts for p in chosen_waivers)
        rep_fppg = round(sum(p.blended_fppg for p in chosen_waivers) / slot_diff, 2)
        adjusted_season_delta = round(season_delta + waiver_season_add, 2)
        adjusted_recent_delta = round(recent_delta + waiver_recent_add, 2)
        adjusted_median_delta = round(median_delta + waiver_median_add, 2)
        if my_roster:
            for p in chosen_waivers:
                w_pos = _primary_pos(p)
                if w_pos:
                    pos_after[w_pos] = pos_after.get(w_pos, 0) + 1
    elif slot_diff < 0 and len(drop_candidates) >= abs(slot_diff):
        chosen_drops = drop_candidates[: abs(slot_diff)]
        drop_season_cost = sum(p.season_fppg for p in chosen_drops)
        drop_recent_cost = sum(p.recent_fppg for p in chosen_drops)
        drop_median_cost = sum(p.season_median_fpts for p in chosen_drops)
        rep_fppg = round(sum(p.blended_fppg for p in chosen_drops) / abs(slot_diff), 2)
        adjusted_season_delta = round(season_delta - drop_season_cost, 2)
        adjusted_recent_delta = round(recent_delta - drop_recent_cost, 2)
        adjusted_median_delta = round(median_delta - drop_median_cost, 2)
        if my_roster:
            for p in chosen_drops:
                d_pos = _primary_pos(p)
                if d_pos and pos_after.get(d_pos, 0) > 0:
                    pos_after[d_pos] -= 1
    else:
        rep_fppg = estimate_replacement_fppg(my_roster, stats_by_name)
        adjusted_season_delta = round(season_delta + slot_diff * rep_fppg, 2)
        adjusted_recent_delta = round(recent_delta + slot_diff * rep_fppg, 2)
        adjusted_median_delta = round(median_delta + slot_diff * rep_fppg, 2)

    # Best player in the deal
    best_give = max(give_players, key=lambda p: p.blended_fppg)
    best_get = max(get_players, key=lambda p: p.blended_fppg)
    if best_get.blended_fppg > best_give.blended_fppg:
        best_player_name = best_get.name
        best_player_side = "GET"
    else:
        best_player_name = best_give.name
        best_player_side = "GIVE"

    # Composite trade score (50% adjusted season, 50% adjusted recent, +1.5 bonus for best player)
    blended_delta = 0.5 * adjusted_season_delta + 0.5 * adjusted_recent_delta
    if best_player_side == "GET":
        composite_score = blended_delta + 1.5
    else:
        composite_score = blended_delta - 1.5

    if composite_score >= 5.0:
        verdict = "STRONG ACCEPT"
    elif composite_score >= 2.0:
        verdict = "LEAN ACCEPT"
    elif composite_score > -2.0:
        verdict = "FAIR / TOSS-UP"
    elif composite_score > -5.0:
        verdict = "LEAN DECLINE"
    else:
        verdict = "DECLINE"

    reasons = _build_trade_reasons(
        give_players=give_players,
        get_players=get_players,
        season_delta=season_delta,
        recent_delta=recent_delta,
        adjusted_season_delta=adjusted_season_delta,
        adjusted_recent_delta=adjusted_recent_delta,
        slot_diff=slot_diff,
        rep_fppg=rep_fppg,
        waiver_pickups=waiver_pickups,
        drop_candidates=drop_candidates,
        best_player_name=best_player_name,
        best_player_side=best_player_side,
        pos_before=pos_before,
        pos_after=pos_after,
        pos_limits=pos_limits or {},
    )

    # Identify trade partner from --get players
    partner_ids = {p.owner_team_id for p in get_players if p.owner_team_id and p.owner_team_id != my_team_id}
    partner_roster = (rosters or {}).get(next(iter(partner_ids))) if len(partner_ids) == 1 else None
    partner_name = partner_roster.team_name if partner_roster else ""

    # Context evaluation: schedule-based active-lineup simulation (near-term return dates + steady-state healthy)
    context_sims: list[TradeContextSimulation] = []
    contextual_verdict = ""
    if daily_playing_teams and my_roster is not None:
        context_sims, contextual_verdict = _run_trade_context_simulations(
            my_roster=my_roster,
            partner_roster=partner_roster,
            give_players=give_players,
            get_players=get_players,
            waiver_pickups=waiver_pickups,
            drop_candidates=drop_candidates,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            player_positions_by_name=player_positions_by_name,
            daily_playing_teams=daily_playing_teams,
            active_limits=pos_limits or {"G": 4, "F": 4, "C": 2},
            near_term_days=near_term_days,
            max_roster_size=max_roster_size,
            fppg_source=fppg_source,
            start_date=start_date or date.today(),
        )
        if context_sims:
            nt = context_sims[0]
            ss = context_sims[-1] if len(context_sims) > 1 else None
            if ss is not None:
                msg = (
                    f"Roster & schedule context ({fppg_source}): "
                    f"{nt.my_team.net_fp_week:+.1f} FP/wk near-term ({nt.days_simulated}d), "
                    f"{ss.my_team.net_fp_week:+.1f} FP/wk steady-state ({ss.days_simulated}d)"
                )
                if ss.partner_team is not None:
                    msg += (
                        f" | {ss.partner_team.team_name}: "
                        f"{nt.partner_team.net_fp_week:+.1f} near-term, "
                        f"{ss.partner_team.net_fp_week:+.1f} steady-state"
                        if nt.partner_team is not None
                        else f" | {ss.partner_team.team_name}: {ss.partner_team.net_fp_week:+.1f} steady-state"
                    )
                reasons.append(msg + ".")
            else:
                msg = f"Roster & schedule context ({nt.days_simulated}d, {fppg_source}): {nt.my_team.net_fp_week:+.1f} FP/wk"
                if nt.partner_team is not None:
                    msg += f" | {nt.partner_team.team_name}: {nt.partner_team.net_fp_week:+.1f} FP/wk"
                reasons.append(msg + ".")

            if contextual_verdict and contextual_verdict != verdict:
                reasons.append(
                    f"Isolation vs. context divergence: player stats alone rate {verdict}, "
                    f"but active-slot fit & schedule rate {contextual_verdict}."
                )

    counters: list[CounterOfferSuggestion] = []
    if include_counters and partner_roster is not None and blended_delta < 6.0:
        counters = suggest_counters(
            give_players=give_players,
            get_players=get_players,
            partner_roster=partner_roster,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            replacement_fppg=rep_fppg,
            current_blended_delta=blended_delta,
            player_positions_by_name=player_positions_by_name,
        )

    return TradeAssessment(
        give_players=give_players,
        get_players=get_players,
        give_season_total=give_season,
        get_season_total=get_season,
        season_delta=season_delta,
        give_recent_total=give_recent,
        get_recent_total=get_recent,
        recent_delta=recent_delta,
        replacement_fppg=rep_fppg,
        adjusted_season_delta=adjusted_season_delta,
        adjusted_recent_delta=adjusted_recent_delta,
        best_player_name=best_player_name,
        best_player_side=best_player_side,
        verdict=verdict,
        reasons=reasons,
        pos_before=pos_before,
        pos_after=pos_after,
        pos_limits=pos_limits or {},
        partner_team_name=partner_name,
        waiver_pickups=waiver_pickups,
        drop_candidates=drop_candidates,
        counters=counters,
        give_median_total=give_median,
        get_median_total=get_median,
        median_delta=median_delta,
        adjusted_median_delta=adjusted_median_delta,
        context_simulations=context_sims,
        contextual_verdict=contextual_verdict,
    )


def _parse_return_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except ValueError:
        return None


def _profile_sim_fppg(profile: TradePlayerProfile, fppg_source: str) -> float:
    src = fppg_source.strip().lower()
    if src == "season":
        return round(profile.season_fppg if profile.season_fppg > 0 else profile.recent_fppg, 2)
    if src == "recent":
        return round(profile.recent_fppg if profile.recent_fppg > 0 else profile.season_fppg, 2)
    return round(profile.blended_fppg, 2)


def _entry_sim_fppg(
    entry: RosterEntry,
    stats: PlayerStats | None,
    fppg_source: str,
) -> float:
    seas = stats.season_fppg if (stats and stats.season_fppg is not None) else None
    rec = stats.recent_fppg if (stats and stats.recent_fppg is not None) else None
    fallback = entry.fantrax_fppg or 0.0
    src = fppg_source.strip().lower()
    if src == "season":
        val = seas if seas is not None else (rec if rec is not None else fallback)
    elif src == "recent":
        val = rec if rec is not None else (seas if seas is not None else fallback)
    else:
        if seas is not None and rec is not None:
            val = 0.5 * seas + 0.5 * rec
        else:
            val = seas if seas is not None else (rec if rec is not None else fallback)
    return round(val, 2)


def _count_sim_positions(players: list[object]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for p in players:
        pos = getattr(p, "primary_pos", "")
        if pos:
            counts[pos] = counts.get(pos, 0) + 1
    return counts


def _format_pos_split(counts: dict[str, int]) -> str:
    parts = [f"{counts.get(pos, 0)}{pos}" for pos in ("G", "F", "C") if pos in counts or counts.get(pos, 0) > 0]
    for pos in sorted(counts):
        if pos not in {"G", "F", "C"} and counts[pos] > 0:
            parts.append(f"{counts[pos]}{pos}")
    return "/".join(parts) if parts else "-"


def _build_trade_sim_roster(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    *,
    start_date: date,
    end_date: date,
    fppg_source: str,
    steady_state: bool,
    cap: int,
    protected_keys: set[str],
) -> tuple[list, list[str]]:
    """Build legal-cap SimPlayers for one team in near-term return-date or steady-state healthy mode."""
    from fantrax_nba_assistant.balance import SimPlayer

    out_statuses = {"OUT", "O", "SUSPENDED", "INJ", "IR"}
    players: list[SimPlayer] = []
    auto_drops: list[str] = []

    for entry in roster.entries:
        is_ir = entry.roster_status == RosterStatus.INJURED_RESERVE
        key = normalize_player_name(entry.name)
        st = stats_by_name.get(key)
        inj = injuries_by_name.get(key)
        ret_date = _parse_return_date(inj.return_date if inj else None)
        is_hard_out = inj is not None and inj.status.strip().upper() in out_statuses
        fppg = _entry_sim_fppg(entry, st, fppg_source)
        primary = entry.eligible_positions[0] if entry.eligible_positions else entry.slot_position
        eligible = entry.eligible_positions if entry.eligible_positions else ((primary,) if primary else ())
        nba_team = entry.nba_team or (st.nba_team if st else "")

        if steady_state:
            if is_ir and fppg <= 0:
                continue
            players.append(
                SimPlayer(
                    name=entry.name,
                    nba_team=nba_team,
                    primary_pos=primary,
                    eligible_positions=eligible,
                    fppg=fppg,
                    is_ir=is_ir,
                    is_out=False,
                    available_from=None,
                )
            )
        else:
            if is_ir:
                if ret_date is not None and ret_date <= end_date and fppg > 0:
                    players.append(
                        SimPlayer(
                            name=entry.name,
                            nba_team=nba_team,
                            primary_pos=primary,
                            eligible_positions=eligible,
                            fppg=fppg,
                            is_ir=True,
                            is_out=False,
                            available_from=max(ret_date, start_date),
                        )
                    )
            else:
                avail: date | None = None
                hard_out_flag = False
                if is_hard_out:
                    if ret_date is not None and ret_date <= end_date:
                        avail = max(ret_date, start_date)
                    else:
                        hard_out_flag = True
                players.append(
                    SimPlayer(
                        name=entry.name,
                        nba_team=nba_team,
                        primary_pos=primary,
                        eligible_positions=eligible,
                        fppg=fppg,
                        is_ir=False,
                        is_out=hard_out_flag,
                        available_from=avail,
                    )
                )

    if steady_state:
        if cap > 0 and len(players) > cap:
            # Keep protected players first, then highest FP/G up to legal cap
            protected = [p for p in players if normalize_player_name(p.name) in protected_keys]
            others = [p for p in players if normalize_player_name(p.name) not in protected_keys]
            others.sort(key=lambda p: p.fppg, reverse=True)
            keep_n = max(0, cap - len(protected))
            dropped = others[keep_n:]
            players = protected + others[:keep_n]
            for d in dropped:
                auto_drops.append(f"{d.name} ({d.fppg:.1f})")
    else:
        # Enforce legal non-IR roster cap whenever IR players activate inside the window
        returning_ir = sorted(
            [p for p in players if p.is_ir and p.available_from is not None],
            key=lambda p: (p.available_from or start_date, -p.fppg),
        )
        for ir_p in returning_ir:
            ret_dt = ir_p.available_from or start_date
            rostered_on_ret = [p for p in players if p.is_rostered_non_ir_on(ret_dt)]
            if len(rostered_on_ret) <= cap:
                continue
            drop_pool = [
                p for p in rostered_on_ret if not p.is_ir and p.dropped_on is None and normalize_player_name(p.name) not in protected_keys
            ]
            if not drop_pool:
                drop_pool = [p for p in rostered_on_ret if not p.is_ir and p.dropped_on is None]
            if not drop_pool:
                continue
            drop_pool.sort(key=lambda p: (p.is_out, -p.fppg), reverse=True)
            victim = drop_pool[0]
            idx = next(i for i, p in enumerate(players) if p.name == victim.name)
            players[idx] = SimPlayer(
                name=victim.name,
                nba_team=victim.nba_team,
                primary_pos=victim.primary_pos,
                eligible_positions=victim.eligible_positions,
                fppg=victim.fppg,
                median_fppg=victim.median_fppg,
                is_ir=victim.is_ir,
                is_out=victim.is_out,
                available_from=victim.available_from,
                dropped_on=ret_dt,
            )
            auto_drops.append(f"{victim.name} (on {ret_dt.isoformat()} for {ir_p.name})")

    return players, auto_drops


def _profile_to_sim_player(
    profile: TradePlayerProfile,
    *,
    fppg_source: str,
    steady_state: bool,
    start_date: date,
    end_date: date,
):
    from fantrax_nba_assistant.balance import SimPlayer

    out_statuses = {"OUT", "O", "SUSPENDED", "INJ", "IR"}
    primary = profile.positions[0] if profile.positions else ""
    eligible = profile.positions if profile.positions else ((primary,) if primary else ())
    fppg = _profile_sim_fppg(profile, fppg_source)

    if steady_state or profile.injury is None:
        return SimPlayer(
            name=profile.name,
            nba_team=profile.nba_team,
            primary_pos=primary,
            eligible_positions=eligible,
            fppg=fppg,
        )

    is_hard_out = profile.injury.status.strip().upper() in out_statuses
    ret_date = _parse_return_date(profile.injury.return_date)
    avail: date | None = None
    hard_out_flag = False
    if is_hard_out:
        if ret_date is not None and ret_date <= end_date:
            avail = max(ret_date, start_date)
        else:
            hard_out_flag = True

    return SimPlayer(
        name=profile.name,
        nba_team=profile.nba_team,
        primary_pos=primary,
        eligible_positions=eligible,
        fppg=fppg,
        is_out=hard_out_flag,
        available_from=avail,
    )


def _simulate_one_team_trade(
    *,
    roster: TeamRoster,
    outgoing: list[TradePlayerProfile],
    incoming: list[TradePlayerProfile],
    waiver_adds_profiles: list[TradePlayerProfile],
    explicit_drops_profiles: list[TradePlayerProfile],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int],
    start_date: date,
    fppg_source: str,
    steady_state: bool,
    max_roster_size: int | None,
) -> TeamTradeSimResult:
    """Simulate before vs. after optimal daily lineups for one team in a trade."""
    from fantrax_nba_assistant.balance import simulate_schedule

    days = len(daily_playing_teams)
    weeks = max(days / 7.0, 1e-6)
    end_date = start_date + timedelta(days=max(days - 1, 0))

    non_ir_count = sum(1 for e in roster.entries if e.roster_status != RosterStatus.INJURED_RESERVE)
    cap = max_roster_size if (max_roster_size is not None and non_ir_count >= max_roster_size - 2) else non_ir_count

    out_keys = {normalize_player_name(p.name) for p in outgoing}
    in_keys = {normalize_player_name(p.name) for p in incoming}

    base_players, base_auto_drops = _build_trade_sim_roster(
        roster=roster,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries_by_name,
        start_date=start_date,
        end_date=end_date,
        fppg_source=fppg_source,
        steady_state=steady_state,
        cap=cap,
        protected_keys=out_keys,
    )
    b_cap, b_str, b_pp, b_emp = simulate_schedule(base_players, daily_playing_teams, active_limits, start_date=start_date)

    # Construct post-trade roster
    post_players = [p for p in base_players if normalize_player_name(p.name) not in out_keys]
    in_sim_players = [
        _profile_to_sim_player(p, fppg_source=fppg_source, steady_state=steady_state, start_date=start_date, end_date=end_date)
        for p in incoming
    ]
    post_players.extend(in_sim_players)

    waiver_add_names: list[str] = []
    trade_drop_names: list[str] = list(base_auto_drops)
    slot_diff = len(outgoing) - len(incoming)

    if slot_diff > 0 and waiver_adds_profiles:
        for wp in waiver_adds_profiles[:slot_diff]:
            post_players.append(
                _profile_to_sim_player(wp, fppg_source=fppg_source, steady_state=steady_state, start_date=start_date, end_date=end_date)
            )
            waiver_add_names.append(wp.name)
    elif slot_diff < 0:
        need_drops = abs(slot_diff)
        dropped_keys: set[str] = set()
        for dp in explicit_drops_profiles:
            if len(dropped_keys) >= need_drops:
                break
            dk = normalize_player_name(dp.name)
            if dk not in in_keys and any(normalize_player_name(p.name) == dk for p in post_players):
                post_players = [p for p in post_players if normalize_player_name(p.name) != dk]
                dropped_keys.add(dk)
                trade_drop_names.append(f"{dp.name} (trade drop)")
        while len(dropped_keys) < need_drops:
            rem = [p for p in post_players if normalize_player_name(p.name) not in in_keys and not p.is_ir]
            if not rem:
                break
            rem.sort(key=lambda p: (p.is_out, -p.fppg), reverse=True)
            victim = rem[0]
            post_players = [p for p in post_players if p.name != victim.name]
            dropped_keys.add(normalize_player_name(victim.name))
            trade_drop_names.append(f"{victim.name} (trade drop)")

    n_cap, n_str, n_pp, n_emp = simulate_schedule(post_players, daily_playing_teams, active_limits, start_date=start_date)

    # Track starts/scheduled for every outgoing and incoming (+waiver add) player
    out_starts: list[tuple[str, int, int]] = []
    for p in outgoing:
        match_name = next((k for k in b_pp if normalize_player_name(k) == normalize_player_name(p.name)), p.name)
        m = b_pp.get(match_name, {"starts": 0.0, "sched": 0.0})
        out_starts.append((p.name, int(m["starts"]), int(m["sched"])))

    in_starts: list[tuple[str, int, int]] = []
    for p in list(incoming) + list(waiver_adds_profiles[: max(0, slot_diff)]):
        match_name = next((k for k in n_pp if normalize_player_name(k) == normalize_player_name(p.name)), p.name)
        m = n_pp.get(match_name, {"starts": 0.0, "sched": 0.0})
        in_starts.append((p.name, int(m["starts"]), int(m["sched"])))

    # Active positional counts (for steady-state, exact 15-man counts; for near-term, non-dropped counts at end of window)
    if steady_state:
        counts_before = _count_sim_positions(base_players)
        counts_after = _count_sim_positions(post_players)
    else:
        counts_before = _count_sim_positions([p for p in base_players if p.is_rostered_non_ir_on(end_date)])
        counts_after = _count_sim_positions([p for p in post_players if p.is_rostered_non_ir_on(end_date)])

    return TeamTradeSimResult(
        team_name=roster.team_name,
        before_fp_week=round(b_cap / weeks, 1),
        after_fp_week=round(n_cap / weeks, 1),
        net_fp_week=round((n_cap - b_cap) / weeks, 1),
        before_benched_fp_week=round(b_str / weeks, 1),
        after_benched_fp_week=round(n_str / weeks, 1),
        empty_slots_before=b_emp,
        empty_slots_after=n_emp,
        outgoing_starts=out_starts,
        incoming_starts=in_starts,
        roster_counts_before=counts_before,
        roster_counts_after=counts_after,
        auto_drops=trade_drop_names,
        waiver_adds=waiver_add_names,
    )


def _contextual_verdict_from_net(weighted_net_fp_week: float) -> str:
    if weighted_net_fp_week >= 20.0:
        return "STRONG ACCEPT"
    if weighted_net_fp_week >= 7.0:
        return "LEAN ACCEPT"
    if weighted_net_fp_week > -7.0:
        return "FAIR / TOSS-UP"
    if weighted_net_fp_week > -20.0:
        return "LEAN DECLINE"
    return "DECLINE"


def _run_trade_context_simulations(
    *,
    my_roster: TeamRoster,
    partner_roster: TeamRoster | None,
    give_players: list[TradePlayerProfile],
    get_players: list[TradePlayerProfile],
    waiver_pickups: list[TradePlayerProfile],
    drop_candidates: list[TradePlayerProfile],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]],
    player_positions_by_name: dict[str, tuple[str, ...]] | None,
    daily_playing_teams: list[set[str]],
    active_limits: dict[str, int],
    near_term_days: int,
    max_roster_size: int | None,
    fppg_source: str,
    start_date: date,
) -> tuple[list[TradeContextSimulation], str]:
    """Run near-term (return-date timeline) and steady-state (healthy full roster) simulations."""
    if not daily_playing_teams:
        return [], ""

    slot_diff = len(give_players) - len(get_players)
    partner_waiver_adds: list[TradePlayerProfile] = []
    if partner_roster is not None and slot_diff < 0:
        partner_waiver_adds = find_best_waiver_pickups(
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            player_positions_by_name=player_positions_by_name,
            limit=abs(slot_diff),
        )

    nt_days = min(max(1, near_term_days), len(daily_playing_teams))
    nt_schedule = daily_playing_teams[:nt_days]

    sims: list[TradeContextSimulation] = []

    # Scenario 1: Near-term return-date timeline
    my_nt = _simulate_one_team_trade(
        roster=my_roster,
        outgoing=give_players,
        incoming=get_players,
        waiver_adds_profiles=waiver_pickups if slot_diff > 0 else [],
        explicit_drops_profiles=drop_candidates if slot_diff < 0 else [],
        stats_by_name=stats_by_name,
        injuries_by_name=injuries_by_name,
        daily_playing_teams=nt_schedule,
        active_limits=active_limits,
        start_date=start_date,
        fppg_source=fppg_source,
        steady_state=False,
        max_roster_size=max_roster_size,
    )
    opp_nt = (
        _simulate_one_team_trade(
            roster=partner_roster,
            outgoing=get_players,
            incoming=give_players,
            waiver_adds_profiles=partner_waiver_adds if slot_diff < 0 else [],
            explicit_drops_profiles=[],
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            daily_playing_teams=nt_schedule,
            active_limits=active_limits,
            start_date=start_date,
            fppg_source=fppg_source,
            steady_state=False,
            max_roster_size=max_roster_size,
        )
        if partner_roster is not None
        else None
    )
    sims.append(
        TradeContextSimulation(
            label=f"NEAR-TERM TIMELINE (next {nt_days}d, current injuries + return dates)",
            days_simulated=nt_days,
            fppg_source=fppg_source,
            my_team=my_nt,
            partner_team=opp_nt,
        )
    )

    # Scenario 2: Steady-state healthy full roster (removes short-term injury noise)
    ss_days = len(daily_playing_teams)
    my_ss = _simulate_one_team_trade(
        roster=my_roster,
        outgoing=give_players,
        incoming=get_players,
        waiver_adds_profiles=waiver_pickups if slot_diff > 0 else [],
        explicit_drops_profiles=drop_candidates if slot_diff < 0 else [],
        stats_by_name=stats_by_name,
        injuries_by_name=injuries_by_name,
        daily_playing_teams=daily_playing_teams,
        active_limits=active_limits,
        start_date=start_date,
        fppg_source=fppg_source,
        steady_state=True,
        max_roster_size=max_roster_size,
    )
    opp_ss = (
        _simulate_one_team_trade(
            roster=partner_roster,
            outgoing=get_players,
            incoming=give_players,
            waiver_adds_profiles=partner_waiver_adds if slot_diff < 0 else [],
            explicit_drops_profiles=[],
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            daily_playing_teams=daily_playing_teams,
            active_limits=active_limits,
            start_date=start_date,
            fppg_source=fppg_source,
            steady_state=True,
            max_roster_size=max_roster_size,
        )
        if partner_roster is not None
        else None
    )
    sims.append(
        TradeContextSimulation(
            label=f"STEADY-STATE HEALTHY (next {ss_days}d, full active rosters)",
            days_simulated=ss_days,
            fppg_source=fppg_source,
            my_team=my_ss,
            partner_team=opp_ss,
        )
    )

    weighted_net = 0.4 * my_nt.net_fp_week + 0.6 * my_ss.net_fp_week
    return sims, _contextual_verdict_from_net(weighted_net)


def _build_trade_reasons(
    *,
    give_players: list[TradePlayerProfile],
    get_players: list[TradePlayerProfile],
    season_delta: float,
    recent_delta: float,
    adjusted_season_delta: float,
    adjusted_recent_delta: float,
    slot_diff: int,
    rep_fppg: float,
    waiver_pickups: list[TradePlayerProfile],
    drop_candidates: list[TradePlayerProfile],
    best_player_name: str,
    best_player_side: str,
    pos_before: dict[str, int],
    pos_after: dict[str, int],
    pos_limits: dict[str, int],
) -> list[str]:
    reasons: list[str] = []

    if slot_diff == 0:
        reasons.append(f"Raw FP/G delta: {season_delta:+.2f} season | {recent_delta:+.2f} last 14g.")
    elif slot_diff > 0:
        if len(waiver_pickups) >= slot_diff:
            picked = " + ".join(p.name for p in waiver_pickups[:slot_diff])
            slot_note = f"+waiver pickup {picked}"
        else:
            slot_note = f"+{slot_diff} open slot(s) @ {rep_fppg:.1f} repl."
        reasons.append(
            f"Adjusted FP/G delta ({slot_note}): "
            f"{adjusted_season_delta:+.2f} season | {adjusted_recent_delta:+.2f} last 14g "
            f"(raw {season_delta:+.2f} / {recent_delta:+.2f})."
        )
    else:
        if len(drop_candidates) >= abs(slot_diff):
            dropped = " + ".join(p.name for p in drop_candidates[: abs(slot_diff)])
            slot_note = f"after dropping {dropped}"
        else:
            slot_note = f"{slot_diff} slot(s) @ {rep_fppg:.1f} drop cost"
        reasons.append(
            f"Adjusted FP/G delta ({slot_note}): "
            f"{adjusted_season_delta:+.2f} season | {adjusted_recent_delta:+.2f} last 14g "
            f"(raw {season_delta:+.2f} / {recent_delta:+.2f})."
        )

    if best_player_side == "GET":
        reasons.append(f"You acquire the best player in the deal ({best_player_name}).")
    else:
        reasons.append(f"You give up the best player in the deal ({best_player_name}).")

    volatile_in = [p for p in get_players if p.cv_fpts_pct >= 50.0]
    for p in volatile_in:
        reasons.append(f"Volatility risk on {p.name}: {p.cv_fpts_pct:.1f}% CV with a {p.p10_fpts:.1f} P10 floor.")

    for p in get_players:
        if p.injury is not None:
            reasons.append(f"Injury watch on incoming {p.name}: {p.injury.status}.")

    if pos_before and pos_after:
        pos_context = ""
        if slot_diff > 0 and len(waiver_pickups) >= slot_diff:
            added_lbl = " + ".join(p.name for p in waiver_pickups[:slot_diff])
            pos_context = f" (incl. +{added_lbl})"
        elif slot_diff < 0 and len(drop_candidates) >= abs(slot_diff):
            dropped_lbl = " + ".join(p.name for p in drop_candidates[: abs(slot_diff)])
            pos_context = f" (after dropping {dropped_lbl})"

        changes = []
        for pos in sorted(set(pos_before) | set(pos_after)):
            b_cnt = pos_before.get(pos, 0)
            a_cnt = pos_after.get(pos, 0)
            if b_cnt != a_cnt:
                limit_str = f"/{pos_limits[pos]} active" if pos in pos_limits else ""
                changes.append(f"{pos}: {b_cnt}->{a_cnt}{limit_str}")
        if changes:
            reasons.append(f"Non-IR positional depth shift{pos_context}: {', '.join(changes)}.")
        elif pos_context:
            reasons.append(f"Non-IR positional depth unchanged{pos_context}.")

    return reasons


def suggest_counters(
    *,
    give_players: list[TradePlayerProfile],
    get_players: list[TradePlayerProfile],
    partner_roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]],
    replacement_fppg: float,
    current_blended_delta: float = 0.0,
    player_positions_by_name: dict[str, tuple[str, ...]] | None = None,
    max_suggestions: int = 3,
) -> list[CounterOfferSuggestion]:
    """Scan the trade partner's roster for realistic counters that strictly improve your side."""
    partner_profiles: list[TradePlayerProfile] = []
    for entry in partner_roster.entries:
        if entry.roster_status == RosterStatus.INJURED_RESERVE:
            continue
        prof = build_player_profile(
            normalize_player_name(entry.name),
            stats_by_name,
            injuries_by_name,
            roster_lookup,
            player_positions_by_name,
        )
        if prof.season_fppg > 0:
            partner_profiles.append(prof)

    give_season = sum(p.season_fppg for p in give_players)
    give_recent = sum(p.recent_fppg for p in give_players)
    give_names = tuple(p.name for p in give_players)

    # Never suggest a counter worse than the current proposal or worse than break-even
    min_acceptable = max(0.0, current_blended_delta + 1.0)
    max_realistic = max(10.0, current_blended_delta + 8.0)

    candidates: list[tuple[float, CounterOfferSuggestion]] = []
    seen_sets: set[frozenset[str]] = {frozenset(p.name for p in get_players)}

    # Strategy A: Keep the strongest incoming player, swap out the weakest incoming player for a better partner asset
    if len(get_players) >= 2:
        anchor = max(get_players, key=lambda p: p.blended_fppg)
        slot_diff = len(give_players) - 2
        for alt in partner_profiles:
            if alt.name == anchor.name:
                continue
            combo = frozenset({anchor.name, alt.name})
            if combo in seen_sets:
                continue
            seen_sets.add(combo)

            s_delta = round((anchor.season_fppg + alt.season_fppg) - give_season, 2)
            r_delta = round((anchor.recent_fppg + alt.recent_fppg) - give_recent, 2)
            adj_s = s_delta + slot_diff * replacement_fppg
            adj_r = r_delta + slot_diff * replacement_fppg
            blended = round(0.5 * adj_s + 0.5 * adj_r, 2)
            if min_acceptable <= blended <= max_realistic:
                score = abs(blended - 3.0)
                candidates.append(
                    (
                        score,
                        CounterOfferSuggestion(
                            give_names=give_names,
                            get_names=(anchor.name, alt.name),
                            season_delta=s_delta,
                            recent_delta=r_delta,
                            adjusted_delta=blended,
                            summary=(
                                f"Upgrade weakest piece to {alt.name} "
                                f"({alt.season_fppg:.1f} season / {alt.recent_fppg:.1f} L14, "
                                f"pos {'/'.join(alt.positions) or '?'})"
                            ),
                        ),
                    )
                )

    # Strategy B: 2-for-1 consolidation for a single star on the partner's roster
    if len(give_players) == 2:
        for star in partner_profiles:
            combo = frozenset({star.name})
            if combo in seen_sets:
                continue
            seen_sets.add(combo)
            s_delta = round(star.season_fppg - give_season, 2)
            r_delta = round(star.recent_fppg - give_recent, 2)
            adj_s = round(s_delta + replacement_fppg, 2)
            adj_r = round(r_delta + replacement_fppg, 2)
            blended_adj = round(0.5 * adj_s + 0.5 * adj_r, 2)
            if min_acceptable <= blended_adj <= max_realistic and star.blended_fppg >= max(p.blended_fppg for p in give_players) - 1.0:
                score = abs(blended_adj - 3.0)
                candidates.append(
                    (
                        score,
                        CounterOfferSuggestion(
                            give_names=give_names,
                            get_names=(star.name,),
                            season_delta=s_delta,
                            recent_delta=r_delta,
                            adjusted_delta=blended_adj,
                            summary=(
                                f"2-for-1 consolidation for {star.name} "
                                f"({star.season_fppg:.1f} season / {star.recent_fppg:.1f} L14, "
                                f"adj {blended_adj:+.1f} w/ {replacement_fppg:.1f} repl.)"
                            ),
                        ),
                    )
                )

    candidates.sort(key=lambda item: item[0])
    return [item[1] for item in candidates[:max_suggestions]]


def format_trade_report(assessment: TradeAssessment) -> str:
    """Format a clean, readable trade analysis table, waiver pickups/drops, and verdict."""
    partner_hdr = f" with {assessment.partner_team_name}" if assessment.partner_team_name else ""
    slot_diff = len(assessment.give_players) - len(assessment.get_players)

    header = (
        f"{'Side':<5} {'Player':<22} {'Pos':<4} {'GP':>3} {'Seas':>6} {'Med':>6} {'L14':>6} "
        f"{'FP/M':>6} {'P10':>5} {'P90':>5} {'CV%':>5}  Injury"
    )
    verdict_line = f"Trade Assessment{partner_hdr}: {assessment.verdict}"
    if assessment.contextual_verdict:
        verdict_line = (
            f"Trade Assessment{partner_hdr}: {assessment.verdict} (Stats) | " f"{assessment.contextual_verdict} (Roster & Schedule Context)"
        )

    lines = [
        verdict_line,
        "",
        header,
        "-" * 95,
    ]

    for side_lbl, group in [("GIVE", assessment.give_players), ("GET", assessment.get_players)]:
        for p in group:
            pos_str = "/".join(p.positions)[:4] if p.positions else "-"
            inj_str = p.injury.status if p.injury else "-"
            lines.append(
                f"{side_lbl:<5} {p.name[:22]:<22} {pos_str:<4} {p.season_gp:>3} "
                f"{p.season_fppg:>6.2f} {p.season_median_fpts:>6.2f} {p.recent_fppg:>6.2f} {p.mean_fpm:>6.3f} "
                f"{p.p10_fpts:>5.1f} {p.p90_fpts:>5.1f} {p.cv_fpts_pct:>5.1f}  {inj_str}"
            )
        if side_lbl == "GIVE":
            lines.append(
                f"{'':<5} {'TOTAL GIVE':<22} {'':<4} {'':>3} "
                f"{assessment.give_season_total:>6.2f} {assessment.give_median_total:>6.2f} {assessment.give_recent_total:>6.2f}"
            )
            lines.append("-" * 95)
        else:
            # Show the top waiver pickup(s) inline right under GET for uneven consolidation trades
            if slot_diff > 0 and len(assessment.waiver_pickups) >= slot_diff:
                for pickup in assessment.waiver_pickups[:slot_diff]:
                    pos_str = "/".join(pickup.positions)[:4] if pickup.positions else "-"
                    inj_str = pickup.injury.status if pickup.injury else "-"
                    lines.append(
                        f"{'+ADD':<5} {pickup.name[:22]:<22} {pos_str:<4} {pickup.season_gp:>3} "
                        f"{pickup.season_fppg:>6.2f} {pickup.season_median_fpts:>6.2f} {pickup.recent_fppg:>6.2f} "
                        f"{pickup.mean_fpm:>6.3f} {pickup.p10_fpts:>5.1f} {pickup.p90_fpts:>5.1f} {pickup.cv_fpts_pct:>5.1f}  {inj_str}"
                    )
            lines.append(
                f"{'':<5} {'TOTAL GET':<22} {'':<4} {'':>3} "
                f"{assessment.get_season_total:>6.2f} {assessment.get_median_total:>6.2f} {assessment.get_recent_total:>6.2f}"
            )

    lines.append("=" * 95)
    lines.append(
        f"NET DELTA (Raw):      {assessment.season_delta:+.2f} Season FP/G | "
        f"{assessment.median_delta:+.2f} Med(P50) | {assessment.recent_delta:+.2f} L14 FP/G"
    )
    if slot_diff != 0:
        if slot_diff > 0 and len(assessment.waiver_pickups) >= slot_diff:
            label = f"incl. {' + '.join(p.name for p in assessment.waiver_pickups[:slot_diff])}"
        elif slot_diff < 0 and len(assessment.drop_candidates) >= abs(slot_diff):
            label = f"after dropping {' + '.join(p.name for p in assessment.drop_candidates[: abs(slot_diff)])}"
        else:
            label = f"repl. {assessment.replacement_fppg:.1f} FP/G"
        lines.append(
            f"NET DELTA (Adjusted): {assessment.adjusted_season_delta:+.2f} Season FP/G | "
            f"{assessment.adjusted_median_delta:+.2f} Med(P50) | {assessment.adjusted_recent_delta:+.2f} L14 FP/G ({label})"
        )

    lines.append("")
    lines.append("KEY TAKEAWAYS:")
    for reason in assessment.reasons:
        lines.append(f"- {reason}")

    if assessment.context_simulations:
        lines.append("")
        lines.append("ROSTER & SCHEDULE CONTEXT (Optimal Daily Active-Slot Simulation):")
        for sim in assessment.context_simulations:
            lines.append(f"  [{sim.label} | {sim.fppg_source} FP/G]")
            teams_to_show = [("YOU", sim.my_team)]
            if sim.partner_team is not None:
                teams_to_show.append(("OPP", sim.partner_team))
            for role_lbl, t in teams_to_show:
                pos_b = _format_pos_split(t.roster_counts_before)
                pos_a = _format_pos_split(t.roster_counts_after)
                pos_note = f" | Depth: {pos_b} -> {pos_a}" if pos_b != pos_a else f" | Depth: {pos_a}"
                lines.append(
                    f"    {role_lbl} ({t.team_name}): {t.before_fp_week:.1f} -> {t.after_fp_week:.1f} FP/wk "
                    f"({t.net_fp_week:+.1f} FP/wk) | Benched: {t.before_benched_fp_week:.1f} -> {t.after_benched_fp_week:.1f} FP/wk"
                    f"{pos_note}"
                )
                out_str = ", ".join(f"{n} {s}/{g}" for n, s, g in t.outgoing_starts)
                in_str = ", ".join(f"{n} {s}/{g}" for n, s, g in t.incoming_starts)
                lines.append(f"      Starts (out -> in): {out_str}  ->  {in_str}")
                if t.auto_drops:
                    lines.append(f"      Cap/trade drops: {', '.join(t.auto_drops)}")
                if t.waiver_adds:
                    lines.append(f"      Waiver add(s) included: {', '.join(t.waiver_adds)}")

    if slot_diff > 0 and assessment.waiver_pickups:
        lines.append("")
        lines.append(f"TOP WAIVER PICKUPS TO EVEN OUT TRADE ({slot_diff} open slot{'s' if slot_diff > 1 else ''}):")
        for idx, p in enumerate(assessment.waiver_pickups, start=1):
            pos_str = "/".join(p.positions) if p.positions else "-"
            inj_note = f" [{p.injury.status}]" if p.injury else ""
            lines.append(
                f"  {idx}. {p.name} ({p.nba_team}, {pos_str}) - "
                f"{p.season_fppg:.1f} Seas / {p.season_median_fpts:.1f} Med / {p.recent_fppg:.1f} L14 | "
                f"{p.mean_fpm:.2f} FP/M | P10 {p.p10_fpts:.1f} | {p.season_gp}g{inj_note}"
            )

    if slot_diff < 0 and assessment.drop_candidates:
        n_drops = abs(slot_diff)
        lines.append("")
        lines.append(f"SUGGESTED DROP CANDIDATES ({n_drops} slot{'s' if n_drops > 1 else ''} needed):")
        for idx, p in enumerate(assessment.drop_candidates, start=1):
            pos_str = "/".join(p.positions) if p.positions else "-"
            lines.append(
                f"  {idx}. {p.name} ({p.nba_team}, {pos_str}) - "
                f"{p.season_fppg:.1f} Seas / {p.season_median_fpts:.1f} Med / {p.recent_fppg:.1f} L14"
            )

    if assessment.counters:
        lines.append("")
        lines.append(f"SUGGESTED COUNTERS ({assessment.partner_team_name}):")
        for counter in assessment.counters:
            give_str = " + ".join(counter.give_names)
            get_str = " + ".join(counter.get_names)
            adj_str = f" | Adj {counter.adjusted_delta:+.1f}" if len(counter.give_names) != len(counter.get_names) else ""
            lines.append(
                f"- Give ({give_str}) for ({get_str}) -> "
                f"Seas {counter.season_delta:+.1f} | L14 {counter.recent_delta:+.1f}{adj_str} | {counter.summary}"
            )

    return "\n".join(lines)
