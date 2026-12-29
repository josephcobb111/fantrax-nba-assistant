"""Fantasy basketball trade assessor and counter-offer finder."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    counters: list[CounterOfferSuggestion] = field(default_factory=list)


def resolve_player_name(
    query: str,
    stats_by_name: dict[str, PlayerStats],
    rosters: dict[str, TeamRoster] | None = None,
) -> str:
    """Match an exact or partial player name (e.g. 'Harden' -> 'james harden')."""
    needle = normalize_player_name(query)
    if not needle:
        raise ValueError("Player name cannot be empty.")

    if needle in stats_by_name:
        return needle

    # Build a lookup of all known normalized names across stats and league rosters
    candidates: dict[str, str] = {k: v.player_name for k, v in stats_by_name.items()}
    for roster in (rosters or {}).values():
        for entry in roster.entries:
            key = normalize_player_name(entry.name)
            candidates.setdefault(key, entry.name)

    if needle in candidates:
        return needle

    # Prefer exact last-name matches before general substring matches
    last_name_matches = [k for k in candidates if k.split() and k.split()[-1] == needle]
    if len(last_name_matches) == 1:
        return last_name_matches[0]

    sub_matches = [k for k in candidates if needle in k]
    if len(sub_matches) == 1:
        return sub_matches[0]
    if len(sub_matches) > 1:
        # Prefer players actually rostered in the league if substring is ambiguous
        rostered_keys = {normalize_player_name(e.name) for r in (rosters or {}).values() for e in r.entries}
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
    positions = entry.eligible_positions if (entry and entry.eligible_positions) else ()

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
        injury=injury,
        owner_team_id=owner.team_id if owner else "",
        owner_team_name=owner.team_name if owner else "",
    )


def estimate_replacement_fppg(
    my_roster: TeamRoster | None,
    stats_by_name: dict[str, PlayerStats],
    fallback: float = 26.0,
) -> float:
    """Estimate waiver/end-of-bench replacement FP/G for evaluating uneven (e.g. 2-for-1) trades."""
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
    # Average of bottom 2 non-IR players on your roster approximates drop/streaming value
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
    replacement_fppg: float | None = None,
    include_counters: bool = False,
) -> TradeAssessment:
    """Evaluate a proposed fantasy basketball trade across value, trend, floor, injury, and roster fit."""
    if not give_queries or not get_queries:
        raise ValueError("Both --give and --get must contain at least one player.")

    roster_lookup: dict[str, tuple[RosterEntry, TeamRoster]] = {}
    for roster in (rosters or {}).values():
        for entry in roster.entries:
            roster_lookup[normalize_player_name(entry.name)] = (entry, roster)

    give_keys = [resolve_player_name(q, stats_by_name, rosters) for q in give_queries]
    get_keys = [resolve_player_name(q, stats_by_name, rosters) for q in get_queries]

    give_players = [build_player_profile(k, stats_by_name, injuries_by_name, roster_lookup) for k in give_keys]
    get_players = [build_player_profile(k, stats_by_name, injuries_by_name, roster_lookup) for k in get_keys]

    give_season = round(sum(p.season_fppg for p in give_players), 2)
    get_season = round(sum(p.season_fppg for p in get_players), 2)
    season_delta = round(get_season - give_season, 2)

    give_recent = round(sum(p.recent_fppg for p in give_players), 2)
    get_recent = round(sum(p.recent_fppg for p in get_players), 2)
    recent_delta = round(get_recent - give_recent, 2)

    my_roster = (rosters or {}).get(my_team_id) if my_team_id else None
    rep_fppg = round(replacement_fppg, 2) if replacement_fppg is not None else estimate_replacement_fppg(my_roster, stats_by_name)

    # Uneven trade adjustment: opening N slots adds N * replacement_fppg to the receiving side
    slot_diff = len(give_players) - len(get_players)
    adjusted_season_delta = round(season_delta + slot_diff * rep_fppg, 2)
    adjusted_recent_delta = round(recent_delta + slot_diff * rep_fppg, 2)

    # Best player in the deal
    best_give = max(give_players, key=lambda p: p.blended_fppg)
    best_get = max(get_players, key=lambda p: p.blended_fppg)
    if best_get.blended_fppg > best_give.blended_fppg:
        best_player_name = best_get.name
        best_player_side = "GET"
    else:
        best_player_name = best_give.name
        best_player_side = "GIVE"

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

    counters: list[CounterOfferSuggestion] = []
    if include_counters and partner_roster is not None:
        counters = suggest_counters(
            give_players=give_players,
            get_players=get_players,
            partner_roster=partner_roster,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            roster_lookup=roster_lookup,
            replacement_fppg=rep_fppg,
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
        counters=counters,
    )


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
    best_player_name: str,
    best_player_side: str,
    pos_before: dict[str, int],
    pos_after: dict[str, int],
    pos_limits: dict[str, int],
) -> list[str]:
    reasons: list[str] = []

    if slot_diff == 0:
        reasons.append(f"Raw FP/G delta: {season_delta:+.2f} season | {recent_delta:+.2f} last 14g.")
    else:
        slot_note = f"+{slot_diff} open slot" if slot_diff > 0 else f"{slot_diff} slot(s) (requires drop)"
        reasons.append(
            f"Adjusted FP/G delta ({slot_note} @ {rep_fppg:.1f} repl.): "
            f"{adjusted_season_delta:+.2f} season | {adjusted_recent_delta:+.2f} last 14g "
            f"(raw {season_delta:+.2f} / {recent_delta:+.2f})."
        )

    if best_player_side == "GET":
        reasons.append(f"You acquire the best player in the deal ({best_player_name}).")
    else:
        reasons.append(f"You give up the best player in the deal ({best_player_name}).")

    # Volatility / floor warning on incoming players
    volatile_in = [p for p in get_players if p.cv_fpts_pct >= 50.0]
    for p in volatile_in:
        reasons.append(f"Volatility risk on {p.name}: {p.cv_fpts_pct:.1f}% CV with a {p.p10_fpts:.1f} P10 floor.")

    # Injury flags on incoming players
    for p in get_players:
        if p.injury is not None:
            reasons.append(f"Injury watch on incoming {p.name}: {p.injury.status}.")

    # Positional balance impact
    if pos_before and pos_after and pos_before != pos_after:
        changes = []
        for pos in sorted(set(pos_before) | set(pos_after)):
            b_cnt = pos_before.get(pos, 0)
            a_cnt = pos_after.get(pos, 0)
            if b_cnt != a_cnt:
                limit_str = f"/{pos_limits[pos]} active" if pos in pos_limits else ""
                changes.append(f"{pos}: {b_cnt}->{a_cnt}{limit_str}")
        if changes:
            reasons.append(f"Non-IR positional depth shift: {', '.join(changes)}.")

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
    max_suggestions: int = 3,
) -> list[CounterOfferSuggestion]:
    """Scan the trade partner's roster for fairer 2-for-2 or 2-for-1 counter-offers."""
    partner_profiles: list[TradePlayerProfile] = []
    for entry in partner_roster.entries:
        if entry.roster_status == RosterStatus.INJURED_RESERVE:
            continue
        prof = build_player_profile(
            normalize_player_name(entry.name),
            stats_by_name,
            injuries_by_name,
            roster_lookup,
        )
        if prof.season_fppg > 0:
            partner_profiles.append(prof)

    give_season = sum(p.season_fppg for p in give_players)
    give_recent = sum(p.recent_fppg for p in give_players)
    give_names = tuple(p.name for p in give_players)

    candidates: list[tuple[float, CounterOfferSuggestion]] = []
    seen_sets: set[frozenset[str]] = {frozenset(p.name for p in get_players)}

    # Strategy A: Keep the strongest incoming player, swap out the weakest incoming player for a better partner asset
    if len(get_players) >= 2:
        anchor = max(get_players, key=lambda p: p.blended_fppg)
        for alt in partner_profiles:
            if alt.name == anchor.name:
                continue
            combo = frozenset({anchor.name, alt.name})
            if combo in seen_sets:
                continue
            seen_sets.add(combo)

            s_delta = round((anchor.season_fppg + alt.season_fppg) - give_season, 2)
            r_delta = round((anchor.recent_fppg + alt.recent_fppg) - give_recent, 2)
            blended = 0.5 * s_delta + 0.5 * r_delta
            # Look for fair-to-favorable counters (-1.5 to +8.0 FP/G for you)
            if -1.5 <= blended <= 8.0:
                score = abs(blended - 2.0)  # Prefer slight win (+2 FP/G) that partner might accept
                candidates.append(
                    (
                        score,
                        CounterOfferSuggestion(
                            give_names=give_names,
                            get_names=(anchor.name, alt.name),
                            season_delta=s_delta,
                            recent_delta=r_delta,
                            adjusted_delta=round(blended, 2),
                            summary=(
                                f"Swap out weakest piece for {alt.name} "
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
            if -2.0 <= blended_adj <= 8.0 and star.blended_fppg >= max(p.blended_fppg for p in give_players) - 1.0:
                score = abs(blended_adj - 2.0)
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
    """Format a clean, readable trade analysis table and verdict."""
    partner_hdr = f" with {assessment.partner_team_name}" if assessment.partner_team_name else ""
    lines = [
        f"Trade Assessment{partner_hdr}: {assessment.verdict}",
        "",
        f"{'Side':<5} {'Player':<22} {'Pos':<4} {'GP':>3} {'Seas':>6} {'L14':>6} {'FP/M':>6} {'P10':>5} {'P90':>5} {'CV%':>5}  Injury",
        "-" * 88,
    ]

    for side_lbl, group in [("GIVE", assessment.give_players), ("GET", assessment.get_players)]:
        for p in group:
            pos_str = "/".join(p.positions)[:4] if p.positions else "-"
            inj_str = p.injury.status if p.injury else "-"
            lines.append(
                f"{side_lbl:<5} {p.name[:22]:<22} {pos_str:<4} {p.season_gp:>3} "
                f"{p.season_fppg:>6.2f} {p.recent_fppg:>6.2f} {p.mean_fpm:>6.3f} "
                f"{p.p10_fpts:>5.1f} {p.p90_fpts:>5.1f} {p.cv_fpts_pct:>5.1f}  {inj_str}"
            )
        if side_lbl == "GIVE":
            lines.append(
                f"{'':<5} {'TOTAL GIVE':<22} {'':<4} {'':>3} " f"{assessment.give_season_total:>6.2f} {assessment.give_recent_total:>6.2f}"
            )
            lines.append("-" * 88)
        else:
            lines.append(
                f"{'':<5} {'TOTAL GET':<22} {'':<4} {'':>3} " f"{assessment.get_season_total:>6.2f} {assessment.get_recent_total:>6.2f}"
            )

    lines.append("=" * 88)
    lines.append(f"NET DELTA (Raw):      {assessment.season_delta:+.2f} Season FP/G | {assessment.recent_delta:+.2f} L14 FP/G")
    if len(assessment.give_players) != len(assessment.get_players):
        lines.append(
            f"NET DELTA (Adjusted): {assessment.adjusted_season_delta:+.2f} Season FP/G | "
            f"{assessment.adjusted_recent_delta:+.2f} L14 FP/G (repl. {assessment.replacement_fppg:.1f} FP/G)"
        )

    lines.append("")
    lines.append("KEY TAKEAWAYS:")
    for reason in assessment.reasons:
        lines.append(f"- {reason}")

    if assessment.counters:
        lines.append("")
        lines.append(f"SUGGESTED COUNTERS ({assessment.partner_team_name}):")
        for counter in assessment.counters:
            give_str = " + ".join(counter.give_names)
            get_str = " + ".join(counter.get_names)
            lines.append(
                f"- Give ({give_str}) for ({get_str}) -> "
                f"Seas {counter.season_delta:+.1f} | L14 {counter.recent_delta:+.1f} | {counter.summary}"
            )

    return "\n".join(lines)
