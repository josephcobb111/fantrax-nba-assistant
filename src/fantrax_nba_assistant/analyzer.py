"""Points-league lineup analysis: bench upgrades, injured starters, and IR checks."""

from __future__ import annotations

from fantrax_nba_assistant.config import AnalysisConfig
from fantrax_nba_assistant.models import (
    DailyLineupAudit,
    DailySwapIssue,
    InjuryReport,
    LineupAuditResult,
    PlayerEvaluation,
    PlayerStats,
    RosterEntry,
    RosterStatus,
    ScoringValidationRow,
    SwapRecommendation,
    TeamRoster,
    WeeklyLineupAuditResult,
)
from fantrax_nba_assistant.normalize import normalize_player_name

# Composite Fantrax NBA slot eligibility mapping
SLOT_ELIGIBILITY: dict[str, set[str]] = {
    "PG": {"PG"},
    "SG": {"SG"},
    "SF": {"SF"},
    "PF": {"PF"},
    "C": {"C"},
    "G": {"PG", "SG", "G"},
    "F": {"SF", "PF", "F"},
    "GF": {"PG", "SG", "SF", "PF", "G", "F"},
    "G/F": {"PG", "SG", "SF", "PF", "G", "F"},
    "FC": {"SF", "PF", "C", "F"},
    "F/C": {"SF", "PF", "C", "F"},
}

ANY_POSITION_SLOTS: set[str] = {"UTIL", "UT", "UTL", "FLX", "FLEX", "ANY", "ACTIVE", ""}


def calculate_fantasy_ppg(stats: PlayerStats, scoring: dict[str, float]) -> float:
    """Compute fantasy points per game from game-log recent_fppg or per-game box averages."""
    if stats.recent_fppg is not None:
        return stats.recent_fppg
    return (
        stats.pts * scoring.get("PTS", 0.0)
        + stats.reb * scoring.get("REB", 0.0)
        + stats.oreb * scoring.get("OREB", 0.0)
        + stats.ast * scoring.get("AST", 0.0)
        + stats.stl * scoring.get("STL", 0.0)
        + stats.blk * scoring.get("BLK", 0.0)
        + stats.tov * scoring.get("TOV", 0.0)
        + stats.fg3m * scoring.get("FG3M", 0.0)
        + stats.fgm * scoring.get("FGM", 0.0)
        + stats.fga * scoring.get("FGA", 0.0)
        + stats.ftm * scoring.get("FTM", 0.0)
        + stats.fta * scoring.get("FTA", 0.0)
    )


def can_fill_slot(eligible_positions: tuple[str, ...], target_slot: str) -> bool:
    """Check whether a player with `eligible_positions` can occupy `target_slot`."""
    slot = target_slot.strip().upper()
    if slot in ANY_POSITION_SLOTS:
        return True
    if not eligible_positions:
        # Unknown eligibility: assume possible rather than silently hiding a helpful alert
        return True
    allowed = SLOT_ELIGIBILITY.get(slot, {slot})
    player_pos = {p.strip().upper() for p in eligible_positions}
    return bool(player_pos & allowed)


def evaluate_roster(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    upcoming_games_by_team: dict[str, int],
    injuries_by_name: dict[str, InjuryReport],
    scoring: dict[str, float],
) -> list[PlayerEvaluation]:
    """Attach recent fantasy PPG, upcoming game count, and injury info to each roster entry."""
    evaluations: list[PlayerEvaluation] = []
    for entry in roster.entries:
        name_key = normalize_player_name(entry.name)
        stats = stats_by_name.get(name_key)
        injury = injuries_by_name.get(name_key)

        if stats is not None:
            fppg = round(calculate_fantasy_ppg(stats, scoring), 2)
            games_sample = stats.games_played
        elif entry.fantrax_fppg is not None:
            fppg = round(entry.fantrax_fppg, 2)
            games_sample = entry.fantrax_gp or 0
        else:
            fppg = 0.0
            games_sample = 0
        team_code = entry.nba_team or (stats.nba_team if stats else "")
        upcoming_games = upcoming_games_by_team.get(team_code, 0)

        is_out = injury is not None and injury.status.strip().upper() in {
            "OUT",
            "O",
            "SUSPENDED",
            "INJ",
        }
        effective_games = 0 if is_out else upcoming_games
        projected_points = round(fppg * effective_games, 1)

        median_fppg = None
        if stats is not None:
            median_fppg = stats.recent_median_fpts if stats.recent_median_fpts is not None else stats.season_median_fpts

        evaluations.append(
            PlayerEvaluation(
                entry=entry,
                fppg=fppg,
                upcoming_games=upcoming_games,
                projected_points=projected_points,
                games_sample=games_sample,
                injury=injury,
                median_fppg=median_fppg,
            )
        )
    return evaluations


def analyze_lineup(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    upcoming_games_by_team: dict[str, int],
    injuries_by_name: dict[str, InjuryReport],
    scoring: dict[str, float],
    analysis_config: AnalysisConfig,
) -> LineupAuditResult:
    """Scan a fantasy basketball points-league roster for bench upgrades and injury flags."""
    evaluations = evaluate_roster(
        roster=roster,
        stats_by_name=stats_by_name,
        upcoming_games_by_team=upcoming_games_by_team,
        injuries_by_name=injuries_by_name,
        scoring=scoring,
    )

    starters = [ev for ev in evaluations if ev.entry.roster_status == RosterStatus.ACTIVE]
    bench = [ev for ev in evaluations if ev.entry.roster_status == RosterStatus.RESERVE]
    ir_players = [ev for ev in evaluations if ev.entry.roster_status == RosterStatus.INJURED_RESERVE]

    # 1. Injured active starters (Out, Doubtful, Questionable, Day-To-Day)
    injured_starters = [ev for ev in starters if ev.is_out or ev.is_questionable]

    # 2. Healthy players still sitting on Injured Reserve
    healthy_on_ir = [ev for ev in ir_players if ev.injury is None]

    # 3. High scorers sitting on the bench (healthy + above FPTS/G threshold)
    high_scorers_on_bench = sorted(
        [ev for ev in bench if not ev.is_out and ev.fppg >= analysis_config.high_scorer_fppg_threshold],
        key=lambda ev: (ev.projected_points, ev.fppg),
        reverse=True,
    )

    # 4. Position-aware swap recommendations (healthy bench vs weaker/injured starters)
    swap_recommendations: list[SwapRecommendation] = []
    used_starter_ids: set[str] = set()

    healthy_bench = sorted(
        [ev for ev in bench if not ev.is_out and ev.fppg > 0],
        key=lambda ev: (ev.projected_points, ev.fppg),
        reverse=True,
    )

    for bench_ev in healthy_bench:
        best_starter: PlayerEvaluation | None = None
        best_gain = 0.0
        best_reason = ""

        for starter_ev in starters:
            if starter_ev.entry.player_id in used_starter_ids:
                continue
            if not can_fill_slot(bench_ev.entry.eligible_positions, starter_ev.entry.slot_position):
                continue

            gain = round(bench_ev.projected_points - starter_ev.projected_points, 1)
            if starter_ev.is_out and starter_ev.injury is not None and bench_ev.projected_points > 0:
                reason = (
                    f"{starter_ev.entry.name} is {starter_ev.injury.status} "
                    f"(proj +{gain:.1f} pts over next {analysis_config.schedule_window_days}d)"
                )
            elif gain >= analysis_config.min_bench_upgrade_points:
                reason = (
                    f"+{gain:.1f} projected pts over next {analysis_config.schedule_window_days}d "
                    f"({bench_ev.fppg:.1f} FP/G x {bench_ev.upcoming_games}g vs "
                    f"{starter_ev.fppg:.1f} FP/G x {starter_ev.upcoming_games}g)"
                )
            else:
                continue

            if gain > best_gain:
                best_gain = gain
                best_starter = starter_ev
                best_reason = reason

        if best_starter is not None:
            used_starter_ids.add(best_starter.entry.player_id)
            swap_recommendations.append(
                SwapRecommendation(
                    bench_player=bench_ev,
                    starter_player=best_starter,
                    projected_gain=best_gain,
                    reason=best_reason,
                )
            )

    swap_recommendations.sort(key=lambda rec: rec.projected_gain, reverse=True)

    return LineupAuditResult(
        team_name=roster.team_name,
        period=roster.period,
        schedule_window_days=analysis_config.schedule_window_days,
        swap_recommendations=swap_recommendations,
        high_scorers_on_bench=high_scorers_on_bench,
        injured_starters=injured_starters,
        healthy_on_ir=healthy_on_ir,
        evaluations=evaluations,
    )


def format_lineup_report(result: LineupAuditResult) -> str:
    """Format a concise, text-message-friendly lineup audit report."""
    period_label = f" (Period {result.period})" if result.period is not None else ""
    lines = [f"Fantrax NBA Lineup Scan: {result.team_name}{period_label}"]

    if not result.has_alerts:
        lines.append("All clear! No injured starters or higher-scoring bench swaps found.")
        return "\n".join(lines)

    if result.injured_starters:
        lines.append("")
        lines.append("INJURED STARTERS:")
        for ev in result.injured_starters:
            status = ev.injury.status if ev.injury else "Injured"
            detail = f" - {ev.injury.comment}" if (ev.injury and ev.injury.comment) else ""
            if len(detail) > 120:
                detail = detail[:117] + "..."
            lines.append(f"- {ev.entry.name} ({ev.entry.slot_position}, {ev.entry.nba_team}): {status}{detail}")

    if result.swap_recommendations:
        lines.append("")
        lines.append(f"SUGGESTED SWAPS (next {result.schedule_window_days}d):")
        for rec in result.swap_recommendations:
            lines.append(
                f"- START {rec.bench_player.entry.name} ({rec.bench_player.fppg:.1f} FP/G, "
                f"{rec.bench_player.upcoming_games}g) over {rec.starter_player.entry.name} "
                f"[{rec.starter_player.entry.slot_position}]: {rec.reason}"
            )

    if result.high_scorers_on_bench:
        already_flagged = {rec.bench_player.entry.player_id for rec in result.swap_recommendations}
        extra = [ev for ev in result.high_scorers_on_bench if ev.entry.player_id not in already_flagged]
        if extra:
            lines.append("")
            lines.append("HIGH SCORERS ON BENCH:")
            for ev in extra:
                lines.append(
                    f"- {ev.entry.name} ({ev.entry.nba_team}): "
                    f"{ev.fppg:.1f} FP/G, {ev.upcoming_games}g -> {ev.projected_points:.1f} proj pts"
                )

    if result.healthy_on_ir:
        lines.append("")
        lines.append("HEALTHY ON IR (consider activating):")
        for ev in result.healthy_on_ir:
            lines.append(f"- {ev.entry.name} ({ev.entry.nba_team}, {ev.fppg:.1f} FP/G)")

    return "\n".join(lines)


def validate_scoring(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    tolerance_fppg: float = 0.5,
) -> list[ScoringValidationRow]:
    """Dual-validate manual season FP/G calculation against Fantrax's reported FP/G."""
    rows: list[ScoringValidationRow] = []
    for entry in roster.entries:
        name_key = normalize_player_name(entry.name)
        stats = stats_by_name.get(name_key)
        manual_fppg = stats.season_fppg if stats is not None else None
        manual_gp = stats.season_games_played if stats is not None else None
        fantrax_fppg = entry.fantrax_fppg
        fantrax_gp = entry.fantrax_gp

        if fantrax_fppg is None or manual_fppg is None:
            note = "missing Fantrax FP/G" if fantrax_fppg is None else "no NBA game logs"
            rows.append(
                ScoringValidationRow(
                    player_name=entry.name,
                    nba_team=entry.nba_team,
                    fantrax_gp=fantrax_gp,
                    manual_gp=manual_gp,
                    fantrax_fppg=fantrax_fppg,
                    manual_fppg=manual_fppg,
                    diff_fppg=None,
                    within_tolerance=True,
                    note=note,
                )
            )
            continue

        diff = round(manual_fppg - fantrax_fppg, 2)
        within = abs(diff) <= tolerance_fppg
        note = ""
        if fantrax_gp is not None and manual_gp is not None and fantrax_gp != manual_gp:
            note = f"GP diff ({fantrax_gp} vs {manual_gp})"
        elif diff > 0.02:
            note = "likely TF/FF/EJ penalty"
        elif not within:
            note = "check scoring weights"

        rows.append(
            ScoringValidationRow(
                player_name=entry.name,
                nba_team=entry.nba_team,
                fantrax_gp=fantrax_gp,
                manual_gp=manual_gp,
                fantrax_fppg=round(fantrax_fppg, 2),
                manual_fppg=round(manual_fppg, 2),
                diff_fppg=diff,
                within_tolerance=within,
                note=note,
            )
        )
    return rows


def format_validation_report(
    team_name: str,
    rows: list[ScoringValidationRow],
    tolerance_fppg: float = 0.5,
) -> str:
    """Format a tabular dual-validation report comparing manual vs Fantrax FP/G."""
    lines = [
        f"Dual Scoring Validation: {team_name} (tolerance +/-{tolerance_fppg:.2f} FP/G)",
        f"{'Player':<24} {'GP(Fx/NBA)':<11} {'Fantrax':>8} {'Manual':>8} {'Diff':>7}  Status",
        "-" * 74,
    ]
    diffs: list[float] = []
    flagged = 0
    for row in rows:
        gp_str = f"{row.fantrax_gp if row.fantrax_gp is not None else '-'}/{row.manual_gp if row.manual_gp is not None else '-'}"
        fx_str = f"{row.fantrax_fppg:.2f}" if row.fantrax_fppg is not None else "n/a"
        man_str = f"{row.manual_fppg:.2f}" if row.manual_fppg is not None else "n/a"
        if row.diff_fppg is not None:
            diffs.append(abs(row.diff_fppg))
            diff_str = f"{row.diff_fppg:+.2f}"
            status = "OK" if row.within_tolerance else "CHECK"
            if not row.within_tolerance:
                flagged += 1
        else:
            diff_str = "n/a"
            status = "SKIP"
        if row.note:
            status = f"{status} ({row.note})"
        lines.append(f"{row.player_name[:24]:<24} {gp_str:<11} {fx_str:>8} {man_str:>8} {diff_str:>7}  {status}")

    if diffs:
        mae = sum(diffs) / len(diffs)
        max_err = max(diffs)
        lines.append("-" * 74)
        lines.append(
            f"Validated {len(diffs)} players | Mean abs diff: {mae:.2f} FP/G | " f"Max abs diff: {max_err:.2f} FP/G | Flagged: {flagged}"
        )
    return "\n".join(lines)


def _resolve_fppg(
    entry: RosterEntry,
    stats: PlayerStats | None,
    scoring: dict[str, float],
    fppg_source: str,
) -> tuple[float, int]:
    """Select the configured FP/G metric (recent, season, or fantrax) with clean fallbacks."""
    source = fppg_source.strip().lower()
    if source == "fantrax":
        if entry.fantrax_fppg is not None:
            return round(entry.fantrax_fppg, 2), entry.fantrax_gp or 0
        if stats is not None and stats.season_fppg is not None:
            return round(stats.season_fppg, 2), stats.season_games_played or stats.games_played
    elif source == "season":
        if stats is not None and stats.season_fppg is not None:
            return round(stats.season_fppg, 2), stats.season_games_played or stats.games_played
        if entry.fantrax_fppg is not None:
            return round(entry.fantrax_fppg, 2), entry.fantrax_gp or 0

    # Default: "recent" (last-N-games from game logs)
    if stats is not None:
        return round(calculate_fantasy_ppg(stats, scoring), 2), stats.games_played
    if entry.fantrax_fppg is not None:
        return round(entry.fantrax_fppg, 2), entry.fantrax_gp or 0
    return 0.0, 0


def _resolve_median_fppg(stats: PlayerStats | None, fppg_source: str) -> float | None:
    """Select the matching 50th-percentile (median) FP/G metric for the configured fppg_source."""
    if stats is None:
        return None
    source = fppg_source.strip().lower()
    if source in {"season", "fantrax"}:
        if stats.season_median_fpts is not None:
            return round(stats.season_median_fpts, 2)
        if stats.recent_median_fpts is not None:
            return round(stats.recent_median_fpts, 2)
        return None
    if stats.recent_median_fpts is not None:
        return round(stats.recent_median_fpts, 2)
    if stats.season_median_fpts is not None:
        return round(stats.season_median_fpts, 2)
    return None


def _resolve_injury(
    entry: RosterEntry,
    injuries_by_name: dict[str, InjuryReport],
) -> InjuryReport | None:
    """Combine ESPN injury feed with Fantrax's own roster injury icons."""
    injury = injuries_by_name.get(normalize_player_name(entry.name))
    if injury is not None:
        return injury
    if entry.fantrax_injury_status:
        return InjuryReport(
            player_name=entry.name,
            nba_team=entry.nba_team,
            status=entry.fantrax_injury_status,
            comment="Flagged injured on Fantrax",
        )
    return None


def find_valid_slot_assignment(
    players: list[PlayerEvaluation],
    slots: list[str],
) -> list[int] | None:
    """Find a valid 1-to-1 assignment mapping each slot index to a player index.

    Uses augmenting-path bipartite matching so flex/multi-position shuffles are handled cleanly.
    Returns a list `slot_to_player` where `slot_to_player[s] == p`, or None if impossible.
    """
    n_slots = len(slots)
    if len(players) != n_slots:
        return None

    slot_to_player: list[int] = [-1] * n_slots

    def _try_match(player_idx: int, visited: set[int]) -> bool:
        eligible = players[player_idx].entry.eligible_positions
        for slot_idx, slot_name in enumerate(slots):
            if slot_idx in visited:
                continue
            if not can_fill_slot(eligible, slot_name):
                continue
            visited.add(slot_idx)
            if slot_to_player[slot_idx] == -1 or _try_match(slot_to_player[slot_idx], visited):
                slot_to_player[slot_idx] = player_idx
                return True
        return False

    for p_idx in range(len(players)):
        if not _try_match(p_idx, set()):
            return None
    return slot_to_player


def _check_swap_and_moves(
    working_starters: list[tuple[str, PlayerEvaluation]],
    starter_idx: int,
    bench_ev: PlayerEvaluation,
) -> tuple[list[tuple[str, PlayerEvaluation]], tuple[str, ...]] | None:
    """Check if `bench_ev` can replace `working_starters[starter_idx]`.

    Returns `(updated_working_starters, slot_moves)` if valid, else `None`.
    Prefers a direct 1-for-1 slot swap before searching multi-slot shuffles.
    """
    target_slot, _ = working_starters[starter_idx]
    if can_fill_slot(bench_ev.entry.eligible_positions, target_slot):
        updated = list(working_starters)
        updated[starter_idx] = (target_slot, bench_ev)
        return updated, ()

    slots = [slot for slot, _ in working_starters]
    candidate_players = [ev for _, ev in working_starters]
    candidate_players[starter_idx] = bench_ev

    assignment = find_valid_slot_assignment(candidate_players, slots)
    if assignment is None:
        return None

    old_slot_by_pid = {ev.entry.player_id: slot for idx, (slot, ev) in enumerate(working_starters) if idx != starter_idx}
    updated = [(slots[s_idx], candidate_players[p_idx]) for s_idx, p_idx in enumerate(assignment)]
    moves: list[str] = []
    for new_slot, ev in updated:
        if ev.entry.player_id == bench_ev.entry.player_id:
            continue
        old_slot = old_slot_by_pid.get(ev.entry.player_id)
        if old_slot and old_slot != new_slot:
            moves.append(f"move {ev.entry.name} {old_slot}->{new_slot}")
    return updated, tuple(moves)


def analyze_daily_roster(
    roster: TeamRoster,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    scoring: dict[str, float],
    analysis_config: AnalysisConfig,
    playing_teams_today: set[str] | None = None,
) -> DailyLineupAudit:
    """Audit a single day's auto-rostered lineup for injured starters and higher-FP/G bench players."""
    evaluations: list[PlayerEvaluation] = []
    for entry in roster.entries:
        stats = stats_by_name.get(normalize_player_name(entry.name))
        injury = _resolve_injury(entry, injuries_by_name)
        fppg, sample = _resolve_fppg(entry, stats, scoring, analysis_config.fppg_source)
        median_fppg = _resolve_median_fppg(stats, analysis_config.fppg_source)

        if entry.has_game is not None:
            plays_today = entry.has_game
        elif playing_teams_today is not None:
            team_code = entry.nba_team or (stats.nba_team if stats else "")
            plays_today = team_code in playing_teams_today
        else:
            plays_today = True

        upcoming = 1 if plays_today else 0
        is_out = injury is not None and injury.status.strip().upper() in {"OUT", "O", "SUSPENDED", "INJ", "IR"}
        projected = 0.0 if (is_out or not plays_today) else fppg

        evaluations.append(
            PlayerEvaluation(
                entry=entry,
                fppg=fppg,
                upcoming_games=upcoming,
                projected_points=projected,
                games_sample=sample,
                injury=injury,
                median_fppg=median_fppg,
            )
        )

    working_starters: list[tuple[str, PlayerEvaluation]] = [
        (ev.entry.slot_position, ev) for ev in evaluations if ev.entry.roster_status == RosterStatus.ACTIVE
    ]
    remaining_bench: list[PlayerEvaluation] = sorted(
        [ev for ev in evaluations if ev.entry.roster_status == RosterStatus.RESERVE and ev.upcoming_games > 0 and not ev.is_out],
        key=lambda ev: ev.fppg,
        reverse=True,
    )
    issues: list[DailySwapIssue] = []

    # 0. Open/empty active slots that can be filled by a healthy playing bench player (no drop needed!)
    for empty_slot in roster.empty_active_slots:
        for b_idx, bench_ev in enumerate(remaining_bench):
            if bench_ev.is_questionable:
                continue
            if can_fill_slot(bench_ev.entry.eligible_positions, empty_slot):
                remaining_bench.pop(b_idx)
                working_starters.append((empty_slot, bench_ev))
                issues.append(
                    DailySwapIssue(
                        issue_type="OPEN_SLOT",
                        starter_player=None,
                        bench_player=bench_ev,
                        fppg_gain=round(bench_ev.fppg, 1),
                        reason=f"Empty [{empty_slot}] slot available for {bench_ev.entry.name}",
                        target_slot=empty_slot,
                    )
                )
                break

    # 1. Auto-roster Failure #1: Injured active starters (Out / IR / Suspended first, then Questionable / DTD)
    for idx in range(len(working_starters)):
        slot_name, starter_ev = working_starters[idx]
        if not starter_ev.is_out:
            continue
        status_label = starter_ev.injury.status if starter_ev.injury else "Out"

        chosen_bench_idx: int | None = None
        chosen_update: tuple[list[tuple[str, PlayerEvaluation]], tuple[str, ...]] | None = None
        for b_idx, bench_ev in enumerate(remaining_bench):
            if bench_ev.is_questionable:
                continue
            res = _check_swap_and_moves(working_starters, idx, bench_ev)
            if res is not None:
                chosen_bench_idx = b_idx
                chosen_update = res
                break

        if chosen_bench_idx is not None and chosen_update is not None:
            bench_ev = remaining_bench.pop(chosen_bench_idx)
            working_starters, slot_moves = chosen_update
            issues.append(
                DailySwapIssue(
                    issue_type="INJURED_STARTER",
                    starter_player=starter_ev,
                    bench_player=bench_ev,
                    fppg_gain=round(bench_ev.fppg, 1),
                    reason=f"{starter_ev.entry.name} is {status_label} in [{slot_name}]",
                    slot_moves=slot_moves,
                )
            )

    # Also warn on Questionable / Day-To-Day active starters when a healthy playing backup exists
    for idx, (slot_name, starter_ev) in enumerate(working_starters):
        if not starter_ev.is_questionable or starter_ev.upcoming_games == 0:
            continue
        status_label = starter_ev.injury.status if starter_ev.injury else "Questionable"
        backup: PlayerEvaluation | None = None
        backup_moves: tuple[str, ...] = ()
        for bench_ev in remaining_bench:
            if bench_ev.is_questionable:
                continue
            res = _check_swap_and_moves(working_starters, idx, bench_ev)
            if res is not None:
                backup = bench_ev
                backup_moves = res[1]
                break
        if backup is not None:
            issues.append(
                DailySwapIssue(
                    issue_type="INJURED_STARTER",
                    starter_player=starter_ev,
                    bench_player=backup,
                    fppg_gain=round(backup.fppg, 1),
                    reason=f"{starter_ev.entry.name} is {status_label} in [{slot_name}]",
                    slot_moves=backup_moves,
                )
            )

    # 2. Idle starters (NO game today) while a healthy bench player HAS a game today
    for idx in range(len(working_starters)):
        slot_name, starter_ev = working_starters[idx]
        if starter_ev.upcoming_games > 0 or starter_ev.is_out:
            continue
        for b_idx, bench_ev in enumerate(remaining_bench):
            if bench_ev.is_questionable:
                continue
            res = _check_swap_and_moves(working_starters, idx, bench_ev)
            if res is not None:
                remaining_bench.pop(b_idx)
                working_starters, slot_moves = res
                issues.append(
                    DailySwapIssue(
                        issue_type="IDLE_STARTER",
                        starter_player=starter_ev,
                        bench_player=bench_ev,
                        fppg_gain=round(bench_ev.fppg, 1),
                        reason=f"{starter_ev.entry.name} has no game in [{slot_name}]",
                        slot_moves=slot_moves,
                    )
                )
                break

    # 3. Auto-roster Failure #2: Lower FP/G starter active while higher FP/G bench player plays today
    while remaining_bench:
        best_choice: tuple[float, int, int, list[tuple[str, PlayerEvaluation]], tuple[str, ...]] | None = None
        for b_idx, bench_ev in enumerate(remaining_bench):
            if bench_ev.is_questionable or bench_ev.fppg <= 0:
                continue
            for s_idx, (_, starter_ev) in enumerate(working_starters):
                if starter_ev.upcoming_games == 0 or starter_ev.is_out:
                    continue
                gain = round(bench_ev.fppg - starter_ev.fppg, 1)
                if gain < analysis_config.min_daily_fppg_upgrade:
                    continue
                if best_choice is not None and gain <= best_choice[0]:
                    continue
                res = _check_swap_and_moves(working_starters, s_idx, bench_ev)
                if res is not None:
                    best_choice = (gain, b_idx, s_idx, res[0], res[1])

        if best_choice is None:
            break

        gain, b_idx, s_idx, updated_starters, slot_moves = best_choice
        bench_ev = remaining_bench.pop(b_idx)
        slot_name, starter_ev = working_starters[s_idx]
        working_starters = updated_starters
        issues.append(
            DailySwapIssue(
                issue_type="LOWER_FPPG_STARTER",
                starter_player=starter_ev,
                bench_player=bench_ev,
                fppg_gain=gain,
                reason=(
                    f"{bench_ev.entry.name} ({bench_ev.fppg:.1f} FP/G) > "
                    f"{starter_ev.entry.name} ({starter_ev.fppg:.1f} FP/G) in [{slot_name}]"
                ),
                slot_moves=slot_moves,
            )
        )

    period_label = roster.period_label or (f"Period {roster.period}" if roster.period is not None else "Today")
    return DailyLineupAudit(
        period=roster.period,
        period_label=period_label,
        issues=issues,
        evaluations=evaluations,
    )


def analyze_weekly_lineups(
    daily_rosters: list[TeamRoster],
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    scoring: dict[str, float],
    analysis_config: AnalysisConfig,
    playing_teams_by_day: list[set[str] | None] | None = None,
) -> WeeklyLineupAuditResult:
    """Audit each day in `daily_rosters` and summarize healthy players left on IR."""
    if not daily_rosters:
        return WeeklyLineupAuditResult(team_name="Unknown")

    team_name = daily_rosters[0].team_name
    day_audits: list[DailyLineupAudit] = []
    for idx, roster in enumerate(daily_rosters):
        playing_teams = playing_teams_by_day[idx] if (playing_teams_by_day and idx < len(playing_teams_by_day)) else None
        day_audits.append(
            analyze_daily_roster(
                roster=roster,
                stats_by_name=stats_by_name,
                injuries_by_name=injuries_by_name,
                scoring=scoring,
                analysis_config=analysis_config,
                playing_teams_today=playing_teams,
            )
        )

    first_evals = day_audits[0].evaluations
    healthy_on_ir = [ev for ev in first_evals if ev.entry.roster_status == RosterStatus.INJURED_RESERVE and ev.injury is None]

    return WeeklyLineupAuditResult(
        team_name=team_name,
        days=day_audits,
        healthy_on_ir=healthy_on_ir,
    )


def format_weekly_lineup_report(result: WeeklyLineupAuditResult) -> str:
    """Format a day-by-day text-message-friendly lineup audit report."""
    if result.days:
        first_lbl = result.days[0].period_label
        last_lbl = result.days[-1].period_label
        window_str = f" ({first_lbl} - {last_lbl})" if len(result.days) > 1 else f" ({first_lbl})"
    else:
        window_str = ""

    lines = [f"Fantrax NBA Lineup Scan: {result.team_name}{window_str}"]

    if not result.has_alerts:
        lines.append("All clear across every day! No injured starters, idle slots, or higher-FP/G bench swaps found.")
        return "\n".join(lines)

    def _fmt_fppg(ev: PlayerEvaluation) -> str:
        if ev.median_fppg is not None:
            return f"{ev.fppg:.1f} FP/G, med {ev.median_fppg:.1f}"
        return f"{ev.fppg:.1f} FP/G"

    clear_days: list[str] = []
    for day in result.days:
        if not day.has_alerts:
            clear_days.append(day.period_label)
            continue

        period_tag = f" (P{day.period})" if day.period is not None else ""
        lines.append("")
        lines.append(f"{day.period_label}{period_tag}:")
        for issue in day.issues:
            starter = issue.starter_player
            bench = issue.bench_player
            moves_note = f" [then {', '.join(issue.slot_moves)}]" if issue.slot_moves else ""

            if issue.issue_type == "OPEN_SLOT" and bench is not None:
                opp = f", {bench.entry.opponent}" if bench.entry.opponent else ""
                lines.append(f"- [OPEN SLOT] Start {bench.entry.name} ({_fmt_fppg(bench)}{opp}) in empty [{issue.target_slot}] slot")
            elif issue.issue_type == "INJURED_STARTER" and starter is not None:
                status = starter.injury.status if starter.injury else "Injured"
                if bench is not None:
                    opp = f", {bench.entry.opponent}" if bench.entry.opponent else ""
                    if starter.is_out:
                        lines.append(
                            f"- [INJURED] Start {bench.entry.name} ({_fmt_fppg(bench)}{opp}) "
                            f"over {starter.entry.name} [{starter.entry.slot_position}] ({status}){moves_note}"
                        )
                    else:
                        lines.append(
                            f"- [GTD/WATCH] {starter.entry.name} [{starter.entry.slot_position}] is {status}; "
                            f"backup: {bench.entry.name} ({_fmt_fppg(bench)}{opp}){moves_note}"
                        )
                else:
                    lines.append(
                        f"- [INJURED] {starter.entry.name} [{starter.entry.slot_position}] is {status} "
                        "(no healthy bench replacement playing)"
                    )
            elif issue.issue_type == "IDLE_STARTER" and starter is not None and bench is not None:
                opp = f", {bench.entry.opponent}" if bench.entry.opponent else ""
                lines.append(
                    f"- [NO GAME] Start {bench.entry.name} ({_fmt_fppg(bench)}{opp}) "
                    f"over idle {starter.entry.name} [{starter.entry.slot_position}]{moves_note}"
                )
            elif issue.issue_type == "LOWER_FPPG_STARTER" and starter is not None and bench is not None:
                b_opp = f", {bench.entry.opponent}" if bench.entry.opponent else ""
                s_opp = f", {starter.entry.opponent}" if starter.entry.opponent else ""
                lines.append(
                    f"- [FP/G +{issue.fppg_gain:.1f}] Start {bench.entry.name} ({_fmt_fppg(bench)}{b_opp}) "
                    f"over {starter.entry.name} [{starter.entry.slot_position}] "
                    f"({_fmt_fppg(starter)}{s_opp}){moves_note}"
                )

    if clear_days:
        lines.append("")
        lines.append(f"All clear on: {', '.join(clear_days)}")

    if result.healthy_on_ir:
        lines.append("")
        lines.append("HEALTHY ON IR (consider activating):")
        for ev in result.healthy_on_ir:
            lines.append(f"- {ev.entry.name} ({ev.entry.nba_team}, {_fmt_fppg(ev)})")

    return "\n".join(lines)
