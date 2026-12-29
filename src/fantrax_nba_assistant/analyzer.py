"""Points-league lineup analysis: bench upgrades, injured starters, and IR checks."""

from __future__ import annotations

from fantrax_nba_assistant.config import AnalysisConfig
from fantrax_nba_assistant.models import (
    InjuryReport,
    LineupAuditResult,
    PlayerEvaluation,
    PlayerStats,
    RosterStatus,
    ScoringValidationRow,
    SwapRecommendation,
    TeamRoster,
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

        evaluations.append(
            PlayerEvaluation(
                entry=entry,
                fppg=fppg,
                upcoming_games=upcoming_games,
                projected_points=projected_points,
                games_sample=games_sample,
                injury=injury,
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
