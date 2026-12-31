"""Command-line interface for the Fantrax NBA Fantasy Basketball Assistant."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

from fantrax_nba_assistant.analyzer import analyze_weekly_lineups, format_validation_report, format_weekly_lineup_report, validate_scoring
from fantrax_nba_assistant.balance import analyze_roster_balance, format_balance_report
from fantrax_nba_assistant.config import AppConfig, load_config
from fantrax_nba_assistant.fantrax import FantraxAPIError, FantraxAuthError, FantraxClient, parse_fxea_matchups, parse_fxea_scoring_periods
from fantrax_nba_assistant.injuries import InjuryClient
from fantrax_nba_assistant.nba_stats import NBAStatsClient, build_volatility_summary, score_game_logs, summarize_player_game_logs
from fantrax_nba_assistant.normalize import normalize_player_name, parse_positions
from fantrax_nba_assistant.notifier import NotificationError, build_notifier
from fantrax_nba_assistant.playoff_sim import format_playoff_sim_report, simulate_playoffs
from fantrax_nba_assistant.season_sim import MatchupPeriod, format_season_sim_report, parse_standings, simulate_remaining_season
from fantrax_nba_assistant.state import AuthAlertState, InjuryStateStore, format_injury_alert
from fantrax_nba_assistant.streaming import find_streaming_targets, format_stream_finder_report
from fantrax_nba_assistant.trade import evaluate_trade, format_trade_report
from fantrax_nba_assistant.trade_finder import find_trade_proposals, format_trade_finder_report
from fantrax_nba_assistant.waiver_hunter import format_waiver_hunter_report, hunt_waiver_targets


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fantrax-nba",
        description="Fantrax NBA Points-League Lineup Scanner & Injury Alert Assistant",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--env", type=Path, default=None, help="Path to .env file")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # doctor
    subparsers.add_parser(
        "doctor",
        help="Check Fantrax league visibility (public vs private) and list teams",
    )

    # lineup-check
    p_lineup = subparsers.add_parser(
        "lineup-check",
        help="Scan your daily lineups over the upcoming week for injured starters and higher-FP/G bench swaps",
    )
    p_lineup.add_argument("--period", type=int, default=None, help="Starting Fantrax scoring period")
    p_lineup.add_argument("--days", type=int, default=None, help="Number of upcoming days to scan (default from config.yaml)")
    p_lineup.add_argument("--dry-run", action="store_true", help="Print report to console without sending text")
    p_lineup.add_argument(
        "--always-notify",
        action="store_true",
        help="Send a notification even when no swaps or injuries are flagged",
    )

    # injury-check
    p_inj = subparsers.add_parser(
        "injury-check",
        help="Check for NBA injury status changes on your roster",
    )
    p_inj.add_argument(
        "--dry-run",
        action="store_true",
        help="Print alerts to console without sending text or saving state",
    )
    p_inj.add_argument(
        "--alert-all-first-run",
        action="store_true",
        help="On initial run, alert on all injured rostered players (not only active starters)",
    )

    # validate-scoring
    p_val = subparsers.add_parser(
        "validate-scoring",
        help="Dual-validate manual NBA game-log scoring against Fantrax reported FP/G",
    )
    p_val.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Acceptable |manual - fantrax| FP/G tolerance (default from config.yaml)",
    )

    # volatility
    p_vol = subparsers.add_parser(
        "volatility",
        help="Compute NBA fantasy points floor/ceiling/volatility summary from season game logs",
    )
    p_vol.add_argument("--min-games", type=int, default=10, help="Minimum games played (default: 10)")
    p_vol.add_argument("--top", type=int, default=25, help="Number of top players to print (default: 25)")
    p_vol.add_argument("--roster-only", action="store_true", help="Filter summary to players on your Fantrax roster")
    p_vol.add_argument("--output", type=Path, default=None, help="Optional CSV output path")

    # trade-check
    p_trade = subparsers.add_parser(
        "trade-check",
        help="Evaluate a proposed trade using your league's exact scoring, volatility, injuries, and roster fit",
    )
    p_trade.add_argument("--give", required=True, help="Comma-separated players you give up (e.g. 'Harden,Harper')")
    p_trade.add_argument("--get", required=True, help="Comma-separated players you receive (e.g. 'Siakam,Herro')")
    p_trade.add_argument(
        "--counters",
        action="store_true",
        help="Suggest fairer 2-for-2 or 2-for-1 counter-offers from the trade partner's roster",
    )
    p_trade.add_argument(
        "--replacement-fppg",
        type=float,
        default=None,
        help="Override waiver/bench replacement FP/G for uneven (e.g. 2-for-1) trades",
    )
    p_trade.add_argument(
        "--days",
        type=int,
        default=28,
        help="Near-term schedule simulation window in days (default: 28; steady-state runs max(42, days))",
    )
    p_trade.add_argument(
        "--fppg-source",
        choices=["blended", "recent", "season"],
        default="blended",
        help="Player FP/G basis for schedule context simulation (default: blended)",
    )
    p_trade.add_argument(
        "--no-sim",
        action="store_true",
        help="Skip NBA schedule simulation and evaluate player stats in isolation only",
    )

    # balance-check
    p_bal = subparsers.add_parser(
        "balance-check",
        help="Simulate roster positional balance, bench overflow, marginal value, and counterfactual swaps",
    )
    p_bal.add_argument(
        "--days",
        type=int,
        default=None,
        help="Upcoming NBA schedule days to simulate (default: 28 from config.yaml)",
    )
    p_bal.add_argument(
        "--include-ir",
        action="store_true",
        help="Also activate IR players without an ESPN return date (in steady-state mode, activates all IR Day 1)",
    )
    p_bal.add_argument(
        "--steady-state",
        action="store_true",
        help="Ignore ESPN return dates and simulate a fixed roster from Day 1",
    )
    p_bal.add_argument(
        "--drop",
        default="",
        help="Comma-separated players to drop when activating IR (e.g. 'Vucevic' or 'Fears')",
    )
    p_bal.add_argument(
        "--fppg-source",
        choices=["recent", "season", "fantrax"],
        default=None,
        help="Override FP/G metric used in simulation (default from config.yaml)",
    )

    # season-sim
    p_sim = subparsers.add_parser(
        "season-sim",
        help="Simulate remaining regular-season matchups, playoff odds/standings, and roster-upgrade sensitivity",
    )
    p_sim.add_argument(
        "--fppg-source",
        choices=["blended", "recent", "season"],
        default="blended",
        help="Player projection basis: blended (50%% season + 50%% L14, default), recent, or season",
    )
    p_sim.add_argument(
        "--playoff-spots",
        type=int,
        default=6,
        help="Number of teams that make the playoffs (default: 6)",
    )
    p_sim.add_argument(
        "--close-margin",
        type=float,
        default=50.0,
        help="Margin threshold (+/- pts) to highlight close/swing matchups (default: 50.0)",
    )
    p_sim.add_argument(
        "--drop",
        default="",
        help="Comma-separated players on your team to drop when an IR player returns",
    )
    p_sim.add_argument(
        "--start-period",
        type=int,
        default=None,
        help="Optional override for first remaining scoring period to simulate",
    )
    p_sim.add_argument(
        "--model-streaming",
        action="store_true",
        help="Fold estimated weekly waiver-streaming lift (from league claim history) into projected team scores",
    )

    # playoff-sim
    p_po = subparsers.add_parser(
        "playoff-sim",
        help="Simulate the 6-team playoff bracket (Top-2 Byes, Periods 19-21) with round forecasts and title odds",
    )
    p_po.add_argument(
        "--fppg-source",
        choices=["blended", "recent", "season"],
        default="blended",
        help="Player projection basis: blended (50%% season + 50%% L14, default), recent, or season",
    )
    p_po.add_argument(
        "--seed-source",
        choices=["projected", "current"],
        default="projected",
        help="Use projected final regular-season standings (default) or current standings for Top-6 seeds",
    )
    p_po.add_argument(
        "--seeds",
        default="",
        help="Optional comma-separated 6 team names in seed order 1..6 to test a custom bracket",
    )
    p_po.add_argument(
        "--playoff-periods",
        default="",
        help="Optional comma-separated 3 playoff period numbers (default: auto-detected from Fantrax, e.g. 19,20,21)",
    )
    p_po.add_argument(
        "--drop",
        default="",
        help="Comma-separated players on your team to drop when an IR player returns",
    )
    p_po.add_argument(
        "--model-streaming",
        action="store_true",
        help="Fold estimated waiver-streaming lift (from league claim history) into projected playoff scores",
    )

    # stream-finder
    p_str = subparsers.add_parser(
        "stream-finder",
        help="Find the best available waiver streamers for your exact open active slots this matchup week",
    )
    p_str.add_argument(
        "--period",
        type=int,
        default=None,
        help="Target Fantrax matchup scoring period (default: remaining days of current period)",
    )
    p_str.add_argument(
        "--days",
        type=int,
        default=None,
        help="Override target window with next N calendar days starting today",
    )
    p_str.add_argument(
        "--drop",
        default="",
        help="Comma-separated player(s) to drop for streaming spot(s) (default: lowest-marginal players)",
    )
    p_str.add_argument(
        "--slots",
        type=int,
        default=1,
        help="Number of concurrent roster spots to use for streaming (default: 1)",
    )
    p_str.add_argument(
        "--pos",
        default="",
        help="Filter waiver candidates to a specific position (e.g. G, F, C)",
    )
    p_str.add_argument(
        "--adds",
        type=int,
        default=None,
        help="Max total waiver adds across all streaming spots (default: 2 per streaming spot)",
    )
    p_str.add_argument(
        "--max-drop-fppg",
        type=float,
        default=None,
        help="Max long-term blended FP/G allowed for auto-dropped players (default: league waiver cutline)",
    )
    p_str.add_argument(
        "--top",
        type=int,
        default=15,
        help="Number of top single-add streamers to display (default: 15)",
    )
    p_str.add_argument(
        "--fppg-source",
        choices=["recent", "season", "blended"],
        default="recent",
        help="Projection basis: recent (L14, default), season, or blended",
    )
    p_str.add_argument(
        "--include-dtd",
        action="store_true",
        help="Include Day-To-Day / Questionable free agents in candidate pool",
    )
    p_str.add_argument(
        "--claims-remaining",
        type=int,
        default=None,
        help="Override remaining weekly claims (default: auto-fetched from Fantrax for the current week)",
    )
    p_str.add_argument(
        "--reserve-claims",
        type=int,
        default=0,
        help="Reserve N additional weekly claims on top of auto-detected pending waiver transactions (default: 0)",
    )
    p_str.add_argument(
        "--ignore-pending",
        action="store_true",
        help="Do not deduct pending Fantrax waiver claims from usable streaming adds",
    )

    # waiver-hunter
    p_hunt = subparsers.add_parser(
        "waiver-hunter",
        help="Hunt the waiver wire for role surges, breakouts, teammate-injury beneficiaries, value upgrades, and injury stashes",
    )
    p_hunt.add_argument(
        "--days",
        type=int,
        default=None,
        help="Upcoming NBA schedule days to simulate net weekly gain (default: 28 from config.yaml)",
    )
    p_hunt.add_argument(
        "--drop",
        default="",
        help="Optional specific player on your roster to test dropping (default: auto-picks optimal drop)",
    )
    p_hunt.add_argument(
        "--pos",
        default="",
        help="Filter waiver targets to a specific position (e.g. G, F, C)",
    )
    p_hunt.add_argument(
        "--category",
        choices=["all", "breakout", "role", "injury", "value", "trending"],
        default="all",
        help="Focus hunt on a specific signal category (default: all)",
    )
    p_hunt.add_argument(
        "--top",
        type=int,
        default=15,
        help="Number of top waiver targets to display (default: 15)",
    )

    # trade-finder
    p_tf = subparsers.add_parser(
        "trade-finder",
        help="Discover realistic win-win 2-for-1, 1-for-1, and 2-for-2 trade proposals that boost weekly scoring",
    )
    p_tf.add_argument(
        "--type",
        dest="trade_type",
        choices=["all", "2-for-1", "1-for-1", "2-for-2"],
        default="all",
        help="Trade structure to search (default: all)",
    )
    p_tf.add_argument(
        "--team",
        default="",
        help="Optional opponent team name substring to focus trade search on one manager",
    )
    p_tf.add_argument(
        "--keep",
        default="",
        help="Comma-separated untouchable players on your roster to exclude from proposals (e.g. 'Edwards,Towns')",
    )
    p_tf.add_argument(
        "--fppg-source",
        choices=["blended", "recent", "season"],
        default="blended",
        help="Projection basis: blended (50%% season + 50%% L14, default), recent, or season",
    )
    p_tf.add_argument(
        "--days",
        type=int,
        default=None,
        help="Upcoming NBA schedule days to simulate weekly scoring impact (default: 28 from config.yaml)",
    )
    p_tf.add_argument(
        "--min-my-gain",
        type=float,
        default=5.0,
        help="Minimum projected weekly FPTS gain for your team (default: 5.0)",
    )
    p_tf.add_argument(
        "--min-opp-gain",
        type=float,
        default=-5.0,
        help="Minimum projected weekly FPTS impact for opponent to keep offers realistic (default: -5.0)",
    )
    p_tf.add_argument(
        "--top",
        type=int,
        default=12,
        help="Maximum number of proposals to display (default: 12)",
    )

    # run-all
    p_all = subparsers.add_parser(
        "run-all",
        help="Run both lineup-check and injury-check",
    )
    p_all.add_argument("--period", type=int, default=None, help="Starting Fantrax scoring period")
    p_all.add_argument("--days", type=int, default=None, help="Number of upcoming days to scan (default from config.yaml)")
    p_all.add_argument("--dry-run", action="store_true", help="Print reports without sending text")
    p_all.add_argument(
        "--always-notify",
        action="store_true",
        help="Send lineup notification even when all clear",
    )

    # test-notify
    p_test = subparsers.add_parser(
        "test-notify",
        help="Send a test iMessage/SMS to verify notification setup",
    )
    p_test.add_argument(
        "--message",
        default="Fantrax NBA Assistant test alert: notifications are working!",
        help="Custom test message body",
    )

    return parser


def _require_league_id(cfg: AppConfig) -> str:
    if not cfg.league_id or cfg.league_id == "your_league_id_here":
        raise ValueError("FANTRAX_LEAGUE_ID is not configured. Copy .env.example to .env and set your League ID.")
    return cfg.league_id


def cmd_doctor(cfg: AppConfig, fantrax: FantraxClient) -> int:
    """Verify Fantrax league access (public vs private) and print team IDs."""
    league_id = _require_league_id(cfg)
    mode_label = "developer API (fxea)" if cfg.api_key else "web API (fxpa/req)"
    print(f"Checking Fantrax access for league '{league_id}' via {mode_label}...")
    try:
        teams = fantrax.list_teams(league_id=league_id)
    except FantraxAuthError as exc:
        print(f"\n[AUTH REQUIRED] {exc}")
        print("\nNext steps:")
        if "api key" in str(exc).lower():
            print("  1. Request a free API key at https://www.fantrax.com/developer")
            print("  2. Add FANTRAX_API_KEY=<your_key> to your .env file, OR remove it to use cookie auth.")
        else:
            print("  Option A (fastest — works right now):")
            print("    1. Open your league in Chrome/Safari while logged into fantrax.com.")
            print("    2. Open DevTools -> Network tab -> click any 'req?leagueId=...' request.")
            print("    3. Copy the full 'Cookie' request header value into FANTRAX_COOKIE=... in .env.")
            print("  Option B (if you get a developer key):")
            print("    Request a key at https://www.fantrax.com/developer and set FANTRAX_API_KEY in .env.")
        return 1

    access_parts = []
    if cfg.api_key:
        access_parts.append("API key (fxea)")
    elif cfg.fantrax_cookie:
        access_parts.append("session cookie (fxpa/req)")
    else:
        access_parts.append("public web API (fxpa/req)")
    print(f"Success! League is accessible via {' + '.join(access_parts)}.\n")
    print(f"Found {len(teams)} teams:")
    for tid, tname in teams:
        print(f"  - {tname:<30} FANTRAX_TEAM_ID={tid}")
    print("\nCopy your FANTRAX_TEAM_ID (or FANTRAX_TEAM_NAME) into .env.")
    return 0


def _auth_state_for(cfg: AppConfig) -> AuthAlertState:
    """Place auth alert state alongside the configured injury state file."""
    return AuthAlertState(cfg.injury_state_path.parent / "auth_alert_state.json")


def _notify_auth_failure(cfg: AppConfig, exc: FantraxAuthError, *, dry_run: bool) -> None:
    """Send a one-time text alert when the Fantrax session/cookie expires."""
    auth_state = _auth_state_for(cfg)
    if auth_state.has_alerted():
        return
    message = (
        "Fantrax NBA Assistant Alert: Fantrax authentication failed "
        f"({exc}). Refresh FANTRAX_COOKIE (or FANTRAX_API_KEY) in .env to resume alerts."
    )
    try:
        notifier = build_notifier(cfg.notifications, dry_run=dry_run)
        notifier.send(message)
        if not dry_run:
            auth_state.mark_alerted(str(exc))
    except NotificationError as notify_exc:
        print(f"Warning: could not send auth-expiry alert: {notify_exc}", file=sys.stderr)


def cmd_lineup_check(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    period: int | None = None,
    days: int | None = None,
    dry_run: bool = False,
    always_notify: bool = False,
) -> int:
    """Run the day-by-day auto-roster lineup audit across the upcoming window."""
    league_id = _require_league_id(cfg)
    scan_days = days if days is not None else cfg.analysis.schedule_window_days
    daily_rosters = fantrax.get_multi_day_rosters(
        league_id=league_id,
        team_id=cfg.team_id,
        team_name=cfg.team_name,
        start_period=period,
        days=scan_days,
    )
    if not dry_run:
        _auth_state_for(cfg).clear()

    season = cfg.analysis.resolved_season()
    roster_players = [(e.name, e.nba_team) for r in daily_rosters for e in r.entries]
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
        roster_players=roster_players,
    )
    injuries = injuries_client.get_nba_injuries()

    # If Fantrax didn't include per-day opponent info (`has_game`), fetch ESPN schedules for each roster's EXACT date
    needs_schedule = any(e.has_game is None for r in daily_rosters for e in r.entries)
    playing_teams_by_day: list[set[str] | None] | None = None
    if needs_schedule:
        roster_dates = [r.period_date for r in daily_rosters]
        if all(d is not None for d in roster_dates):
            exact_dates = [d for d in roster_dates if d is not None]
            playing_teams_by_day = [s for s in nba_stats.get_playing_teams_for_dates(exact_dates)]
        else:
            playing_teams_by_day = [s for s in nba_stats.get_daily_playing_teams(days=len(daily_rosters))]

    result = analyze_weekly_lineups(
        daily_rosters=daily_rosters,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        scoring=cfg.scoring,
        analysis_config=cfg.analysis,
        playing_teams_by_day=playing_teams_by_day,
    )
    report = format_weekly_lineup_report(result)

    if result.has_alerts or always_notify or dry_run:
        notifier = build_notifier(cfg.notifications, dry_run=dry_run)
        notifier.send(report)
    else:
        print(report)
    return 0


def cmd_injury_check(
    cfg: AppConfig,
    fantrax: FantraxClient,
    injuries_client: InjuryClient,
    *,
    dry_run: bool = False,
    alert_all_first_run: bool = False,
) -> int:
    """Check for NBA injury status changes on the configured roster."""
    league_id = _require_league_id(cfg)
    roster = fantrax.find_team_roster(
        league_id=league_id,
        team_id=cfg.team_id,
        team_name=cfg.team_name,
    )
    if not dry_run:
        _auth_state_for(cfg).clear()
    injuries = injuries_client.get_nba_injuries()
    store = InjuryStateStore(cfg.injury_state_path)
    changes = store.detect_changes(
        roster=roster,
        injuries_by_name=injuries,
        alert_on_first_run=alert_all_first_run,
        persist=not dry_run,
    )

    if not changes:
        print(f"No new injury status changes for {roster.team_name}.")
        return 0

    message = format_injury_alert(roster.team_name, changes)
    notifier = build_notifier(cfg.notifications, dry_run=dry_run)
    notifier.send(message)
    return 0


def cmd_validate_scoring(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    *,
    tolerance: float | None = None,
) -> int:
    """Compare manual LeagueGameLog season FP/G against Fantrax's reported FP/G and official weights."""
    league_id = _require_league_id(cfg)

    # When using official fxea API, also verify config.yaml weights directly against Fantrax's scoringSystem
    if not fantrax.uses_web_api:
        official_weights = fantrax.get_league_scoring_weights(league_id)
        if official_weights:
            mismatches = [
                f"  {cat}: config={cfg.scoring.get(cat)} vs Fantrax={val}"
                for cat, val in sorted(official_weights.items())
                if cfg.scoring.get(cat) != val
            ]
            if mismatches:
                print("Official Fantrax scoring weight mismatches vs config.yaml:")
                print("\n".join(mismatches))
            else:
                print(f"Official Fantrax scoring weights match config.yaml ({len(official_weights)} categories verified)!\n")

    # Fantrax FP/G per player is exposed by /fxpa/req; use cookie client when available for FP/G dual-check
    fxpa_client = FantraxClient(cookie=cfg.fantrax_cookie) if cfg.fantrax_cookie else fantrax
    roster = fxpa_client.find_team_roster(
        league_id=league_id,
        team_id=cfg.team_id,
        team_name=cfg.team_name,
    )
    season = cfg.analysis.resolved_season()
    logs = nba_stats.get_season_game_logs(season=season)
    scored = score_game_logs(logs, cfg.scoring)
    stats_by_name = summarize_player_game_logs(scored, lookback_games=cfg.analysis.lookback_games)

    tol = tolerance if tolerance is not None else cfg.analysis.validation_tolerance_fppg
    rows = validate_scoring(roster=roster, stats_by_name=stats_by_name, tolerance_fppg=tol)
    print(format_validation_report(roster.team_name, rows, tolerance_fppg=tol))
    return 0


def cmd_volatility(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    *,
    min_games: int = 10,
    top: int = 25,
    roster_only: bool = False,
    output: Path | None = None,
) -> int:
    """Generate and display/export custom fantasy points volatility analytics."""
    season = cfg.analysis.resolved_season()
    logs = nba_stats.get_season_game_logs(season=season)
    scored = score_game_logs(logs, cfg.scoring)
    summary = build_volatility_summary(scored, min_games=1 if roster_only else min_games)

    if roster_only:
        league_id = _require_league_id(cfg)
        roster = fantrax.find_team_roster(
            league_id=league_id,
            team_id=cfg.team_id,
            team_name=cfg.team_name,
        )
        roster_keys = {normalize_player_name(e.name) for e in roster.entries}
        mask = summary.index.map(lambda n: normalize_player_name(str(n)) in roster_keys)
        summary = summary[mask]

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output)
        print(f"Saved volatility summary ({len(summary)} players) to {output}")

    print(summary.head(top).to_string())
    return 0


def cmd_trade_check(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    give: str,
    get: str,
    include_counters: bool = False,
    replacement_fppg: float | None = None,
    days: int = 28,
    fppg_source: str = "blended",
    no_sim: bool = False,
) -> int:
    """Evaluate a proposed fantasy basketball trade in isolation (stats) and context (rosters + schedule)."""
    give_list = [p.strip() for p in give.split(",") if p.strip()]
    get_list = [p.strip() for p in get.split(",") if p.strip()]

    season = cfg.analysis.resolved_season()
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
    )
    injuries = injuries_client.get_nba_injuries()

    rosters = None
    my_team_id = cfg.team_id
    pos_limits: dict[str, int] = {}
    max_roster_size: int | None = None
    player_positions_by_name: dict[str, tuple[str, ...]] = {}

    if cfg.league_id and cfg.league_id != "your_league_id_here":
        league_info = fantrax.get_league_info(cfg.league_id) if not fantrax.uses_web_api else None
        players_by_id = fantrax.get_nba_players() if not fantrax.uses_web_api else None
        if isinstance(league_info, dict):
            roster_info = league_info.get("rosterInfo") or {}
            if roster_info.get("maxTotalPlayers") is not None:
                max_roster_size = int(roster_info["maxTotalPlayers"])
            constraints = roster_info.get("positionConstraints") or {}
            for pos_name, rule in constraints.items():
                if isinstance(rule, dict) and rule.get("maxActive") is not None:
                    pos_limits[str(pos_name).upper()] = int(rule["maxActive"])

            if players_by_id:
                p_info = league_info.get("playerInfo") or {}
                for pid, p_meta in players_by_id.items():
                    key = normalize_player_name(p_meta.name)
                    league_p = p_info.get(pid) if isinstance(p_info, dict) else None
                    if isinstance(league_p, dict) and league_p.get("eligiblePos"):
                        player_positions_by_name[key] = parse_positions(league_p.get("eligiblePos"))
                    elif p_meta.positions:
                        player_positions_by_name[key] = p_meta.positions

        rosters = fantrax.get_team_rosters(
            cfg.league_id,
            players_by_id=players_by_id,
            league_info=league_info,
        )
        if not my_team_id and cfg.team_name and rosters:
            needle = cfg.team_name.strip().lower()
            matches = [r.team_id for r in rosters.values() if needle in r.team_name.lower()]
            if len(matches) == 1:
                my_team_id = matches[0]

    today = date.today()
    daily_teams: list[set[str]] | None = None
    if rosters and not no_sim:
        total_sim_days = max(42, days)
        end_d = today + timedelta(days=total_sim_days - 1)
        sched_map = nba_stats.get_season_schedule_by_date(start_date=today, end_date=end_d)
        if isinstance(sched_map, dict) and sched_map:
            daily_teams = [sched_map.get(today + timedelta(days=offset), set()) for offset in range(total_sim_days)]

    assessment = evaluate_trade(
        give_queries=give_list,
        get_queries=get_list,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        rosters=rosters,
        my_team_id=my_team_id,
        pos_limits=pos_limits,
        player_positions_by_name=player_positions_by_name,
        replacement_fppg=replacement_fppg,
        include_counters=include_counters,
        daily_playing_teams=daily_teams,
        near_term_days=days,
        max_roster_size=max_roster_size,
        fppg_source=fppg_source,
        start_date=today,
    )
    print(format_trade_report(assessment))
    return 0


def cmd_balance_check(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    days: int | None = None,
    include_ir: bool = False,
    steady_state: bool = False,
    drop: str = "",
    fppg_source: str | None = None,
) -> int:
    """Simulate multi-week roster utilization, bench overflow, and positional rebalance impact."""
    league_id = _require_league_id(cfg)
    sim_days = days if days is not None else cfg.analysis.balance_window_days
    source = fppg_source or cfg.analysis.fppg_source
    drop_list = [p.strip() for p in drop.split(",") if p.strip()]

    league_info = fantrax.get_league_info(league_id) if not fantrax.uses_web_api else None
    players_by_id = fantrax.get_nba_players() if not fantrax.uses_web_api else None

    active_limits: dict[str, int] = {}
    max_roster_size: int | None = None
    player_positions_by_name: dict[str, tuple[str, ...]] = {}
    if isinstance(league_info, dict):
        roster_info = league_info.get("rosterInfo") or {}
        if roster_info.get("maxTotalPlayers") is not None:
            max_roster_size = int(roster_info["maxTotalPlayers"])
        constraints = roster_info.get("positionConstraints") or {}
        for pos_name, rule in constraints.items():
            if isinstance(rule, dict) and rule.get("maxActive") is not None:
                active_limits[str(pos_name).upper()] = int(rule["maxActive"])
        if players_by_id:
            p_info = league_info.get("playerInfo") or {}
            for pid, p_meta in players_by_id.items():
                key = normalize_player_name(p_meta.name)
                league_p = p_info.get(pid) if isinstance(p_info, dict) else None
                if isinstance(league_p, dict) and league_p.get("eligiblePos"):
                    player_positions_by_name[key] = parse_positions(league_p.get("eligiblePos"))
                elif p_meta.positions:
                    player_positions_by_name[key] = p_meta.positions
    if max_roster_size is None:
        max_roster_size = sum(cfg.analysis.target_roster.values())

    all_rosters = fantrax.get_team_rosters(
        league_id,
        players_by_id=players_by_id,
        league_info=league_info,
    )
    my_team_id = cfg.team_id
    if not my_team_id and cfg.team_name:
        needle = cfg.team_name.strip().lower()
        matches = [r.team_id for r in all_rosters.values() if needle in r.team_name.lower()]
        if len(matches) == 1:
            my_team_id = matches[0]
    if my_team_id not in all_rosters:
        raise FantraxAPIError(f"Could not locate team '{cfg.team_id or cfg.team_name}' in league '{league_id}'.")

    season = cfg.analysis.resolved_season()
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
    )
    injuries = injuries_client.get_nba_injuries()
    daily_teams = nba_stats.get_daily_playing_teams(days=sim_days)

    use_return_dates = not steady_state
    enforce_cap = max_roster_size if (use_return_dates or include_ir) else None

    result = analyze_roster_balance(
        roster=all_rosters[my_team_id],
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        daily_playing_teams=daily_teams,
        active_limits=active_limits or None,
        target_roster=cfg.analysis.target_roster,
        max_roster_size=enforce_cap,
        drop_queries=drop_list,
        fppg_source=source,
        include_ir=include_ir,
        use_return_dates=use_return_dates,
        all_rosters=all_rosters,
        player_positions_by_name=player_positions_by_name,
    )
    print(format_balance_report(result))
    return 0


def cmd_season_sim(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    fppg_source: str = "blended",
    playoff_spots: int = 6,
    close_margin: float = 50.0,
    drop: str = "",
    start_period: int | None = None,
    model_streaming: bool = False,
) -> int:
    """Simulate all remaining regular-season matchups, standings, and upgrade sensitivity."""
    from datetime import date

    league_id = _require_league_id(cfg)
    if fantrax.uses_web_api:
        raise FantraxAPIError("season-sim requires FANTRAX_API_KEY (official developer API) for matchups and standings.")

    league_info = fantrax.get_league_info(league_id)
    players_by_id = fantrax.get_nba_players()
    all_rosters = fantrax.get_team_rosters(
        league_id=league_id,
        players_by_id=players_by_id,
        league_info=league_info,
    )
    raw_standings = fantrax.get_standings(league_id)
    standings = parse_standings(raw_standings)

    my_team_id = cfg.team_id
    if not my_team_id and cfg.team_name:
        needle = cfg.team_name.strip().lower()
        matches = [r.team_id for r in all_rosters.values() if needle in r.team_name.lower()]
        if len(matches) == 1:
            my_team_id = matches[0]
    if my_team_id not in all_rosters:
        raise FantraxAPIError(f"Could not locate team '{cfg.team_id or cfg.team_name}' in league '{league_id}'.")

    active_limits: dict[str, int] = {}
    max_roster_size: int | None = None
    roster_info = league_info.get("rosterInfo") or {}
    if roster_info.get("maxTotalPlayers") is not None:
        max_roster_size = int(roster_info["maxTotalPlayers"])
    for pos_name, rule in (roster_info.get("positionConstraints") or {}).items():
        if isinstance(rule, dict) and rule.get("maxActive") is not None:
            active_limits[str(pos_name).upper()] = int(rule["maxActive"])

    scoring_periods = parse_fxea_scoring_periods(league_info)
    matchups_by_period, has_league_median, _ = parse_fxea_matchups(league_info)

    today = date.today()
    decisions_per_period = 2 if has_league_median else 1
    completed_periods = max((s.games_played for s in standings), default=0) // decisions_per_period

    remaining_periods: list[MatchupPeriod] = []
    for per_num in sorted(matchups_by_period.keys()):
        if per_num not in scoring_periods:
            continue
        start_d, end_d = scoring_periods[per_num]
        if start_period is not None:
            if per_num < start_period:
                continue
        elif completed_periods > 0:
            if per_num <= completed_periods:
                continue
        elif end_d <= today:
            continue

        remaining_periods.append(
            MatchupPeriod(
                period=per_num,
                start_date=start_d,
                end_date=end_d,
                h2h_pairs=tuple(matchups_by_period[per_num]),
            )
        )

    if not remaining_periods:
        print("No remaining regular-season matchups found.")
        return 0

    min_date = min(p.start_date for p in remaining_periods)
    max_date = max(p.game_dates[-1] for p in remaining_periods)

    season = cfg.analysis.resolved_season()
    all_rostered_players = [(e.name, e.nba_team) for r in all_rosters.values() for e in r.entries]
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
        roster_players=all_rostered_players,
    )
    injuries = injuries_client.get_nba_injuries()
    schedule_by_date = nba_stats.get_season_schedule_by_date(start_date=min_date, end_date=max_date)

    claim_history: list[dict] = []
    if cfg.fantrax_cookie:
        try:
            fxpa_client = FantraxClient(cookie=cfg.fantrax_cookie)
            claim_history = fxpa_client.get_claim_history(league_id)
        except (FantraxAuthError, FantraxAPIError) as exc:
            print(f"Note: skipping league streaming history ({exc})", file=sys.stderr)

    drop_list = [p.strip() for p in drop.split(",") if p.strip()]
    result = simulate_remaining_season(
        my_team_id=my_team_id,
        rosters=all_rosters,
        standings=standings,
        periods=remaining_periods,
        has_league_median=has_league_median,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        schedule_by_date=schedule_by_date,
        active_limits=active_limits or None,
        max_roster_size=max_roster_size,
        fppg_source=fppg_source,
        playoff_spots=playoff_spots,
        close_margin_threshold=close_margin,
        drop_queries=drop_list,
        today=today,
        claim_history=claim_history or None,
        model_streaming=model_streaming,
    )
    print(format_season_sim_report(result))
    return 0


def cmd_playoff_sim(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    fppg_source: str = "blended",
    seed_source: str = "projected",
    seeds: str = "",
    playoff_periods_arg: str = "",
    drop: str = "",
    model_streaming: bool = False,
) -> int:
    """Simulate the 3-round, 6-team playoff bracket (Top-2 Byes) across Periods 19-21."""
    league_id = _require_league_id(cfg)
    if fantrax.uses_web_api:
        raise FantraxAPIError("playoff-sim requires FANTRAX_API_KEY (official developer API) for periods and standings.")

    league_info = fantrax.get_league_info(league_id)
    players_by_id = fantrax.get_nba_players()
    all_rosters = fantrax.get_team_rosters(
        league_id=league_id,
        players_by_id=players_by_id,
        league_info=league_info,
    )
    raw_standings = fantrax.get_standings(league_id)
    standings = parse_standings(raw_standings)

    my_team_id = cfg.team_id
    if not my_team_id and cfg.team_name:
        needle = cfg.team_name.strip().lower()
        matches = [r.team_id for r in all_rosters.values() if needle in r.team_name.lower()]
        if len(matches) == 1:
            my_team_id = matches[0]
    if my_team_id not in all_rosters:
        raise FantraxAPIError(f"Could not locate team '{cfg.team_id or cfg.team_name}' in league '{league_id}'.")

    active_limits: dict[str, int] = {}
    max_roster_size: int | None = None
    roster_info = league_info.get("rosterInfo") or {}
    if roster_info.get("maxTotalPlayers") is not None:
        max_roster_size = int(roster_info["maxTotalPlayers"])
    for pos_name, rule in (roster_info.get("positionConstraints") or {}).items():
        if isinstance(rule, dict) and rule.get("maxActive") is not None:
            active_limits[str(pos_name).upper()] = int(rule["maxActive"])

    scoring_periods = parse_fxea_scoring_periods(league_info)
    matchups_by_period, has_league_median, _ = parse_fxea_matchups(league_info)

    # Resolve 3 playoff periods (default from Fantrax playoffs.firstPlayoffPeriod -> e.g. 19, 20, 21)
    if playoff_periods_arg.strip():
        po_nums = [int(x.strip()) for x in playoff_periods_arg.split(",") if x.strip()]
    else:
        raw_po = league_info.get("playoffs")
        playoffs_meta = raw_po if isinstance(raw_po, dict) else {}
        first_po = int(playoffs_meta.get("firstPlayoffPeriod") or 19)
        po_nums = [first_po, first_po + 1, first_po + 2]

    playoff_periods: list[MatchupPeriod] = []
    for per_num in po_nums:
        if per_num not in scoring_periods:
            raise FantraxAPIError(f"Playoff period {per_num} not found in Fantrax league scoringPeriods.")
        start_d, end_d = scoring_periods[per_num]
        playoff_periods.append(MatchupPeriod(period=per_num, start_date=start_d, end_date=end_d))

    today = date.today()
    decisions_per_period = 2 if has_league_median else 1
    completed_periods = max((s.games_played for s in standings), default=0) // decisions_per_period
    first_po_num = min(p.period for p in playoff_periods)

    regular_periods: list[MatchupPeriod] = []
    for per_num in sorted(matchups_by_period.keys()):
        if per_num >= first_po_num or per_num not in scoring_periods:
            continue
        start_d, end_d = scoring_periods[per_num]
        if completed_periods > 0:
            if per_num <= completed_periods:
                continue
        elif end_d <= today:
            continue
        regular_periods.append(
            MatchupPeriod(
                period=per_num,
                start_date=start_d,
                end_date=end_d,
                h2h_pairs=tuple(matchups_by_period[per_num]),
            )
        )

    all_periods = regular_periods + playoff_periods
    min_date = min(p.start_date for p in all_periods)
    max_date = max(p.game_dates[-1] for p in all_periods)

    season = cfg.analysis.resolved_season()
    all_rostered_players = [(e.name, e.nba_team) for r in all_rosters.values() for e in r.entries]
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
        roster_players=all_rostered_players,
    )
    injuries = injuries_client.get_nba_injuries()
    schedule_by_date = nba_stats.get_season_schedule_by_date(start_date=min_date, end_date=max_date)

    claim_history: list[dict] = []
    if cfg.fantrax_cookie:
        try:
            fxpa_client = FantraxClient(cookie=cfg.fantrax_cookie)
            claim_history = fxpa_client.get_claim_history(league_id)
        except (FantraxAuthError, FantraxAPIError) as exc:
            print(f"Note: skipping league streaming history ({exc})", file=sys.stderr)

    custom_seed_list = [s.strip() for s in seeds.split(",") if s.strip()] if seeds.strip() else None
    drop_list = [p.strip() for p in drop.split(",") if p.strip()]

    result = simulate_playoffs(
        my_team_id=my_team_id,
        rosters=all_rosters,
        standings=standings,
        regular_season_periods=regular_periods,
        playoff_periods=playoff_periods,
        has_league_median=has_league_median,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        schedule_by_date=schedule_by_date,
        active_limits=active_limits or None,
        max_roster_size=max_roster_size,
        fppg_source=fppg_source,
        seed_source=seed_source,
        custom_seeds=custom_seed_list,
        drop_queries=drop_list,
        today=today,
        claim_history=claim_history or None,
        model_streaming=model_streaming,
    )
    print(format_playoff_sim_report(result))
    return 0


def cmd_stream_finder(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    period: int | None = None,
    days: int | None = None,
    drop: str = "",
    slots: int = 1,
    pos: str = "",
    adds: int | None = None,
    max_drop_fppg: float | None = None,
    top: int = 15,
    fppg_source: str = "recent",
    include_dtd: bool = False,
    claims_remaining: int | None = None,
    reserve_claims: int = 0,
    ignore_pending: bool = False,
) -> int:
    """Identify optimal waiver-wire streamers for your exact open active slots."""
    league_id = _require_league_id(cfg)
    league_info = fantrax.get_league_info(league_id) if not fantrax.uses_web_api else None
    players_by_id = fantrax.get_nba_players() if not fantrax.uses_web_api else None

    active_limits: dict[str, int] = {}
    player_positions_by_name: dict[str, tuple[str, ...]] = {}
    if isinstance(league_info, dict):
        roster_info = league_info.get("rosterInfo") or {}
        for pos_name, rule in (roster_info.get("positionConstraints") or {}).items():
            if isinstance(rule, dict) and rule.get("maxActive") is not None:
                active_limits[str(pos_name).upper()] = int(rule["maxActive"])
        if players_by_id:
            p_info = league_info.get("playerInfo") or {}
            for pid, p_meta in players_by_id.items():
                key = normalize_player_name(p_meta.name)
                league_p = p_info.get(pid) if isinstance(p_info, dict) else None
                if isinstance(league_p, dict) and league_p.get("eligiblePos"):
                    player_positions_by_name[key] = parse_positions(league_p.get("eligiblePos"))
                elif p_meta.positions:
                    player_positions_by_name[key] = p_meta.positions

    all_rosters = fantrax.get_team_rosters(
        league_id=league_id,
        players_by_id=players_by_id,
        league_info=league_info,
    )
    my_team_id = cfg.team_id
    if not my_team_id and cfg.team_name:
        needle = cfg.team_name.strip().lower()
        matches = [r.team_id for r in all_rosters.values() if needle in r.team_name.lower()]
        if len(matches) == 1:
            my_team_id = matches[0]
    if my_team_id not in all_rosters:
        raise FantraxAPIError(f"Could not locate team '{cfg.team_id or cfg.team_name}' in league '{league_id}'.")

    today = date.today()
    window_days: list[date] = []
    window_label = ""
    current_period_num: int | None = None
    chosen_period: int | None = period
    if isinstance(league_info, dict):
        scoring_periods = parse_fxea_scoring_periods(league_info)
        for p_num, (start_d, end_d) in sorted(scoring_periods.items()):
            if start_d <= today < end_d:
                current_period_num = p_num
                break
        if days is not None and days > 0:
            window_days = [today + timedelta(days=offset) for offset in range(days)]
        else:
            if chosen_period is None:
                chosen_period = current_period_num
                if chosen_period is None:
                    for p_num, (start_d, _) in sorted(scoring_periods.items()):
                        if start_d >= today:
                            chosen_period = p_num
                            break
            if chosen_period is not None and chosen_period in scoring_periods:
                start_d, end_d = scoring_periods[chosen_period]
                eff_start = max(start_d, today) if (period is None or chosen_period == current_period_num) else start_d
                n_days = max(1, (end_d - eff_start).days)
                window_days = [eff_start + timedelta(days=offset) for offset in range(n_days)]
                last_d = window_days[-1]
                window_label = f"P{chosen_period}: {eff_start.strftime('%b')} {eff_start.day}-{last_d.strftime('%b')} {last_d.day}"
    elif days is not None and days > 0:
        window_days = [today + timedelta(days=offset) for offset in range(days)]

    if not window_days:
        window_days = [today + timedelta(days=offset) for offset in range(7)]

    # Auto-fetch weekly Claims Remaining & pending waiver transactions for the current week
    eff_claims_remaining = claims_remaining
    pending_slots = 0
    pending_details: list[str] = []
    pending_claim_names: list[str] = []
    pending_drop_names: list[str] = []
    is_current_week = (period is None) or (current_period_num is not None and chosen_period == current_period_num)
    if is_current_week and cfg.fantrax_cookie:
        try:
            fxpa_client = FantraxClient(cookie=cfg.fantrax_cookie)
            budget = fxpa_client.get_team_claim_budget(league_id, my_team_id)
            if eff_claims_remaining is None:
                eff_claims_remaining = budget.get("claims_remaining")
            if not ignore_pending:
                pending_slots = int(budget.get("pending_claim_slots") or 0)
                pending_claim_names = list(budget.get("pending_claim_names") or [])
                pending_drop_names = list(budget.get("pending_drop_names") or [])
                for pc in budget.get("pending_claims") or []:
                    c_name = str(pc.get("claim_name") or "").strip()
                    d_name = str(pc.get("drop_name") or "").strip()
                    if c_name:
                        pending_details.append(f"{c_name} (drop {d_name})" if d_name else c_name)
        except (FantraxAuthError, FantraxAPIError) as exc:
            print(f"Note: skipping Fantrax weekly claim budget ({exc})", file=sys.stderr)

    season = cfg.analysis.resolved_season()
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
    )
    injuries = injuries_client.get_nba_injuries()
    schedule_by_date = nba_stats.get_season_schedule_by_date(start_date=window_days[0], end_date=window_days[-1])

    locked_teams_by_date: dict[date, set[str]] = {}
    if today in window_days:
        try:
            locked_today = nba_stats.get_locked_teams_for_date(today)
            if isinstance(locked_today, set) and locked_today:
                locked_teams_by_date[today] = locked_today
        except Exception as exc:  # noqa: BLE001
            print(f"Note: skipping tipoff lock check for today ({exc})", file=sys.stderr)

    result = find_streaming_targets(
        my_roster=all_rosters[my_team_id],
        all_rosters=all_rosters,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        schedule_by_date=schedule_by_date,
        window_days=window_days,
        window_label=window_label,
        active_limits=active_limits or None,
        player_positions_by_name=player_positions_by_name,
        drop_query=drop,
        position_filter=pos,
        fppg_source=fppg_source,
        stream_slots=slots,
        max_adds=adds,
        max_drop_fppg=max_drop_fppg,
        top=top,
        include_dtd=include_dtd,
        claims_remaining=eff_claims_remaining,
        pending_claims_count=pending_slots,
        reserve_claims=reserve_claims,
        pending_claim_details=pending_details or None,
        pending_claim_names=pending_claim_names or None,
        pending_drop_names=pending_drop_names or None,
        locked_teams_by_date=locked_teams_by_date or None,
    )
    print(format_stream_finder_report(result))
    return 0


def cmd_waiver_hunter(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    days: int | None = None,
    drop: str = "",
    pos: str = "",
    category: str = "all",
    top: int = 15,
) -> int:
    """Hunt waivers for breakouts, minutes surges, teammate-injury usage bumps, and injury stashes."""
    from datetime import date, timedelta

    league_id = _require_league_id(cfg)
    sim_days = days if days is not None else cfg.analysis.balance_window_days

    league_info = fantrax.get_league_info(league_id) if not fantrax.uses_web_api else None
    players_by_id = fantrax.get_nba_players() if not fantrax.uses_web_api else None

    active_limits: dict[str, int] = {}
    player_positions_by_name: dict[str, tuple[str, ...]] = {}
    if isinstance(league_info, dict):
        roster_info = league_info.get("rosterInfo") or {}
        for pos_name, rule in (roster_info.get("positionConstraints") or {}).items():
            if isinstance(rule, dict) and rule.get("maxActive") is not None:
                active_limits[str(pos_name).upper()] = int(rule["maxActive"])
        if players_by_id:
            p_info = league_info.get("playerInfo") or {}
            for pid, p_meta in players_by_id.items():
                key = normalize_player_name(p_meta.name)
                league_p = p_info.get(pid) if isinstance(p_info, dict) else None
                if isinstance(league_p, dict) and league_p.get("eligiblePos"):
                    player_positions_by_name[key] = parse_positions(league_p.get("eligiblePos"))
                elif p_meta.positions:
                    player_positions_by_name[key] = p_meta.positions

    all_rosters = fantrax.get_team_rosters(
        league_id=league_id,
        players_by_id=players_by_id,
        league_info=league_info,
    )
    my_team_id = cfg.team_id
    if not my_team_id and cfg.team_name:
        needle = cfg.team_name.strip().lower()
        matches = [r.team_id for r in all_rosters.values() if needle in r.team_name.lower()]
        if len(matches) == 1:
            my_team_id = matches[0]
    if my_team_id not in all_rosters:
        raise FantraxAPIError(f"Could not locate team '{cfg.team_id or cfg.team_name}' in league '{league_id}'.")

    season = cfg.analysis.resolved_season()
    logs = nba_stats.get_season_game_logs(season=season)
    scored_logs = score_game_logs(logs, cfg.scoring)
    injuries = injuries_client.get_nba_injuries()

    today = date.today()
    end_d = today + timedelta(days=sim_days - 1)
    sched_map = nba_stats.get_season_schedule_by_date(start_date=today, end_date=end_d)
    daily_teams = [sched_map.get(today + timedelta(days=offset), set()) for offset in range(sim_days)]

    roster_trends: dict[str, dict] = {}
    if cfg.fantrax_cookie:
        try:
            fxpa_client = FantraxClient(cookie=cfg.fantrax_cookie)
            roster_trends = fxpa_client.get_available_roster_trends(league_id)
        except (FantraxAuthError, FantraxAPIError) as exc:
            print(f"Note: skipping Fantrax %Ros trends ({exc})", file=sys.stderr)

    result = hunt_waiver_targets(
        my_roster=all_rosters[my_team_id],
        all_rosters=all_rosters,
        scored_logs=scored_logs,
        injuries_by_name=injuries,
        daily_playing_teams=daily_teams,
        active_limits=active_limits or None,
        target_roster=cfg.analysis.target_roster,
        player_positions_by_name=player_positions_by_name,
        roster_trends=roster_trends or None,
        drop_query=drop,
        position_filter=pos,
        category=category,
        top=top,
        start_date=today,
    )
    print(format_waiver_hunter_report(result))
    return 0


def cmd_trade_finder(
    cfg: AppConfig,
    fantrax: FantraxClient,
    nba_stats: NBAStatsClient,
    injuries_client: InjuryClient,
    *,
    trade_type: str = "all",
    team: str = "",
    keep: str = "",
    fppg_source: str = "blended",
    days: int | None = None,
    min_my_gain: float = 5.0,
    min_opp_gain: float = -5.0,
    top: int = 12,
) -> int:
    """Discover realistic win-win 2-for-1, 1-for-1, and 2-for-2 trade proposals across the league."""
    from datetime import date, timedelta

    league_id = _require_league_id(cfg)
    sim_days = days if days is not None else cfg.analysis.balance_window_days

    league_info = fantrax.get_league_info(league_id) if not fantrax.uses_web_api else None
    players_by_id = fantrax.get_nba_players() if not fantrax.uses_web_api else None

    active_limits: dict[str, int] = {}
    player_positions_by_name: dict[str, tuple[str, ...]] = {}
    if isinstance(league_info, dict):
        roster_info = league_info.get("rosterInfo") or {}
        for pos_name, rule in (roster_info.get("positionConstraints") or {}).items():
            if isinstance(rule, dict) and rule.get("maxActive") is not None:
                active_limits[str(pos_name).upper()] = int(rule["maxActive"])
        if players_by_id:
            p_info = league_info.get("playerInfo") or {}
            for pid, p_meta in players_by_id.items():
                key = normalize_player_name(p_meta.name)
                league_p = p_info.get(pid) if isinstance(p_info, dict) else None
                if isinstance(league_p, dict) and league_p.get("eligiblePos"):
                    player_positions_by_name[key] = parse_positions(league_p.get("eligiblePos"))
                elif p_meta.positions:
                    player_positions_by_name[key] = p_meta.positions

    all_rosters = fantrax.get_team_rosters(
        league_id=league_id,
        players_by_id=players_by_id,
        league_info=league_info,
    )
    my_team_id = cfg.team_id
    if not my_team_id and cfg.team_name:
        needle = cfg.team_name.strip().lower()
        matches = [r.team_id for r in all_rosters.values() if needle in r.team_name.lower()]
        if len(matches) == 1:
            my_team_id = matches[0]
    if my_team_id not in all_rosters:
        raise FantraxAPIError(f"Could not locate team '{cfg.team_id or cfg.team_name}' in league '{league_id}'.")

    season = cfg.analysis.resolved_season()
    stats_by_name = nba_stats.get_recent_player_stats(
        season=season,
        last_n_games=cfg.analysis.lookback_games,
        scoring=cfg.scoring,
    )
    injuries = injuries_client.get_nba_injuries()

    today = date.today()
    end_d = today + timedelta(days=sim_days - 1)
    sched_map = nba_stats.get_season_schedule_by_date(start_date=today, end_date=end_d)
    daily_teams = [sched_map.get(today + timedelta(days=offset), set()) for offset in range(sim_days)]

    keep_list = [p.strip() for p in keep.split(",") if p.strip()]
    result = find_trade_proposals(
        my_team_id=my_team_id,
        all_rosters=all_rosters,
        stats_by_name=stats_by_name,
        injuries_by_name=injuries,
        daily_playing_teams=daily_teams,
        active_limits=active_limits or None,
        player_positions_by_name=player_positions_by_name,
        trade_type=trade_type,
        target_team_query=team,
        keep_queries=keep_list,
        fppg_source=fppg_source,
        min_my_gain_fp_week=min_my_gain,
        min_opp_gain_fp_week=min_opp_gain,
        top=top,
        start_date=today,
    )
    print(format_trade_finder_report(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the `fantrax-nba` command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(config_path=args.config, env_path=args.env)

    try:
        if args.command == "test-notify":
            notifier = build_notifier(cfg.notifications, dry_run=False)
            notifier.send(args.message)
            print(f"Sent test notification via {cfg.notifications.channel}.")
            return 0

        fantrax = FantraxClient(api_key=cfg.api_key, cookie=cfg.fantrax_cookie)
        if args.command == "doctor":
            return cmd_doctor(cfg, fantrax)

        injuries_client = InjuryClient()
        if args.command == "injury-check":
            return cmd_injury_check(
                cfg,
                fantrax,
                injuries_client,
                dry_run=args.dry_run,
                alert_all_first_run=args.alert_all_first_run,
            )

        nba_stats = NBAStatsClient()
        if args.command == "validate-scoring":
            return cmd_validate_scoring(cfg, fantrax, nba_stats, tolerance=args.tolerance)

        if args.command == "volatility":
            return cmd_volatility(
                cfg,
                fantrax,
                nba_stats,
                min_games=args.min_games,
                top=args.top,
                roster_only=args.roster_only,
                output=args.output,
            )

        if args.command == "trade-check":
            return cmd_trade_check(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                give=args.give,
                get=args.get,
                include_counters=args.counters,
                replacement_fppg=args.replacement_fppg,
                days=args.days,
                fppg_source=args.fppg_source,
                no_sim=args.no_sim,
            )

        if args.command == "balance-check":
            return cmd_balance_check(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                days=args.days,
                include_ir=args.include_ir,
                steady_state=args.steady_state,
                drop=args.drop,
                fppg_source=args.fppg_source,
            )

        if args.command == "season-sim":
            return cmd_season_sim(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                fppg_source=args.fppg_source,
                playoff_spots=args.playoff_spots,
                close_margin=args.close_margin,
                drop=args.drop,
                start_period=args.start_period,
                model_streaming=args.model_streaming,
            )

        if args.command == "playoff-sim":
            return cmd_playoff_sim(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                fppg_source=args.fppg_source,
                seed_source=args.seed_source,
                seeds=args.seeds,
                playoff_periods_arg=args.playoff_periods,
                drop=args.drop,
                model_streaming=args.model_streaming,
            )

        if args.command == "stream-finder":
            return cmd_stream_finder(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                period=args.period,
                days=args.days,
                drop=args.drop,
                slots=args.slots,
                pos=args.pos,
                adds=args.adds,
                max_drop_fppg=args.max_drop_fppg,
                top=args.top,
                fppg_source=args.fppg_source,
                include_dtd=args.include_dtd,
                claims_remaining=args.claims_remaining,
                reserve_claims=args.reserve_claims,
                ignore_pending=args.ignore_pending,
            )

        if args.command == "waiver-hunter":
            return cmd_waiver_hunter(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                days=args.days,
                drop=args.drop,
                pos=args.pos,
                category=args.category,
                top=args.top,
            )

        if args.command == "trade-finder":
            return cmd_trade_finder(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                trade_type=args.trade_type,
                team=args.team,
                keep=args.keep,
                fppg_source=args.fppg_source,
                days=args.days,
                min_my_gain=args.min_my_gain,
                min_opp_gain=args.min_opp_gain,
                top=args.top,
            )

        if args.command == "lineup-check":
            return cmd_lineup_check(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                period=args.period,
                days=args.days,
                dry_run=args.dry_run,
                always_notify=args.always_notify,
            )

        if args.command == "run-all":
            rc1 = cmd_lineup_check(
                cfg,
                fantrax,
                nba_stats,
                injuries_client,
                period=args.period,
                days=args.days,
                dry_run=args.dry_run,
                always_notify=args.always_notify,
            )
            rc2 = cmd_injury_check(
                cfg,
                fantrax,
                injuries_client,
                dry_run=args.dry_run,
            )
            return rc1 or rc2

    except FantraxAuthError as exc:
        if args.command in {"lineup-check", "injury-check", "run-all"}:
            _notify_auth_failure(cfg, exc, dry_run=bool(getattr(args, "dry_run", False)))
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, FantraxAPIError, NotificationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
