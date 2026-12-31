# AGENTS.md

`fantrax_nba_assistant` is a Python CLI and analytics package for **Fantrax Fantasy Basketball (NBA) Points Leagues**. It audits daily/weekly lineups, monitors NBA injury changes via macOS iMessage or Twilio SMS, dual-validates custom league scoring against Fantrax, computes player volatility, evaluates trades (with waiver/drop balancing and counter-offers), and simulates multi-week positional roster balance.

This file provides repository instructions and architectural context for coding agents (e.g., Antigravity/Gemini, Codex/ChatGPT, Claude Code, and similar tools).

## Workflow Guidelines
- **Scope & Communication:** Keep responses concise, avoid unrelated edits outside the requested task, and ask for clarification when requirements are ambiguous.
- **Secrets & Privacy:** This is a **public** repository. Never commit, print into tracked docs, or hardcode real credentials, tokens, or personal identifiers (`.env`, `config.yaml`, `state/`, `logs/`, `FANTRAX_API_KEY`, `FANTRAX_COOKIE`, real league/team IDs, or phone numbers). Always use placeholders in examples and documentation.
- **Read-Only Fantrax Integration:** Fantrax's APIs are read-only; this package advises and alerts without mutating Fantrax rosters.

## Execution Environment
- Project virtual environment: `.venv/` (Python 3.10+, editable install via `pip install -e .` or `pip install -e ".[dev]"`).
- Note on local QA tools: `pyproject.toml` sets `addopts = "--cov=src -vv -ra --cov-report=html --verbose --cov-fail-under=80"`. If running `pytest` in an environment without `pytest-cov`, override `addopts`:
  ```bash
  pytest -o addopts="-vv -ra"
  ```
- `pylint` 2.16 on Python 3.12 can crash inside `astroid` (`visit_typealias`); rely on `flake8`, `mypy`, `isort`, `black`, and `pytest` unless running on a newer `pylint`/`astroid`.

## Common Commands
- **Tests (includes dependency alignment & flake8 checks):**
  ```bash
  pytest -o addopts="-vv -ra"
  ```
  Or with coverage installed:
  ```bash
  pytest
  ```
- **Type Checking:**
  ```bash
  mypy --config-file=pyproject.toml --disable-error-code=import-untyped src/fantrax_nba_assistant --exclude '_git_version\.py|_version\.py|__init__\.py'
  ```
- **Formatting & Linting:**
  ```bash
  isort --profile black --line-length 140 src tests
  black --line-length 140 src tests
  flake8 src tests
  ```
- **Docs:**
  ```bash
  make sphinx
  ```
  Builds Sphinx docs (Furo theme + MyST) from `docs/`.
- **Live CLI Smoke Checks (requires local gitignored `.env` & `config.yaml`):**
  ```bash
  fantrax-nba doctor
  fantrax-nba validate-scoring
  fantrax-nba lineup-check --dry-run
  fantrax-nba balance-check
  ```

## Repository Structure
- `src/fantrax_nba_assistant/`: Core package code
  - `cli.py`: `fantrax-nba` CLI entry point (`doctor`, `lineup-check`, `injury-check`, `run-all`, `validate-scoring`, `volatility`, `trade-check`, `trade-finder`, `balance-check`, `season-sim`, `playoff-sim`, `stream-finder`, `waiver-hunter`, `test-notify`).
  - `config.py`: Loads `.env` and `config.yaml` (falling back to `config.example.yaml`). Holds scoring weights (`PTS`, `REB`, `OREB`, `AST`, `STL`, `BLK`, `TOV`, `FG3M`, `FGM`, `FGA`, `FTM`, `FTA`, `2DO`, `3D`, `4D`, `TF`, `FF`, `EJ`), `SCORING_KEY_ALIASES` (`ST->STL`, `TO->TOV`, `3PTM->FG3M`), analysis defaults, and notification settings.
  - `models.py`: Dataclasses for rosters (`RosterEntry`, `TeamRoster`), stats (`PlayerStats`), injuries (`InjuryReport`), lineup audits (`DailySwapIssue`, `DailyLineupAudit`, `WeeklyLineupAuditResult`), scoring validation (`ScoringValidationRow`), and injury changes (`InjuryChange`).
  - `fantrax.py`: Dual-mode read-only Fantrax client (Official Developer API `fxea/general` + internal Web API `fxpa/req` cookie fallback).
  - `nba_stats.py`: `nba_api` `LeagueGameLog` custom scoring (`score_game_logs`, `summarize_player_game_logs`, `build_volatility_summary`) and concurrent ESPN daily scoreboard schedule fetching (`get_playing_teams_for_dates`, `get_daily_playing_teams`, `get_upcoming_game_counts`).
  - `injuries.py`: Free unauthenticated ESPN NBA injuries JSON client (`status`, `comment`, `return_date`, `injury_type`).
  - `normalize.py`: Canonical player-name normalization, `"Last, First"` reformatting, team-abbreviation normalization (`GS->GSW`, `PHO->PHX`, `WSH->WAS`, `BRK->BKN`), and position parsing.
  - `analyzer.py`: Day-by-day lineup audit (`analyze_daily_roster`, `analyze_weekly_lineups`) using augmenting-path bipartite slot matching (`find_valid_slot_assignment`), plus `validate_scoring`.
  - `trade.py`: Trade assessor (`evaluate_trade`, `suggest_counters`, `find_best_waiver_pickups`, `find_drop_candidates`, `resolve_player_name`, `format_trade_report`).
  - `trade_finder.py`: Schedule-aware win-win trade proposal finder (`find_trade_proposals`, `format_trade_finder_report`) scanning all opponents for realistic `2-for-1` consolidations, `1-for-1` positional rebalances, and `2-for-2` deals scored by 28-day simulated weekly output for both teams.
  - `balance.py`: Multi-week optimal daily lineup simulator (`analyze_roster_balance`, `format_balance_report`) with return-date-aware IR activation, roster-cap drop enforcement, leave-one-out marginal FP/week, and counterfactual positional rebalance math.
  - `season_sim.py`: Rest-of-season matchup simulator (`simulate_remaining_season`, `format_season_sim_report`) modeling all league teams with ESPN injury return dates, H2H + League Median projections, win probabilities, playoff cutline & biggest movers, league streaming profiles (from `fxpa` `getTransactionDetailsHistory`, with optional `--model-streaming`), and `+10..+100 FP/wk` upgrade sensitivity.
  - `playoff_sim.py`: 6-team, 3-round playoff bracket simulator (`simulate_playoffs`, `simulate_seed_sensitivity`, `format_playoff_sim_report`) for Top-2 Byes across playoff periods (default `P19–P21`), computing exact closed-form Semifinals/Finals/Championship probabilities, projected bracket path, conditional upset pairings, Seed `#1..#6` sensitivity analysis, and per-round NBA schedule strength.
  - `streaming.py`: Waiver-wire streaming optimizer (`find_streaming_targets`, `format_stream_finder_report`) mapping exact open active slot-days (`4G/4F/2C`), dynamic waiver-cutline keeper protection, weekly `Claims Remaining (Week)` minus pending Fantrax waiver claims (`get_team_claim_budget`) budget enforcement, ESPN tipoff-aware game lock handling (`get_locked_teams_for_date`), net usable FPTS added per free agent, and an exact dynamic-programming multi-slot / multi-add streaming chain.
  - `waiver_hunter.py`: Long-term waiver-wire talent hunter (`hunt_waiver_targets`, `format_waiver_hunter_report`) detecting minutes/role surges (`L5` vs. season), hot ramps, elite `FPTS/min`, teammate-injury usage bumps, positional fits, and injured stashes returning soon—with optimal drop recommendations and 28-day simulated `+FP/wk` gain.
  - `state.py`: Persistent JSON state stores (`InjuryStateStore` for delta-only injury alerts; `AuthAlertState` for deduplicated auth-expiry alerts).
  - `notifier.py`: `IMessageNotifier` (macOS `osascript` with `argv` passing), `EmailNotifier` (stdlib `smtplib` STARTTLS/SSL with Gmail defaults), `TwilioSMSNotifier` (REST API via `requests`), and `ConsoleNotifier` (`--dry-run`).
  - `_version.py`, `_git_version.py`, `versioneer.py`: Package versioning (`cookiecutter-pypackage` convention).
- `tests/`: Pytest unit & quality test suite (41+ tests), including `test_dependencies.py` and `test_flake8.py`.
- `.github/workflows/`: Scheduled GitHub Actions workflows (`injury-check.yml` every 15m during NBA pre-tipoff/game windows & every 3h off-hours with `actions/cache/restore`+`save` for `state/`, and `weekly-lineup.yml` Mondays 14:00 UTC) using `NOTIFY_CHANNEL=email` and GitHub Secrets.
- `scripts/`: Example macOS `launchd` `.plist.example` templates for weekly lineup heartbeats and periodic injury monitoring.
- `docs/`: Sphinx + MyST + Furo documentation (`docs/source/`).
- `conda_recipe/meta.yaml`, `environment.yml`, `requirements.txt`: Dependency specs (must stay strictly aligned).
- `pyproject.toml`, `setup.cfg`, `MANIFEST.in`, `.pre-commit-config.yaml`: Build and QA configuration.

## External API Quirks & Key Invariants
Preserve these invariants when editing client or analysis modules:
1. **Fantrax Official Developer API (`fxea/general`):**
   - Requires `FANTRAX_API_KEY` and **must** pass `leagueId` and `apiKey` in the URL query string (`GET ?leagueId=...&apiKey=...`), **not** in a POST JSON body.
   - `getLeagueInfo` supplies `scoringSystem`, `rosterInfo.positionConstraints` (e.g. `4G / 4F / 2C`), `rosterInfo.maxTotalPlayers`, `rosterPeriods` (mapping period number → exact calendar `period_date`), and `playerInfo` (`eligiblePos`).
   - `getTeamRosters` returns `teamName` with UTF-8 emojis double-encoded as Latin-1; `_fix_mojibake` in `fantrax.py` repairs this.
   - `fxea` does **not** return per-player `FP/G` or daily `Opp` cells; `fxpa/req` (`getTeamRosterInfo` with `FANTRAX_COOKIE`) does. `validate-scoring` uses `fxea` for scoring-weight verification and `fxpa/req` (when a cookie is present) for `FP/G` dual validation.
2. **Schedule Date Alignment (`lineup-check`):**
   - Fantrax rolls scoring periods late at night (around 11 PM ET), so the current Fantrax period can already be tomorrow while `date.today()` is still today.
   - Always query ESPN daily schedules using each `TeamRoster.period_date` via `get_playing_teams_for_dates(...)` rather than assuming `date.today() + i`.
3. **NBA & ESPN Endpoints (and Known Dead Ends):**
   - `nba_api` `LeagueGameLog` fetches the whole season in one request and includes `OREB` plus stats needed for mutually exclusive `2DO`/`3D`/`4D` bonuses (`TF`, `FF`, `EJ` are not in NBA game logs and remain small expected residuals). Note that `stats.nba.com` blocks cloud/GitHub Actions IPs; `NBAStatsClient.get_recent_player_stats(..., roster_players=...)` automatically falls back to ESPN athlete game logs (`/athletes/{id}/gamelog` + `/stats` for `OREB` ratio) on `RequestException`, and `NBA_STATS_SOURCE=espn` selects ESPN directly in CI workflows.
   - ESPN scoreboard (`site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=YYYYMMDD`) does **not** accept date-range strings (`YYYYMMDD-YYYYMMDD` returns 0 events); query single days concurrently via `ThreadPoolExecutor`.
   - `cdn.nba.com/static/json/staticData/scheduleLeagueV2.json` returns HTTP 403—do not switch back to it.
   - `fxpa/req` method `getLeagueRulesSummary` returns `ERROR_INVALID_REQUEST`—do not use it.
4. **Name Normalization:**
   - Fantrax strips apostrophes (`DayRon Sharpe`, `Kelel Ware`) while NBA.com keeps them (`Day'Ron Sharpe`, `Kel'el Ware`). `normalize_player_name` in `normalize.py` strips `'`/`\`` to `""` before replacing remaining punctuation with spaces so rostered players match NBA stats and are never misclassified as free agents.
5. **Domain Logic Invariants:**
   - **`lineup-check`:** Only flags `[INJURED]` / `[GTD/WATCH]` starters when a healthy bench player **with a game on that exact day** can legally replace them via bipartite slot matching (`find_valid_slot_assignment`). Also flags `[OPEN SLOT]`, `[NO GAME]` starters with a playing bench replacement, and `[FP/G +X.X]` upgrades exceeding `min_daily_fppg_upgrade`.
   - **`trade-check`:** Evaluates trades in both **isolation** (Season/Median/L14 FP/G, FP/M, P10/P90/CV% volatility, injuries, uneven-trade waiver pickup or drop balancing) and **context** (near-term return-date timeline with legal-cap IR auto-drops + 6-week steady-state healthy daily optimal active-slot simulation for both your team and your trade partner). `--counters` must strictly improve the user's blended delta (`min_acceptable = max(0.0, current_blended_delta + 1.0)`) and skips counters when a deal is already strongly favorable (`blended_delta >= 6.0`).
   - **`balance-check`:** Return-date-aware by default (`use_return_dates=True`), activating Out/IR players on their ESPN `return_date` and enforcing `max_roster_size` via auto-drop (or `--drop`) on the exact activation date. Counterfactual position-rebalance targets are restricted to healthy full-window players (`available_from is None and dropped_on is None`).

## Code Conventions
- **Formatting:** Max line length `140` characters (`black`, `isort --profile black`, `flake8`, `ruff`).
- **Docstrings:** Google style.
- **Imports:** Absolute imports only (`ban-relative-imports = "all"`).
- **Dependency Sync:** Any runtime dependency change **must** be mirrored in `requirements.txt`, `environment.yml`, and `conda_recipe/meta.yaml` (`tests/test_dependencies.py` enforces exact alignment).
- **Packaging:** Update `MANIFEST.in` (or `[tool.check-manifest]` in `pyproject.toml`) when adding new non-Python files (`*.md` at repo root is already included).
