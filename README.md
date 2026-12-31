# fantrax_nba_assistant

[![image](https://img.shields.io/badge/python-3.10+-green.svg)](https://www.python.org)
[![image](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python CLI and analytics assistant for **Fantrax Fantasy Basketball (NBA) Points Leagues** that:

1. **Audits your daily lineups over the upcoming week** (`lineup-check`) to catch Fantrax auto-roster blind spots—empty active slots, injured or non-playing starters when a healthy playing bench replacement exists, and lower-FP/G starters ahead of higher-scoring position-compatible bench players (using exact bipartite slot matching and period-date-aligned NBA schedules).
2. **Monitors NBA injury updates** (`injury-check`) via ESPN's live injury feed and alerts you over **Email (SMTP / Gmail)**, **macOS iMessage** (zero extra accounts), or **Twilio SMS** whenever a rostered player's status changes—with stateful deduplication and one-time auth-expiry alerts.
3. **Dual-validates your league's custom scoring** (`validate-scoring`) by checking Fantrax's official scoring weights and comparing manual `nba_api` game-log FP/G (including `OREB` and mutually exclusive `2DO`/`3D`/`4D` bonuses) against Fantrax's reported `FP/G`.
4. **Computes player mean, median (50th percentile), floor, ceiling, and volatility** (`volatility`) across the NBA or filtered to your roster, with optional CSV export.
5. **Evaluates proposed trades** (`trade-check`) using your league's exact scoring (season/recent averages and 50th-percentile medians), volatility, injury risk, positional impact, real waiver-wire pickup or drop suggestions for uneven deals (e.g., 3-for-2 or 2-for-1), and strict-upgrade counter-offer suggestions (`--counters`).
6. **Simulates multi-week positional roster balance** (`balance-check`) using a return-date-aware optimal daily lineup solver to quantify bench overflow (FP/week left on the table), leave-one-out marginal player value, IR activation/drop timelines, and counterfactual position-rebalance gains (including the breakeven FP/G "positional tax" and best available waiver swap).
7. **Simulates remaining regular-season matchups & playoff race** (`season-sim`) across all teams with ESPN injury return dates, optimal daily lineups, H2H + League Median projections, win probabilities, projected final standings & biggest movers, league streaming activity profiles (with optional `--model-streaming` lift), and roster-upgrade sensitivity (`+10` to `+100 FP/wk`).
8. **Optimizes weekly waiver-wire streaming** (`stream-finder`) by mapping your exact open active slot-days (`4G / 4F / 2C`), enforcing a dynamic waiver-wire drop guard to protect keepers, ranking healthy free agents by **net usable points added**, and computing an exact dynamic-programming multi-slot / multi-add streaming chain (`--slots`, `--adds`).
9. **Hunts long-term waiver-wire adds** (`waiver-hunter`) across 8 signals—minutes/role surges (`L5` vs. season), hot ramps (verified by median), elite per-minute producers, teammate-injury usage bumps, Fantrax `%Ros` trending adds & widely-rostered steals, positional needs, and injured players returning soon—paired with exact drop suggestions and 28-day schedule-adjusted weekly gain (`+FP/wk`).
10. **Generates realistic win-win trade proposals** (`trade-finder`) by scanning all opponents for `2-for-1` consolidations (accounting for your waiver fill and the opponent's drop), `1-for-1` positional rebalances, and `2-for-2` deals where **both** teams gain (or stay fair) under exact 28-day optimal daily lineup simulation (`4G / 4F / 2C`).

> **Note:** Fantrax's API is read-only, so this assistant advises and alerts you while you make the final roster moves in the Fantrax app/site.

---

## Quick Start

Create a virtual environment with Python 3.10+ and install:

```bash
pip install -e ".[dev]"
```

Or install directly from GitHub:

```bash
pip install git+ssh://git@github.com/josephcobb111/fantrax-nba-assistant.git
```

### 1. Configure your league and authentication

```bash
cp .env.example .env
cp config.example.yaml config.yaml
```

1. Open `.env` and set `FANTRAX_LEAGUE_ID` (from your Fantrax URL: `https://www.fantrax.com/fantasy/league/<LEAGUE_ID>/home`).
2. Authenticate using **either** (or both):
   * **Fantrax Developer API key (recommended):** Request a free key at https://www.fantrax.com/developer and set `FANTRAX_API_KEY` in `.env`. Enables league scoring-weight validation, exact period dates, position limits, and league-wide rosters without expiring cookies.
   * **Browser cookie (immediate fallback / FP/G validation):** Log into `fantrax.com`, open DevTools → **Network**, click any `req?leagueId=...` request, and paste the `Cookie` request header value into `FANTRAX_COOKIE` in `.env`. Also used by `validate-scoring` to compare Fantrax's reported `FP/G` column.
3. Run the diagnostic check to verify access and list all teams:

```bash
fantrax-nba doctor
```

4. Copy your `FANTRAX_TEAM_ID` (or `FANTRAX_TEAM_NAME`) into `.env`, and edit `config.yaml` to match your league's exact points scoring weights (`PTS`, `REB`, `OREB`, `AST`, `STL`, `BLK`, `TOV`, `FG3M`, `FGM`, `FGA`, `FTM`, `2DO`, `3D`, `4D`, `TF`, `FF`, `EJ`) and `target_roster` (e.g., `G: 6, F: 6, C: 3`).

### 2. Set up notifications (Email, macOS iMessage, or Twilio SMS)

* **Email via SMTP (recommended for cloud / GitHub Actions):** Set `NOTIFY_CHANNEL=email`, `SMTP_USERNAME=you@gmail.com`, and `SMTP_PASSWORD=<16-char Gmail App Password>` in `.env` (defaults to `smtp.gmail.com:587` and sends to `SMTP_USERNAME` unless `EMAIL_TO` is set), then run `fantrax-nba test-notify`.
* **macOS iMessage (easiest for local Mac alerts):** Set `NOTIFY_CHANNEL=imessage` and `IMESSAGE_RECIPIENT=+15551234567` (or Apple ID email) in `.env`, then run `fantrax-nba test-notify`.
* **Twilio SMS:** Set `NOTIFY_CHANNEL=twilio` and fill in `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, and `TWILIO_TO_NUMBER` in `.env`.

---

## CLI Reference

Global options (before subcommand): `--config path/to/config.yaml`, `--env path/to/.env`.

```bash
# Diagnostics & Notifications
fantrax-nba doctor                                  # Verify Fantrax access & list league teams
fantrax-nba test-notify                             # Send a test iMessage / SMS

# Scoring Validation & Volatility
fantrax-nba validate-scoring [--tolerance 0.5]      # Verify Fantrax weights & dual-validate FP/G
fantrax-nba volatility [--roster-only] [--min-games 10] [--top 25] [--output summary.csv]

# Daily/Weekly Lineup Audit & Injury Monitoring
fantrax-nba lineup-check --dry-run                  # Preview day-by-day lineup audit in terminal
fantrax-nba lineup-check [--days 7] [--period N] [--always-notify]
fantrax-nba injury-check [--dry-run] [--alert-all-first-run]
fantrax-nba run-all --always-notify                 # Weekly lineup heartbeat + injury check

# Trade Assessment (Isolation Stats + Roster & Schedule Context)
fantrax-nba trade-check --give "Harden,Harper" --get "Siakam,Herro" [--counters] [--days 28] [--fppg-source blended|recent|season] [--no-sim] [--replacement-fppg 30.0]

# Roster Positional-Balance Simulation
fantrax-nba balance-check                           # 28d return-date-aware sim (activates IR & drops on return date)
fantrax-nba balance-check --drop "Vucevic"          # Test dropping a specific player when IR returns
fantrax-nba balance-check --steady-state --include-ir  # Fixed Day-1 roster simulation ignoring return dates
fantrax-nba balance-check [--days 28] [--fppg-source recent|season|fantrax]

# Rest-of-Season Matchup & Playoff Simulation
fantrax-nba season-sim                              # Simulate all remaining regular-season matchups, standings & movers
fantrax-nba season-sim --model-streaming            # Fold manager streaming lift (from claim history) into projected scores
fantrax-nba season-sim [--fppg-source blended|recent|season] [--playoff-spots 6] [--close-margin 50] [--drop "Player"]

# 6-Team Playoff Bracket Forecast (Top-2 Byes, Periods 19-21)
fantrax-nba playoff-sim                             # Forecast Round 1-3, title odds & Seed #1..#6 sensitivity table
fantrax-nba playoff-sim --seed-source current       # Simulate bracket using current standings instead of projected final seeds
fantrax-nba playoff-sim --model-streaming           # Fold manager waiver-streaming lift into 14-day playoff rounds
fantrax-nba playoff-sim [--seeds "T1,T2,T3,T4,T5,T6"] [--playoff-periods 19,20,21] [--fppg-source blended|recent|season]

# Waiver-Wire Streaming Optimizer
fantrax-nba stream-finder                           # Map open active slot-days & top streamers within remaining weekly claims
fantrax-nba stream-finder --reserve-claims 1        # Reserve extra weekly claims on top of auto-detected pending claims
fantrax-nba stream-finder --slots 2 --adds 4        # Optimize 2 concurrent streaming spots across 4 weekly adds
fantrax-nba stream-finder --period 12 --adds 3      # Plan a 3-add streaming chain for an upcoming scoring period
fantrax-nba stream-finder [--drop "Vucevic,Fears"] [--max-drop-fppg 28] [--claims-remaining 2] [--ignore-pending] [--pos F]

# Long-Term Waiver Wire Talent Hunter
fantrax-nba waiver-hunter                           # Hunt role surges, ramps, usage bumps, value adds & injury stashes
fantrax-nba waiver-hunter [--category all|breakout|role|injury|value|trending] [--pos F] [--drop "Vucevic"] [--days 28]

# Win-Win Trade Proposal Finder
fantrax-nba trade-finder                            # Scan all opponents for 2-for-1, 1-for-1 & 2-for-2 weekly-gain trades
fantrax-nba trade-finder --type 2-for-1 --keep "Edwards,Towns,Haliburton"  # Consolidation offers protecting core stars
fantrax-nba trade-finder [--team "Buddies"] [--min-my-gain 10] [--min-opp-gain 0] [--fppg-source blended|recent|season]
```

---

## Automate in the Cloud via GitHub Actions (Recommended — runs while your computer is off)

Two scheduled GitHub Actions workflows are included in `.github/workflows/`:

1. **Injury Monitor (`.github/workflows/injury-check.yml`):** Runs every **15 minutes** during NBA pre-tipoff/game windows (daily 3–11 PM EST + weekend matinees) and every **3 hours** off-hours, persists `state/injury_state.json` via GitHub Actions Cache (nothing committed to the repo), and emails you only when a rostered player's injury status changes.
2. **Weekly Lineup Check (`.github/workflows/weekly-lineup.yml`):** Runs every **Monday at 14:00 UTC** (9:00 AM EST / 10:00 AM EDT) and emails a weekly lineup audit (`--always-notify`).

### Setup (Settings → Secrets and variables → Actions → New repository secret)

Add these **required** secrets:

| Secret | Value |
| --- | --- |
| `FANTRAX_LEAGUE_ID` | Your Fantrax league ID |
| `FANTRAX_API_KEY` | Your Fantrax Developer API key |
| `FANTRAX_TEAM_ID` | Your Fantrax team ID (or set `FANTRAX_TEAM_NAME`) |
| `SMTP_USERNAME` | Your Gmail address (e.g. `you@gmail.com`) |
| `SMTP_PASSWORD` | Your 16-character [Google App Password](https://myaccount.google.com/apppasswords) |

Optional secrets (only needed if overriding defaults): `EMAIL_TO` (defaults to `SMTP_USERNAME`), `EMAIL_FROM`, `SMTP_HOST` (default `smtp.gmail.com`), `SMTP_PORT` (default `587`), `EMAIL_SUBJECT_PREFIX` (default `[Fantrax NBA]`), `FANTRAX_COOKIE`, and `CONFIG_YAML` (full YAML override if your scoring differs from `config.example.yaml`).

Test anytime from the **Actions** tab → select a workflow → **Run workflow** (with optional `dry_run` checkbox).

---

## Automate Locally on macOS (`launchd`)

Two example `launchd` templates are provided in `scripts/`:

1. **Weekly lineup heartbeat + injury scan** (Mondays at 9:00 AM): `scripts/com.fantrax.nba-assistant.plist.example`
2. **Periodic injury monitor** (every 2 hours, alerts only on status changes): `scripts/com.fantrax.nba-assistant.injuries.plist.example`

Edit the paths inside the `.plist` files to match your local repository and `.venv`, then load them:

```bash
mkdir -p logs
cp scripts/com.fantrax.nba-assistant.plist.example ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
cp scripts/com.fantrax.nba-assistant.injuries.plist.example ~/Library/LaunchAgents/com.fantrax.nba-assistant.injuries.plist
# Edit /path/to/fantrax-nba-assistant in both copied plist files, then:
launchctl load ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
launchctl load ~/Library/LaunchAgents/com.fantrax.nba-assistant.injuries.plist
```

Check status or stop a schedule anytime:

```bash
launchctl list | grep fantrax
launchctl unload ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
launchctl unload ~/Library/LaunchAgents/com.fantrax.nba-assistant.injuries.plist
```

---

## Documentation & Development

* Agent & architecture guide: [AGENTS.md](AGENTS.md)
* Full Sphinx documentation: [docs/README.md](docs/README.md) — build locally with `make sphinx`
* Run tests: `pytest -o addopts="-vv -ra"` (or `pytest` with `pytest-cov` installed)
* Bugs / feature requests: [GitHub issue tracker](https://github.com/josephcobb111/fantrax-nba-assistant/issues)
* Release history: [CHANGELOG.md](CHANGELOG.md)
