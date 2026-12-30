# Changelog

## 0.1.0

Initial release of `fantrax_nba_assistant`:

* **Dual-Mode Fantrax Client (`fantrax.py`):** Supports the official Fantrax Developer API (`fxea/general` with `FANTRAX_API_KEY`) and automatic fallback to the internal web API (`fxpa/req` with `FANTRAX_COOKIE`), including exact `period_date` mapping, league scoring-weight inspection, and UTF-8 mojibake repair.
* **Daily & Weekly Lineup Auditor (`lineup-check`):** Day-by-day bipartite slot matching aligned to each Fantrax scoring period's exact NBA schedule date; flags open active slots, injured or non-playing starters (only when a healthy playing bench replacement exists), and higher-FP/G bench upgrades.
* **Stateful NBA Injury Monitor (`injury-check`, `run-all`):** Tracks ESPN NBA injury updates with delta-only Email (SMTP/Gmail), macOS iMessage, or Twilio SMS alerts and deduplicated auth-expiry notifications.
* **Dual Scoring Validation & Volatility (`validate-scoring`, `volatility`):** Validates league scoring weights and compares manual `nba_api` `LeagueGameLog` scoring (including `OREB` and mutually exclusive `2DO`/`3D`/`4D` bonuses) against Fantrax `FP/G`, plus floor/ceiling/CV% summaries and CSV export.
* **Trade Assessor (`trade-check`):** Evaluates multi-player trades with league-exact scoring, volatility, injury risk, positional impact, real waiver-wire pickup or drop suggestions for uneven deals, and strict-upgrade counter-offers (`--counters`).
* **Positional Roster Balance Simulator (`balance-check`):** Return-date-aware multi-week optimal daily lineup simulation quantifying bench overflow, leave-one-out marginal FP/week, IR activation/drop timelines (`--drop`, `--steady-state`, `--include-ir`), and counterfactual position-rebalance impact.
* **Rest-of-Season Matchup & Playoff Simulator (`season-sim`):** Simulates every remaining regular-season matchup across all teams using ESPN injury return dates, optimal daily lineups, H2H + League Median projections, win probabilities, projected final standings & biggest movers, league streaming activity profiles (`--model-streaming`), and roster-upgrade sensitivity.
* **Waiver-Wire Streaming Optimizer (`stream-finder`):** Maps exact open active slot-days for the target matchup period, enforces a dynamic waiver-cutline keeper guard (`--max-drop-fppg`), ranks healthy waiver pickups by net usable points added, and builds an optimal multi-slot / multi-add streaming chain (`--slots`, `--adds`).
* **Long-Term Waiver Wire Talent Hunter (`waiver-hunter`):** Scans unrostered NBA players for minutes/role surges, hot ramps, elite per-minute production, teammate-injury usage bumps, Fantrax `%Ros` trending adds & widely-rostered steals, positional upgrades, and injured stashes returning soon, paired with exact drop suggestions and 28-day simulated `+FP/wk` gain.
* **Win-Win Trade Proposal Finder (`trade-finder`):** Scans all league opponents for realistic `2-for-1` consolidations, `1-for-1` positional rebalances, and `2-for-2` deals using exact 28-day optimal daily lineup simulation for both teams (`--type`, `--keep`, `--team`, `--min-opp-gain`).
* **Automation & Packaging:** `cookiecutter-pypackage` structure, Sphinx + MyST docs, and macOS `launchd` templates for weekly lineup heartbeats and periodic injury monitoring.
