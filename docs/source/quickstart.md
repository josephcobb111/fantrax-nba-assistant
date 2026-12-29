# Quick Start

## Install

Create a virtual environment with Python 3.10+ and install from git:

```bash
pip install git+ssh://git@github.com/josephcobb111/fantrax-nba-assistant.git
```

Or install locally in editable mode:

```bash
pip install -e ".[dev]"
```

## Configure

```bash
cp .env.example .env
cp config.example.yaml config.yaml
```

Set `FANTRAX_LEAGUE_ID` and either `FANTRAX_API_KEY` (official Fantrax Developer API) or `FANTRAX_COOKIE` (browser session cookie fallback) in `.env`, then verify access and locate your team ID:

```bash
fantrax-nba doctor
```

Update `FANTRAX_TEAM_ID` (or `FANTRAX_TEAM_NAME`) and notification settings (`NOTIFY_CHANNEL=imessage` or `twilio`) in `.env`, and match your league's points scoring weights and `target_roster` in `config.yaml`.

## Common Workflows

```bash
fantrax-nba validate-scoring                                  # Verify Fantrax weights & FP/G match
fantrax-nba lineup-check --dry-run                            # Audit upcoming daily lineups
fantrax-nba injury-check --dry-run                            # Preview NBA injury alerts
fantrax-nba volatility --roster-only                          # Floor/ceiling/CV% for your roster
fantrax-nba trade-check --give "A,B" --get "C,D" --counters   # Evaluate a trade & strict-upgrade counters
fantrax-nba balance-check                                     # 28-day return-date-aware positional balance sim
fantrax-nba run-all --always-notify                           # Weekly lineup heartbeat + injury scan
```
