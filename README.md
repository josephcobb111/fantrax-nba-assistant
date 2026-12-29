# fantrax_nba_assistant

[![image](https://img.shields.io/badge/python-3.10+-green.svg)](https://www.python.org)
[![image](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python assistant for **Fantrax Fantasy Basketball Points Leagues** that:
1. **Scans your lineup** weekly (or daily) to spot high-scoring players sitting on your bench, position-compatible starter upgrades based on recent fantasy PPG × upcoming NBA games, injured starters, and healthy players left on IR.
2. **Monitors NBA injury updates** and texts you via **macOS iMessage** (zero extra accounts) or **Twilio SMS** whenever a rostered player's status changes—without spamming duplicate alerts.

> **Note:** Fantrax's API is read-only, so this assistant advises and alerts you while you make the final lineup moves in the Fantrax app/site.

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

### Configure your league and notifications

```bash
cp .env.example .env
cp config.example.yaml config.yaml
```

1. Open `.env` and set `FANTRAX_LEAGUE_ID` (from your Fantrax URL: `https://www.fantrax.com/fantasy/league/<LEAGUE_ID>/home`).
2. Run the diagnostic check to see whether your league is public or private and list all teams:

```bash
fantrax-nba doctor
```

* **If your league is public:** copy your `FANTRAX_TEAM_ID` (or `FANTRAX_TEAM_NAME`) from the output into `.env`.
* **If your league is private:** either ask your commissioner to enable public viewing (`Commissioner -> League Setup -> Misc`), or copy the `Cookie` header from a logged-in Fantrax browser session into `FANTRAX_COOKIE` in `.env`.

3. Edit `config.yaml` to match your league's exact points scoring weights (`PTS`, `REB`, `AST`, `STL`, `BLK`, `TOV`, `FG3M`, etc.).

### Set up iMessage (easiest on Mac) or Twilio SMS

* **macOS iMessage (recommended on Mac):** Set `NOTIFY_CHANNEL=imessage` and `IMESSAGE_RECIPIENT=+15551234567` in `.env`, then run `fantrax-nba test-notify`.
* **Twilio SMS:** Set `NOTIFY_CHANNEL=twilio` and fill in `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, and `TWILIO_TO_NUMBER` in `.env`.

### Usage

```bash
fantrax-nba doctor                   # Check Fantrax access and list teams
fantrax-nba lineup-check --dry-run   # Preview weekly lineup scan in terminal
fantrax-nba lineup-check             # Scan lineup and send alert if needed
fantrax-nba injury-check             # Alert on new NBA injury status changes
fantrax-nba run-all                  # Run both lineup and injury checks
```

### Automate Weekly on macOS (`launchd`)

```bash
mkdir -p logs
cp scripts/com.fantrax.nba-assistant.plist.example ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
launchctl load ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
```

---

## Documentation

Full documentation is available in [docs/README.md](docs/README.md) and on [GitHub Pages](https://github.com/josephcobb111/fantrax-nba-assistant/build/html/index.html). Build locally with:

```bash
make sphinx
```

## Bugs / Requests

Please use the [GitHub issue tracker](https://github.com/josephcobb111/fantrax-nba-assistant/issues) to submit bugs or request features.

## Changelog

Consult the [Changelog](CHANGELOG.md) for the latest release information.
