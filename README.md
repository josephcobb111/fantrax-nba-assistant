# Fantrax NBA Assistant

A Python assistant for **Fantrax Fantasy Basketball Points Leagues** that:
1. **Scans your lineup** weekly (or daily) to spot high-scoring players sitting on your bench, position-compatible starter upgrades based on recent fantasy PPG × upcoming NBA games, injured starters, and healthy players left on IR.
2. **Monitors NBA injury updates** and texts you via **macOS iMessage** (zero extra accounts) or **Twilio SMS** whenever a rostered player's status changes—without spamming duplicate alerts.

> **Note:** Fantrax's API is read-only, so this assistant advises and alerts you while you make the final lineup moves in the Fantrax app/site.

---

## Quick Start

### 1. Create a virtual environment and install

```bash
cd ~/workspace/repositories/fantrax-nba-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure your league and notifications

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

### 3. Set up iMessage (easiest on Mac) or Twilio SMS

**Option A — macOS iMessage (recommended on Mac, free & no carrier registration):**
1. Ensure **Messages.app** is signed into iMessage on your Mac.
2. In `.env`, set:
   ```env
   NOTIFY_CHANNEL=imessage
   IMESSAGE_RECIPIENT=+15551234567
   ```
3. Run `fantrax-nba test-notify`. macOS may prompt you once to allow Terminal to control Messages (`System Settings -> Privacy & Security -> Automation`).

**Option B — Twilio SMS (works on Linux / GitHub Actions too):**
Set `NOTIFY_CHANNEL=twilio` and fill in `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, and `TWILIO_TO_NUMBER` in `.env`.

---

## Usage

```bash
# Check Fantrax access and list teams in your league
fantrax-nba doctor

# Dry-run a weekly lineup audit (prints to terminal without texting)
fantrax-nba lineup-check --dry-run

# Run a lineup audit and text you if any swaps or injured starters are found
fantrax-nba lineup-check

# Check for NBA injury status changes on your roster (stateful, alerts only on changes)
fantrax-nba injury-check

# Run both lineup audit and injury check
fantrax-nba run-all
```

---

## Automate Weekly on macOS (`launchd`)

1. Copy the template plist and adjust paths/schedule if desired:
   ```bash
   mkdir -p logs
   cp scripts/com.fantrax.nba-assistant.plist.example ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
   ```
2. Load the schedule (defaults to every Monday at 9:00 AM):
   ```bash
   launchctl load ~/Library/LaunchAgents/com.fantrax.nba-assistant.weekly.plist
   ```

You can duplicate the plist with `injury-check` and `StartInterval` (e.g., `3600` for hourly checks) for near-real-time NBA injury texts.

---

## Development & Tests

```bash
pytest
```
