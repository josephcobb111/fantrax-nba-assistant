"""Configuration loading from .env and config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml
from dotenv import load_dotenv

DEFAULT_SCORING: dict[str, float] = {
    "PTS": 1.0,
    "REB": 1.2,
    "AST": 1.5,
    "STL": 3.0,
    "BLK": 3.0,
    "TOV": -1.0,
    "FG3M": 0.5,
    "FGM": 0.0,
    "FGA": 0.0,
    "FTM": 0.0,
    "FTA": 0.0,
}


def default_nba_season(today: date | None = None) -> str:
    """Return the current NBA season string (e.g. '2026-27' for Dec 2026)."""
    today = today or date.today()
    # NBA regular season runs Oct -> June
    start_year = today.year if today.month >= 10 else today.year - 1
    end_suffix = str((start_year + 1) % 100).zfill(2)
    return f"{start_year}-{end_suffix}"


@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters controlling recent stats lookback, schedule window, and alert thresholds."""

    lookback_games: int = 14
    schedule_window_days: int = 7
    min_bench_upgrade_points: float = 10.0
    high_scorer_fppg_threshold: float = 30.0
    nba_season: str = ""

    def resolved_season(self, today: date | None = None) -> str:
        """Return the configured NBA season or auto-detect the current season."""
        return self.nba_season.strip() or default_nba_season(today)


@dataclass(frozen=True)
class NotificationConfig:
    """Notification channel and credentials loaded from environment variables."""

    channel: str = "imessage"  # imessage | twilio | console
    imessage_recipient: str = ""
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""
    twilio_to_number: str = ""


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    league_id: str
    api_key: str = ""
    team_id: str = ""
    team_name: str = ""
    fantrax_cookie: str = ""
    scoring: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SCORING))
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    notifications: NotificationConfig = field(default_factory=NotificationConfig)
    injury_state_path: Path = Path("state/injury_state.json")


def load_config(
    config_path: str | Path | None = None,
    env_path: str | Path | None = None,
) -> AppConfig:
    """Load application config from .env environment variables and YAML config."""
    if env_path:
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)

    yaml_data: dict = {}
    candidate_paths: list[Path] = []
    if config_path:
        candidate_paths.append(Path(config_path))
    else:
        candidate_paths.extend([Path("config.yaml"), Path("config.example.yaml")])

    for path in candidate_paths:
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                yaml_data = yaml.safe_load(fh) or {}
            break

    scoring = dict(DEFAULT_SCORING)
    for key, value in (yaml_data.get("scoring") or {}).items():
        scoring[str(key).upper()] = float(value)

    analysis_raw = yaml_data.get("analysis") or {}
    analysis = AnalysisConfig(
        lookback_games=int(analysis_raw.get("lookback_games", 14)),
        schedule_window_days=int(analysis_raw.get("schedule_window_days", 7)),
        min_bench_upgrade_points=float(analysis_raw.get("min_bench_upgrade_points", 10.0)),
        high_scorer_fppg_threshold=float(analysis_raw.get("high_scorer_fppg_threshold", 30.0)),
        nba_season=str(analysis_raw.get("nba_season", "") or ""),
    )

    state_raw = yaml_data.get("state") or {}
    injury_state_path = Path(state_raw.get("injury_state_path", "state/injury_state.json"))

    notifications = NotificationConfig(
        channel=os.getenv("NOTIFY_CHANNEL", "imessage").strip().lower(),
        imessage_recipient=os.getenv("IMESSAGE_RECIPIENT", "").strip(),
        twilio_account_sid=os.getenv("TWILIO_ACCOUNT_SID", "").strip(),
        twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", "").strip(),
        twilio_from_number=os.getenv("TWILIO_FROM_NUMBER", "").strip(),
        twilio_to_number=os.getenv("TWILIO_TO_NUMBER", "").strip(),
    )

    return AppConfig(
        league_id=os.getenv("FANTRAX_LEAGUE_ID", "").strip(),
        api_key=os.getenv("FANTRAX_API_KEY", "").strip(),
        team_id=os.getenv("FANTRAX_TEAM_ID", "").strip(),
        team_name=os.getenv("FANTRAX_TEAM_NAME", "").strip(),
        fantrax_cookie=os.getenv("FANTRAX_COOKIE", "").strip(),
        scoring=scoring,
        analysis=analysis,
        notifications=notifications,
        injury_state_path=injury_state_path,
    )
