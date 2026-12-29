"""Configuration loading from .env and config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml
from dotenv import load_dotenv

DEFAULT_SCORING: dict[str, float] = {
    "PTS": 0.66,
    "REB": 1.0,
    "OREB": 1.0,
    "AST": 2.0,
    "STL": 5.0,
    "BLK": 4.0,
    "TOV": -2.0,
    "FG3M": 2.0,
    "FGM": 2.0,
    "FGA": -1.0,
    "FTM": 0.75,
    "FTA": 0.0,
    "2DO": 4.0,
    "3D": 5.0,
    "4D": 10.0,
    "TF": -2.0,
    "FF": -2.0,
    "EJ": -3.0,
}

DEFAULT_TARGET_ROSTER: dict[str, int] = {
    "G": 6,
    "F": 6,
    "C": 3,
}

# Accept common Fantrax short aliases in config.yaml (e.g. ST -> STL, TO -> TOV, 3PTM -> FG3M)
SCORING_KEY_ALIASES: dict[str, str] = {
    "ST": "STL",
    "TO": "TOV",
    "3PTM": "FG3M",
    "3PM": "FG3M",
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
    min_daily_fppg_upgrade: float = 2.0
    high_scorer_fppg_threshold: float = 30.0
    validation_tolerance_fppg: float = 0.5
    fppg_source: str = "recent"  # recent | season | fantrax
    balance_window_days: int = 28
    target_roster: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TARGET_ROSTER))
    nba_season: str = ""

    def resolved_season(self, today: date | None = None) -> str:
        """Return the configured NBA season or auto-detect the current season."""
        return self.nba_season.strip() or default_nba_season(today)


@dataclass(frozen=True)
class NotificationConfig:
    """Notification channel and credentials loaded from environment variables."""

    channel: str = "imessage"  # imessage | email | twilio | console
    imessage_recipient: str = ""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""
    email_subject_prefix: str = "[Fantrax NBA]"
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
        canonical = SCORING_KEY_ALIASES.get(str(key).upper(), str(key).upper())
        scoring[canonical] = float(value)

    analysis_raw = yaml_data.get("analysis") or {}
    target_roster = dict(DEFAULT_TARGET_ROSTER)
    if isinstance(analysis_raw.get("target_roster"), dict):
        target_roster = {str(k).upper(): int(v) for k, v in analysis_raw["target_roster"].items()}

    analysis = AnalysisConfig(
        lookback_games=int(analysis_raw.get("lookback_games", 14)),
        schedule_window_days=int(analysis_raw.get("schedule_window_days", 7)),
        min_bench_upgrade_points=float(analysis_raw.get("min_bench_upgrade_points", 10.0)),
        min_daily_fppg_upgrade=float(analysis_raw.get("min_daily_fppg_upgrade", 2.0)),
        high_scorer_fppg_threshold=float(analysis_raw.get("high_scorer_fppg_threshold", 30.0)),
        validation_tolerance_fppg=float(analysis_raw.get("validation_tolerance_fppg", 0.5)),
        fppg_source=str(analysis_raw.get("fppg_source", "recent") or "recent").strip().lower(),
        balance_window_days=int(analysis_raw.get("balance_window_days", 28)),
        target_roster=target_roster,
        nba_season=str(analysis_raw.get("nba_season", "") or ""),
    )

    state_raw = yaml_data.get("state") or {}
    injury_state_path = Path(state_raw.get("injury_state_path", "state/injury_state.json"))

    smtp_port_raw = os.getenv("SMTP_PORT", "").strip()
    smtp_port = int(smtp_port_raw) if smtp_port_raw else 587
    smtp_host = os.getenv("SMTP_HOST", "").strip() or "smtp.gmail.com"
    smtp_username = os.getenv("SMTP_USERNAME", "").strip()
    email_from = os.getenv("EMAIL_FROM", "").strip() or smtp_username
    email_to = os.getenv("EMAIL_TO", "").strip() or smtp_username
    email_subject_prefix = os.getenv("EMAIL_SUBJECT_PREFIX", "").strip() or "[Fantrax NBA]"

    notifications = NotificationConfig(
        channel=os.getenv("NOTIFY_CHANNEL", "imessage").strip().lower(),
        imessage_recipient=os.getenv("IMESSAGE_RECIPIENT", "").strip(),
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        smtp_username=smtp_username,
        smtp_password=os.getenv("SMTP_PASSWORD", "").strip(),
        email_from=email_from,
        email_to=email_to,
        email_subject_prefix=email_subject_prefix,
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
