from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class LeagueConfig(BaseModel):
    id: str
    name: str
    country: str
    sport: str = ""
    tier: str = "non_major"  # "non_major" | "major"
    enabled: bool = True
    promotion_spots: int = 2
    playoff_cutoff: int = 6
    relegation_spots: int = 3
    has_relegation: bool = True
    fduk_code: str | None = None
    espn_slug: str | None = None
    espn_groups: str | None = None
    exclude_power_conferences: list[str] = Field(default_factory=list)
    openligadb_shortcut: str | None = None
    hockeytech_client: str | None = None
    kambi_terms: list[str] = Field(default_factory=list)
    odds_api_key: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    telegram_bot_token: str
    telegram_channel_id: int
    telegram_channel_username: str = "@your_channel_username"
    telegram_admin_id: int

    the_odds_api_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3-flash-preview"
    nvidia_api_key: str = ""
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_fallback_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"

    bot_timezone: str = "Africa/Lagos"
    daily_settle_cron: str = "07:00"
    daily_scan_cron: str = "09:00"
    default_publish_mode: str = "AUTO"  # AUTO | REVIEW | PAUSED

    database_path: str = "data/sports_tips.db"
    log_dir: str = "logs"

    @property
    def abs_database_path(self) -> Path:
        p = Path(self.database_path)
        return p if p.is_absolute() else (ROOT_DIR / p)

    @property
    def abs_log_dir(self) -> Path:
        p = Path(self.log_dir)
        return p if p.is_absolute() else (ROOT_DIR / p)


def load_leagues_config(path: Path | None = None) -> list[LeagueConfig]:
    cfg_path = path or (ROOT_DIR / "config" / "leagues.yaml")
    raw: dict[str, list[dict[str, Any]]] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    leagues: list[LeagueConfig] = []
    for sport_key in ("soccer", "hockey", "basketball", "tennis", "handball", "volleyball"):
        for item in raw.get(sport_key, []):
            leagues.append(LeagueConfig(**item, sport=sport_key))
    return leagues


def load_thresholds_config(path: Path | None = None, data_dir: Path | None = None) -> dict[str, Any]:
    cfg_path = path or (ROOT_DIR / "config" / "thresholds.yaml")
    base = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    ov_dir = data_dir or (ROOT_DIR / "data")
    ov_path = ov_dir / "learned_overrides.yaml"
    if ov_path.exists():
        try:
            from src.agent.overrides import deep_merge
            ov = yaml.safe_load(ov_path.read_text(encoding="utf-8")) or {}
            if isinstance(ov, dict) and isinstance(ov.get("thresholds"), dict):
                base = deep_merge(base, ov["thresholds"])
        except Exception:
            pass
    return base


def get_settings() -> Settings:
    return Settings()
