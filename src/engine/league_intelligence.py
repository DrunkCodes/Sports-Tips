from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.config import ROOT_DIR, LeagueConfig
from src.db.models import MatchRecord


class LeagueDNA(BaseModel):
    league_id: str = ""
    sport: str = "soccer"
    season_games_per_team: int = 38
    early_season_rounds: int = 6
    run_in_rounds_remaining: int = 8
    winter_congestion: bool = False
    home_advantage_mult: float = 1.00
    tempo_mult: float = 1.00
    card_strictness_mult: float = 1.00
    fatigue_sensitivity_mult: float = 1.00
    standings_urgency_mult: float = 1.00
    top_heavy_cliff: bool = False
    block_under_locks: bool = False
    allowed_markets: list[str] = Field(default_factory=list)
    blocked_markets: list[str] = Field(default_factory=list)
    notes: str = ""

    def is_market_permitted(self, market_code: str, archetype: str = "") -> bool:
        if self.block_under_locks and archetype == "lock_under":
            return False
        if self.blocked_markets and market_code in self.blocked_markets:
            return False
        if self.allowed_markets and market_code not in self.allowed_markets:
            return False
        return True


@dataclass
class SeasonPhaseContext:
    phase: str                  # EARLY_SEASON | MID_SEASON | WINTER_CONGESTION | RUN_IN | POST_BREAK_RUST
    median_played: float
    season_progress: float      # 0.0 .. 1.0
    effective_shrinkage_k: float
    urgency_scale: float        # Scales table-cutoff motivation impact
    fatigue_scale: float        # Scales rest/travel fatigue impact
    trust_adjustment: int       # Small conservative adjustment (e.g. -3 in early season, +0 mid-season)
    days_since_last_league_game: float


def load_league_profiles(
    leagues: list[LeagueConfig],
    path: Path | None = None,
    data_dir: Path | None = None,
) -> dict[str, LeagueDNA]:
    cfg_path = path or (ROOT_DIR / "config" / "league_profiles.yaml")
    if not cfg_path.exists():
        return {lg.id: LeagueDNA(league_id=lg.id, sport=lg.sport) for lg in leagues}

    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    defaults_by_sport: dict[str, dict[str, Any]] = raw.get("defaults") or {}
    league_overrides: dict[str, dict[str, Any]] = raw.get("leagues") or {}

    learned_lg_overrides: dict[str, dict[str, Any]] = {}
    ov_path = (data_dir or (ROOT_DIR / "data")) / "learned_overrides.yaml"
    if ov_path.exists():
        try:
            ov = yaml.safe_load(ov_path.read_text(encoding="utf-8")) or {}
            if isinstance(ov, dict) and isinstance(ov.get("league_profiles"), dict):
                learned_lg_overrides = ov["league_profiles"]
        except Exception:
            pass

    profiles: dict[str, LeagueDNA] = {}
    for lg in leagues:
        merged: dict[str, Any] = dict(defaults_by_sport.get(lg.sport) or {})
        merged.update(league_overrides.get(lg.id) or {})
        l_ov = learned_lg_overrides.get(lg.id) or {}
        if l_ov:
            # Merge blocked_markets additively instead of wiping base blocks
            base_blocked = list(merged.get("blocked_markets") or [])
            merged.update(l_ov)
            if "blocked_markets" in l_ov:
                merged["blocked_markets"] = sorted(set(base_blocked + list(l_ov["blocked_markets"] or [])))
        merged["league_id"] = lg.id
        merged["sport"] = lg.sport
        profiles[lg.id] = LeagueDNA(**merged)
    return profiles


def compute_season_phase(
    dna: LeagueDNA,
    completed_matches: list[MatchRecord],
    as_of_utc: datetime,
    base_shrinkage_k: float = 4.0,
) -> SeasonPhaseContext:
    """
    Detect where this league sits in its season calendar so the engine adapts automatically:
      - EARLY_SEASON: heavier Bayes shrinkage, dampen table urgency, slightly stricter trust bar.
      - POST_BREAK_RUST: league returning from >=12-day international/winter break -> extra shrinkage.
      - WINTER_CONGESTION: UK/Euro festive period (Dec 15 - Jan 10) -> elevated fatigue weight.
      - RUN_IN: final stretch of season -> peak table cutoff motivation & sharper team identity.
      - MID_SEASON: standard baseline.
    """
    if as_of_utc.tzinfo is None:
        as_of_utc = as_of_utc.replace(tzinfo=timezone.utc)

    team_counts: dict[str, int] = {}
    latest_ko: datetime | None = None
    for m in completed_matches:
        if m.home_score is None or m.away_score is None:
            continue
        team_counts[m.home_canonical] = team_counts.get(m.home_canonical, 0) + 1
        team_counts[m.away_canonical] = team_counts.get(m.away_canonical, 0) + 1
        ko = m.kickoff_utc if m.kickoff_utc.tzinfo else m.kickoff_utc.replace(tzinfo=timezone.utc)
        if latest_ko is None or ko > latest_ko:
            latest_ko = ko

    median_played = float(statistics.median(team_counts.values())) if team_counts else 0.0
    total_rounds = max(12, dna.season_games_per_team)
    progress = min(1.0, median_played / float(total_rounds))
    rounds_left = max(0.0, float(total_rounds) - median_played)

    days_gap = (as_of_utc - latest_ko).total_seconds() / 86400.0 if latest_ko else 0.0
    is_winter_window = (
        dna.winter_congestion
        and ((as_of_utc.month == 12 and as_of_utc.day >= 15) or (as_of_utc.month == 1 and as_of_utc.day <= 10))
    )

    if median_played < float(dna.early_season_rounds):
        return SeasonPhaseContext(
            phase="EARLY_SEASON",
            median_played=round(median_played, 1),
            season_progress=round(progress, 3),
            effective_shrinkage_k=round(base_shrinkage_k * 1.55, 2),
            urgency_scale=round(0.25 * dna.standings_urgency_mult, 3),
            fatigue_scale=round(0.90 * dna.fatigue_sensitivity_mult, 3),
            trust_adjustment=-3,
            days_since_last_league_game=round(days_gap, 1),
        )

    if days_gap >= 12.0:
        return SeasonPhaseContext(
            phase="POST_BREAK_RUST",
            median_played=round(median_played, 1),
            season_progress=round(progress, 3),
            effective_shrinkage_k=round(base_shrinkage_k * 1.35, 2),
            urgency_scale=round(0.85 * dna.standings_urgency_mult, 3),
            fatigue_scale=round(0.75 * dna.fatigue_sensitivity_mult, 3),
            trust_adjustment=-2,
            days_since_last_league_game=round(days_gap, 1),
        )

    if rounds_left <= float(dna.run_in_rounds_remaining) and median_played >= 14:
        return SeasonPhaseContext(
            phase="RUN_IN",
            median_played=round(median_played, 1),
            season_progress=round(progress, 3),
            effective_shrinkage_k=round(max(2.5, base_shrinkage_k * 0.85), 2),
            urgency_scale=round(1.25 * dna.standings_urgency_mult, 3),
            fatigue_scale=round(1.10 * dna.fatigue_sensitivity_mult, 3),
            trust_adjustment=0,
            days_since_last_league_game=round(days_gap, 1),
        )

    if is_winter_window:
        return SeasonPhaseContext(
            phase="WINTER_CONGESTION",
            median_played=round(median_played, 1),
            season_progress=round(progress, 3),
            effective_shrinkage_k=round(base_shrinkage_k, 2),
            urgency_scale=round(1.00 * dna.standings_urgency_mult, 3),
            fatigue_scale=round(1.18 * dna.fatigue_sensitivity_mult, 3),
            trust_adjustment=0,
            days_since_last_league_game=round(days_gap, 1),
        )

    return SeasonPhaseContext(
        phase="MID_SEASON",
        median_played=round(median_played, 1),
        season_progress=round(progress, 3),
        effective_shrinkage_k=round(base_shrinkage_k, 2),
        urgency_scale=round(1.00 * dna.standings_urgency_mult, 3),
        fatigue_scale=round(1.00 * dna.fatigue_sensitivity_mult, 3),
        trust_adjustment=0,
        days_since_last_league_game=round(days_gap, 1),
    )
