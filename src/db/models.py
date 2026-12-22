from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class MatchRecord(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint("match_key", name="uq_matches_match_key"),
        Index("ix_matches_league_kickoff", "league_id", "kickoff_utc"),
        Index("ix_matches_status_kickoff", "status", "kickoff_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_key: Mapped[str] = mapped_column(String(180), nullable=False)
    sport: Mapped[str] = mapped_column(String(32), nullable=False)  # soccer | hockey | basketball
    league_id: Mapped[str] = mapped_column(String(64), nullable=False)
    league_name: Mapped[str] = mapped_column(String(128), nullable=False)
    tier: Mapped[str] = mapped_column(String(24), nullable=False, default="non_major")

    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="scheduled")  # scheduled | completed | postponed
    competition_phase: Mapped[str] = mapped_column(String(32), nullable=False, default="regular_season")
    # regular_season | playoff_knockout | two_leg_tie

    home_team: Mapped[str] = mapped_column(String(128), nullable=False)
    away_team: Mapped[str] = mapped_column(String(128), nullable=False)
    home_canonical: Mapped[str] = mapped_column(String(128), nullable=False)
    away_canonical: Mapped[str] = mapped_column(String(128), nullable=False)

    venue_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    venue_city: Mapped[str | None] = mapped_column(String(120), nullable=True)
    venue_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    venue_lon: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Full-time / regulation-or-final scores
    home_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    went_overtime: Mapped[bool] = mapped_column(Boolean, default=False)

    # Period / Half splits:
    # Soccer: p1 = 1st Half, p2 = 2nd Half
    # Basketball: p1 = 1st Half (Q1+Q2), p2 = 2nd Half (Q3+Q4)
    # Hockey: p1 = 1st Period, p2 = 2nd Period, p3 = 3rd Period
    home_p1: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_p1: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_p2: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_p2: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_p3: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_p3: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Secondary structural volume stats (where available: Soccer corners/shots, Hockey SOG)
    home_shots: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_shots: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_sot: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_sot: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_corners: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_corners: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_cards: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_cards: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_q1: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_q1: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_home_lead: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_away_lead: Mapped[int | None] = mapped_column(Integer, nullable=True)

    source: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    updated_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class OddsSnapshot(Base):
    __tablename__ = "odds_snapshots"
    __table_args__ = (
        UniqueConstraint("match_key", "market_code", "selection", "line", name="uq_odds_match_market"),
        Index("ix_odds_match_key", "match_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_key: Mapped[str] = mapped_column(String(180), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    market_code: Mapped[str] = mapped_column(String(48), nullable=False)
    # market_code values:
    # "1x2", "moneyline", "dnb", "double_chance", "total", "team_total_home", "btts", "spread", "corners_total", "corners_home"
    selection: Mapped[str] = mapped_column(String(32), nullable=False)  # home | draw | away | over | under | yes | no | 1x
    line: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    odds_decimal: Mapped[float] = mapped_column(Float, nullable=False)
    implied_prob_fair: Mapped[float] = mapped_column(Float, nullable=False)
    captured_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PublishedPick(Base):
    __tablename__ = "published_picks"
    __table_args__ = (
        UniqueConstraint("pick_date", "match_key", "market_code", "selection", "line", name="uq_pick_daily_match_market"),
        Index("ix_picks_status_date", "status", "pick_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pick_date: Mapped[str] = mapped_column(String(16), nullable=False)  # YYYY-MM-DD
    match_key: Mapped[str] = mapped_column(String(180), nullable=False)
    sport: Mapped[str] = mapped_column(String(32), nullable=False)
    league_id: Mapped[str] = mapped_column(String(64), nullable=False)
    league_name: Mapped[str] = mapped_column(String(128), nullable=False)
    tier: Mapped[str] = mapped_column(String(24), nullable=False)
    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    home_team: Mapped[str] = mapped_column(String(128), nullable=False)
    away_team: Mapped[str] = mapped_column(String(128), nullable=False)

    market_label: Mapped[str] = mapped_column(String(160), nullable=False)
    market_code: Mapped[str] = mapped_column(String(48), nullable=False)
    selection: Mapped[str] = mapped_column(String(32), nullable=False)
    line: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    odds_decimal: Mapped[float] = mapped_column(Float, nullable=False)
    min_playable_odds: Mapped[float] = mapped_column(Float, nullable=False)
    fair_prob: Mapped[float] = mapped_column(Float, nullable=False)
    market_prob: Mapped[float] = mapped_column(Float, nullable=False)
    ev_percent: Mapped[float] = mapped_column(Float, nullable=False)

    trust_score: Mapped[int] = mapped_column(Integer, nullable=False)
    consistency_score: Mapped[int] = mapped_column(Integer, nullable=False)
    catalyst_score: Mapped[int] = mapped_column(Integer, nullable=False)
    value_score: Mapped[int] = mapped_column(Integer, nullable=False)

    stake_units: Mapped[float] = mapped_column(Float, nullable=False)
    tier_label: Mapped[str] = mapped_column(String(64), nullable=False)
    reasons_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    is_double_only: Mapped[bool] = mapped_column(Boolean, default=False)
    is_sportybet_special: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending_review")
    # pending_review | published | skipped | settled | trap_flagged
    result: Mapped[str | None] = mapped_column(String(16), nullable=True)  # WIN | LOSS | PUSH | VOID
    profit_units: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_score_str: Mapped[str | None] = mapped_column(String(64), nullable=True)

    telegram_msg_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    closing_odds_decimal: Mapped[float | None] = mapped_column(Float, nullable=True)
    closing_implied_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    clv_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    closing_captured_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    settled_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SafetyDoubleTicket(Base):
    __tablename__ = "safety_doubles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pick_date: Mapped[str] = mapped_column(String(16), nullable=False, unique=True)
    leg1_pick_id: Mapped[int] = mapped_column(Integer, nullable=False)
    leg2_pick_id: Mapped[int] = mapped_column(Integer, nullable=False)
    combined_odds: Mapped[float] = mapped_column(Float, nullable=False)
    combined_fair_prob: Mapped[float] = mapped_column(Float, nullable=False)
    stake_units: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)

    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending_review")
    result: Mapped[str | None] = mapped_column(String(16), nullable=True)  # WIN | LOSS | PUSH
    profit_units: Mapped[float | None] = mapped_column(Float, nullable=True)
    telegram_msg_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    settled_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BotState(Base):
    __tablename__ = "bot_state"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
