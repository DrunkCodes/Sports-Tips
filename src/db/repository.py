from __future__ import annotations

import gzip
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from src.db.models import (
    Base,
    BotState,
    MatchRecord,
    OddsSnapshot,
    PublishedPick,
    SafetyDoubleTicket,
)
from src.utils.team_matching import canonical_team_name, match_fixture_pair


def compute_daily_risk_fraction(
    games_count: int,
    max_per_game_fraction: float = 0.08,
    two_game_daily_fraction: float = 0.14,
    max_daily_fraction: float = 0.20,
) -> float:
    """
    8% Max Per Game / 20% Max Per Day rule:
      - 1 game  -> 8% total (80 on 1,000)
      - 2 games -> 14% total (70 each on 1,000)
      - 3+ games -> 20% total split equally across all k games
    """
    if games_count <= 0:
        return 0.0
    if games_count == 1:
        return max_per_game_fraction
    if games_count == 2:
        return min(max_daily_fraction, two_game_daily_fraction)
    return min(max_daily_fraction, max_per_game_fraction * games_count)


def build_match_key(
    league_id: str,
    kickoff_utc: datetime,
    home_team: str,
    away_team: str,
    sport: str | None = None,
) -> str:
    day_str = kickoff_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
    hc = canonical_team_name(home_team, sport=sport).replace(" ", "_")
    ac = canonical_team_name(away_team, sport=sport).replace(" ", "_")
    return f"{league_id}:{day_str}:{hc}_vs_{ac}"


class Repository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            connect_args={"check_same_thread": False, "timeout": 30},
        )

        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self._run_lightweight_migrations()
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def _run_lightweight_migrations(self) -> None:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        cur = conn.cursor()
        cols = {row[1] for row in cur.execute("PRAGMA table_info(matches);").fetchall()}
        match_alters = [
            ("competition_phase", "VARCHAR(32) NOT NULL DEFAULT 'regular_season'"),
            ("max_home_lead", "INTEGER"),
            ("max_away_lead", "INTEGER"),
            ("home_cards", "INTEGER"),
            ("away_cards", "INTEGER"),
            ("home_q1", "INTEGER"),
            ("away_q1", "INTEGER"),
        ]
        for col_name, col_def in match_alters:
            if col_name not in cols:
                try:
                    cur.execute(f"ALTER TABLE matches ADD COLUMN {col_name} {col_def};")
                except sqlite3.OperationalError:
                    pass

        p_cols = {row[1] for row in cur.execute("PRAGMA table_info(published_picks);").fetchall()}
        pick_alters = [
            ("is_sportybet_special", "BOOLEAN NOT NULL DEFAULT 0"),
            ("closing_odds_decimal", "FLOAT"),
            ("closing_implied_prob", "FLOAT"),
            ("clv_percent", "FLOAT"),
            ("closing_captured_at_utc", "DATETIME"),
        ]
        for col_name, col_def in pick_alters:
            if col_name not in p_cols:
                try:
                    cur.execute(f"ALTER TABLE published_picks ADD COLUMN {col_name} {col_def};")
                except sqlite3.OperationalError:
                    pass
        conn.commit()
        conn.close()

    def session(self) -> Session:
        return self.SessionLocal()

    # --- Bot State Helpers ---
    def get_state(self, key: str, default: str = "") -> str:
        with self.session() as s:
            row = s.get(BotState, key)
            return row.value if row else default

    def set_state(self, key: str, value: str) -> None:
        with self.session() as s:
            row = s.get(BotState, key)
            if row:
                row.value = value
            else:
                s.add(BotState(key=key, value=value))
            s.commit()

    def consume_odds_api_credit(self, daily_cap: int) -> bool:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        saved_day = self.get_state("odds_api_date", "")
        used = int(self.get_state("odds_api_used_today", "0") or "0")
        if saved_day != today:
            used = 0
            self.set_state("odds_api_date", today)
        if used >= daily_cap:
            return False
        self.set_state("odds_api_used_today", str(used + 1))
        return True

    def get_odds_api_used_today(self) -> int:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.get_state("odds_api_date", "") != today:
            return 0
        return int(self.get_state("odds_api_used_today", "0") or "0")

    # --- Match Upsert & Fuzzy Lookup ---
    def upsert_match(self, data: dict[str, Any]) -> MatchRecord:
        kickoff: datetime = data["kickoff_utc"]
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        else:
            kickoff = kickoff.astimezone(timezone.utc)

        sport = data.get("sport")
        hc = canonical_team_name(data["home_team"], sport=sport)
        ac = canonical_team_name(data["away_team"], sport=sport)
        mkey = data.get("match_key") or build_match_key(data["league_id"], kickoff, data["home_team"], data["away_team"], sport=sport)

        with self.session() as s:
            existing = s.scalar(select(MatchRecord).where(MatchRecord.match_key == mkey))
            swapped = False
            if not existing:
                # Fuzzy check +/- 30 hours in same league to avoid duplicate keys from timezone/alias diffs
                win_start = kickoff - timedelta(hours=30)
                win_end = kickoff + timedelta(hours=30)
                candidates = s.scalars(
                    select(MatchRecord).where(
                        MatchRecord.league_id == data["league_id"],
                        MatchRecord.kickoff_utc >= win_start,
                        MatchRecord.kickoff_utc <= win_end,
                    )
                ).all()
                for cand in candidates:
                    matched, _ = match_fixture_pair(
                        data["home_team"], data["away_team"], cand.home_team, cand.away_team, sport=sport
                    )
                    if matched:
                        existing = cand
                        break
                    if sport == "tennis":
                        # Neutral-court tennis may list players in opposite order between Kambi & tennis-data.co.uk
                        matched_rev, _ = match_fixture_pair(
                            data["away_team"], data["home_team"], cand.home_team, cand.away_team, sport=sport
                        )
                        if matched_rev:
                            existing = cand
                            swapped = True
                            break

            if existing:
                # Preserve non-null period splits, venues, and volume stats when merging sources
                existing.kickoff_utc = kickoff
                if data.get("status") == "completed" or existing.status != "completed":
                    existing.status = data.get("status", existing.status)
                if data.get("competition_phase") and data["competition_phase"] != "regular_season":
                    existing.competition_phase = data["competition_phase"]
                merge_data = data
                if swapped:
                    merge_data = dict(data)
                    for h_f, a_f in (
                        ("home_score", "away_score"),
                        ("home_p1", "away_p1"),
                        ("home_p2", "away_p2"),
                        ("home_p3", "away_p3"),
                    ):
                        merge_data[h_f], merge_data[a_f] = data.get(a_f), data.get(h_f)
                for field in (
                    "venue_name", "venue_city", "venue_lat", "venue_lon",
                    "home_score", "away_score", "home_p1", "away_p1",
                    "home_p2", "away_p2", "home_p3", "away_p3",
                    "home_shots", "away_shots", "home_sot", "away_sot",
                    "home_corners", "away_corners", "home_cards", "away_cards",
                    "home_q1", "away_q1", "max_home_lead", "max_away_lead",
                ):
                    val = merge_data.get(field)
                    if val is not None:
                        setattr(existing, field, val)
                if data.get("went_overtime") is not None:
                    existing.went_overtime = bool(data["went_overtime"])
                s.commit()
                return existing

            rec = MatchRecord(
                match_key=mkey,
                sport=data["sport"],
                league_id=data["league_id"],
                league_name=data["league_name"],
                tier=data.get("tier", "non_major"),
                kickoff_utc=kickoff,
                status=data.get("status", "scheduled"),
                competition_phase=data.get("competition_phase", "regular_season"),
                home_team=data["home_team"],
                away_team=data["away_team"],
                home_canonical=hc,
                away_canonical=ac,
                venue_name=data.get("venue_name"),
                venue_city=data.get("venue_city"),
                venue_lat=data.get("venue_lat"),
                venue_lon=data.get("venue_lon"),
                home_score=data.get("home_score"),
                away_score=data.get("away_score"),
                went_overtime=bool(data.get("went_overtime", False)),
                home_p1=data.get("home_p1"),
                away_p1=data.get("away_p1"),
                home_p2=data.get("home_p2"),
                away_p2=data.get("away_p2"),
                home_p3=data.get("home_p3"),
                away_p3=data.get("away_p3"),
                home_shots=data.get("home_shots"),
                away_shots=data.get("away_shots"),
                home_sot=data.get("home_sot"),
                away_sot=data.get("away_sot"),
                home_corners=data.get("home_corners"),
                away_corners=data.get("away_corners"),
                home_cards=data.get("home_cards"),
                away_cards=data.get("away_cards"),
                home_q1=data.get("home_q1"),
                away_q1=data.get("away_q1"),
                max_home_lead=data.get("max_home_lead"),
                max_away_lead=data.get("max_away_lead"),
                source=data.get("source", "unknown"),
            )
            s.add(rec)
            s.commit()
            return rec

    def find_scheduled_match_for_odds(
        self,
        sport: str,
        league_id: str | None,
        kickoff_utc: datetime,
        home_team: str,
        away_team: str,
    ) -> MatchRecord | None:
        win_start = kickoff_utc - timedelta(hours=36)
        win_end = kickoff_utc + timedelta(hours=36)
        with self.session() as s:
            stmt = select(MatchRecord).where(
                MatchRecord.sport == sport,
                MatchRecord.kickoff_utc >= win_start,
                MatchRecord.kickoff_utc <= win_end,
            )
            if league_id:
                stmt = stmt.where(MatchRecord.league_id == league_id)
            candidates = s.scalars(stmt).all()
            best: MatchRecord | None = None
            best_score = 0.0
            for cand in candidates:
                matched, score = match_fixture_pair(home_team, away_team, cand.home_team, cand.away_team, sport=sport)
                if matched and score > best_score:
                    best = cand
                    best_score = score
            return best

    def upsert_odds(
        self,
        match_key: str,
        provider: str,
        market_code: str,
        selection: str,
        line: float,
        odds_decimal: float,
        implied_prob_fair: float,
    ) -> None:
        if odds_decimal <= 1.01:
            return
        line_rounded = round(float(line), 2)
        with self.session() as s:
            existing = s.scalar(
                select(OddsSnapshot).where(
                    OddsSnapshot.match_key == match_key,
                    OddsSnapshot.market_code == market_code,
                    OddsSnapshot.selection == selection,
                    OddsSnapshot.line == line_rounded,
                )
            )
            if existing:
                existing.provider = provider
                existing.odds_decimal = round(float(odds_decimal), 3)
                existing.implied_prob_fair = round(float(implied_prob_fair), 4)
                existing.captured_at_utc = datetime.now(timezone.utc)
            else:
                s.add(
                    OddsSnapshot(
                        match_key=match_key,
                        provider=provider,
                        market_code=market_code,
                        selection=selection,
                        line=line_rounded,
                        odds_decimal=round(float(odds_decimal), 3),
                        implied_prob_fair=round(float(implied_prob_fair), 4),
                    )
                )
            s.commit()

    def get_league_completed_matches(self, league_id: str, before_utc: datetime) -> list[MatchRecord]:
        with self.session() as s:
            rows = s.scalars(
                select(MatchRecord)
                .where(
                    MatchRecord.league_id == league_id,
                    MatchRecord.status == "completed",
                    MatchRecord.kickoff_utc < before_utc,
                    MatchRecord.home_score.is_not(None),
                    MatchRecord.away_score.is_not(None),
                )
                .order_by(MatchRecord.kickoff_utc.asc())
            ).all()
            for r in rows:
                if r.kickoff_utc.tzinfo is None:
                    r.kickoff_utc = r.kickoff_utc.replace(tzinfo=timezone.utc)
            return list(rows)

    def get_upcoming_matches(self, start_utc: datetime, end_utc: datetime) -> list[MatchRecord]:
        with self.session() as s:
            rows = s.scalars(
                select(MatchRecord)
                .where(
                    MatchRecord.status == "scheduled",
                    MatchRecord.kickoff_utc >= start_utc,
                    MatchRecord.kickoff_utc <= end_utc,
                )
                .order_by(MatchRecord.kickoff_utc.asc())
            ).all()
            for r in rows:
                if r.kickoff_utc.tzinfo is None:
                    r.kickoff_utc = r.kickoff_utc.replace(tzinfo=timezone.utc)
            return list(rows)

    def get_odds_for_match(self, match_key: str) -> list[OddsSnapshot]:
        with self.session() as s:
            return list(s.scalars(select(OddsSnapshot).where(OddsSnapshot.match_key == match_key)).all())

    # --- Picks & Settlement ---
    def save_pick(self, pick_data: dict[str, Any]) -> PublishedPick:
        with self.session() as s:
            existing = s.scalar(
                select(PublishedPick).where(
                    PublishedPick.pick_date == pick_data["pick_date"],
                    PublishedPick.match_key == pick_data["match_key"],
                    PublishedPick.market_code == pick_data["market_code"],
                    PublishedPick.selection == pick_data["selection"],
                    PublishedPick.line == round(float(pick_data.get("line", 0.0)), 2),
                )
            )
            if existing:
                if existing.status in ("pending_review", "skipped") and pick_data.get("status") == "pending_review":
                    existing.status = "pending_review"
                    existing.odds_decimal = pick_data.get("odds_decimal", existing.odds_decimal)
                    existing.market_label = pick_data.get("market_label", existing.market_label)
                    existing.reasons_json = pick_data.get("reasons_json", existing.reasons_json)
                    s.commit()
                return existing
            rec = PublishedPick(**pick_data)
            s.add(rec)
            s.commit()
            return rec

    def save_safety_double(self, data: dict[str, Any]) -> SafetyDoubleTicket:
        with self.session() as s:
            existing = s.scalar(select(SafetyDoubleTicket).where(SafetyDoubleTicket.pick_date == data["pick_date"]))
            if existing:
                return existing
            rec = SafetyDoubleTicket(**data)
            s.add(rec)
            s.commit()
            return rec

    def get_picks_by_date(self, pick_date: str, status: str | None = None) -> list[PublishedPick]:
        with self.session() as s:
            stmt = select(PublishedPick).where(PublishedPick.pick_date == pick_date)
            if status:
                stmt = stmt.where(PublishedPick.status == status)
            return list(s.scalars(stmt.order_by(PublishedPick.trust_score.desc())).all())

    def get_double_by_date(self, pick_date: str) -> SafetyDoubleTicket | None:
        with self.session() as s:
            return s.scalar(select(SafetyDoubleTicket).where(SafetyDoubleTicket.pick_date == pick_date))

    def get_pick_by_id(self, pick_id: int) -> PublishedPick | None:
        with self.session() as s:
            return s.get(PublishedPick, pick_id)

    def mark_picks_published(self, pick_ids: list[int], msg_id: int | None) -> None:
        with self.session() as s:
            for pid in pick_ids:
                row = s.get(PublishedPick, pid)
                if row and row.status == "pending_review":
                    row.status = "published"
                    row.telegram_msg_id = msg_id
            s.commit()

    def mark_double_published(self, double_id: int, msg_id: int | None) -> None:
        with self.session() as s:
            row = s.get(SafetyDoubleTicket, double_id)
            if row and row.status == "pending_review":
                row.status = "published"
                row.telegram_msg_id = msg_id
            s.commit()

    def mark_date_skipped(self, pick_date: str) -> None:
        with self.session() as s:
            for row in s.scalars(
                select(PublishedPick).where(
                    PublishedPick.pick_date == pick_date,
                    PublishedPick.status == "pending_review",
                )
            ):
                row.status = "skipped"
            dbl = s.scalar(
                select(SafetyDoubleTicket).where(
                    SafetyDoubleTicket.pick_date == pick_date,
                    SafetyDoubleTicket.status == "pending_review",
                )
            )
            if dbl:
                dbl.status = "skipped"
            s.commit()

    def get_unsettled_published_picks(self) -> list[PublishedPick]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(PublishedPick).where(
                        PublishedPick.status == "published",
                        PublishedPick.result.is_(None),
                    )
                ).all()
            )

    def get_match_by_key(self, match_key: str) -> MatchRecord | None:
        with self.session() as s:
            return s.scalar(select(MatchRecord).where(MatchRecord.match_key == match_key))

    def update_pick_settlement(self, pick_id: int, result: str, profit_units: float, score_str: str) -> None:
        with self.session() as s:
            row = s.get(PublishedPick, pick_id)
            if row:
                row.status = "settled"
                row.result = result
                row.profit_units = round(profit_units, 3)
                row.final_score_str = score_str
                row.settled_at_utc = datetime.now(timezone.utc)
                s.commit()

    def settle_open_doubles(self) -> list[SafetyDoubleTicket]:
        settled_now: list[SafetyDoubleTicket] = []
        with self.session() as s:
            open_doubles = s.scalars(
                select(SafetyDoubleTicket).where(
                    SafetyDoubleTicket.status == "published",
                    SafetyDoubleTicket.result.is_(None),
                )
            ).all()
            for dbl in open_doubles:
                leg1 = s.get(PublishedPick, dbl.leg1_pick_id)
                leg2 = s.get(PublishedPick, dbl.leg2_pick_id)
                if not leg1 or not leg2 or not leg1.result or not leg2.result:
                    continue
                if "LOSS" in (leg1.result, leg2.result):
                    dbl.result = "LOSS"
                    dbl.profit_units = -dbl.stake_units
                elif leg1.result == "WIN" and leg2.result == "WIN":
                    dbl.result = "WIN"
                    dbl.profit_units = round(dbl.stake_units * (dbl.combined_odds - 1.0), 3)
                elif leg1.result == "WIN" and leg2.result in ("PUSH", "VOID"):
                    dbl.result = "WIN"
                    dbl.profit_units = round(dbl.stake_units * (leg1.odds_decimal - 1.0), 3)
                elif leg2.result == "WIN" and leg1.result in ("PUSH", "VOID"):
                    dbl.result = "WIN"
                    dbl.profit_units = round(dbl.stake_units * (leg2.odds_decimal - 1.0), 3)
                else:
                    dbl.result = "PUSH"
                    dbl.profit_units = 0.0
                dbl.status = "settled"
                dbl.settled_at_utc = datetime.now(timezone.utc)
                settled_now.append(dbl)
            s.commit()
        return settled_now

    def compute_stats_summary(self, days: int | None = None) -> dict[str, Any]:
        with self.session() as s:
            stmt = select(PublishedPick).where(
                PublishedPick.status == "settled",
                PublishedPick.is_double_only.is_(False),
            )
            if days:
                cutoff = datetime.now(timezone.utc) - timedelta(days=days)
                stmt = stmt.where(PublishedPick.created_at_utc >= cutoff)
            rows = list(s.scalars(stmt).all())

            wins = sum(1 for r in rows if r.result == "WIN")
            losses = sum(1 for r in rows if r.result == "LOSS")
            pushes = sum(1 for r in rows if r.result in ("PUSH", "VOID"))
            staked = sum(r.stake_units for r in rows if r.result in ("WIN", "LOSS"))
            profit = sum((r.profit_units or 0.0) for r in rows)
            win_rate = (wins / (wins + losses) * 100.0) if (wins + losses) > 0 else 0.0
            roi = (profit / staked * 100.0) if staked > 0 else 0.0

            by_sport: dict[str, dict[str, float]] = {}
            for r in rows:
                sp = by_sport.setdefault(r.sport, {"wins": 0, "losses": 0, "profit": 0.0})
                if r.result == "WIN":
                    sp["wins"] += 1
                elif r.result == "LOSS":
                    sp["losses"] += 1
                sp["profit"] += r.profit_units or 0.0

            clv_vals = [float(r.clv_percent) for r in rows if r.clv_percent is not None]
            avg_clv = round(sum(clv_vals) / len(clv_vals), 2) if clv_vals else None
            beat_clv_rate = round(sum(1 for v in clv_vals if v > 0) / len(clv_vals) * 100.0, 1) if clv_vals else None

            total_matches = s.query(MatchRecord).count()
            return {
                "total_settled": len(rows),
                "wins": wins,
                "losses": losses,
                "pushes": pushes,
                "win_rate": round(win_rate, 1),
                "profit_units": round(profit, 2),
                "roi_percent": round(roi, 1),
                "by_sport": by_sport,
                "clv_tracked": len(clv_vals),
                "avg_clv_percent": avg_clv,
                "beat_closing_rate": beat_clv_rate,
                "db_matches": total_matches,
            }

    def get_picks_needing_closing_line(
        self,
        now_utc: datetime,
        min_minutes: int = 5,
        max_minutes: int = 35,
    ) -> list[PublishedPick]:
        win_start = now_utc + timedelta(minutes=min_minutes)
        win_end = now_utc + timedelta(minutes=max_minutes)
        with self.session() as s:
            stmt = select(PublishedPick).where(
                PublishedPick.status.in_(["published", "pending_review"]),
                PublishedPick.closing_odds_decimal.is_(None),
                PublishedPick.kickoff_utc >= win_start,
                PublishedPick.kickoff_utc <= win_end,
            )
            return list(s.scalars(stmt).all())

    def update_pick_closing_line(
        self,
        pick_id: int,
        closing_odds: float,
        closing_implied_prob: float,
        clv_percent: float,
    ) -> None:
        with self.session() as s:
            rec = s.get(PublishedPick, pick_id)
            if not rec:
                return
            rec.closing_odds_decimal = round(closing_odds, 3)
            rec.closing_implied_prob = round(closing_implied_prob, 4)
            rec.clv_percent = round(clv_percent, 2)
            rec.closing_captured_at_utc = datetime.now(timezone.utc)
            s.commit()

    def simulate_weekly_bankroll(
        self,
        start_date: str,
        end_date: str,
        starting_bankroll: float = 1000.0,
        daily_risk_fraction: float = 0.20,
        max_per_game_fraction: float = 0.08,
        two_game_daily_fraction: float = 0.14,
    ) -> dict[str, Any]:
        """
        Simulate starting a week (Mon..Sun) with `starting_bankroll` (default 1,000),
        using the 8% Max Per Game / 20% Max Per Day safety rule across TWO independent 1,000 trackers:
          1. Main Universal Picks 1,000 Tracker
          2. SportyBet 1UP/2UP Section 1,000 Tracker
        """
        with self.session() as s:
            rows = list(
                s.scalars(
                    select(PublishedPick)
                    .where(
                        PublishedPick.status == "settled",
                        PublishedPick.is_double_only.is_(False),
                        PublishedPick.is_sportybet_special.is_(False),
                        PublishedPick.pick_date >= start_date,
                        PublishedPick.pick_date <= end_date,
                    )
                    .order_by(PublishedPick.pick_date.asc(), PublishedPick.id.asc())
                ).all()
            )
            sb_rows = list(
                s.scalars(
                    select(PublishedPick)
                    .where(
                        PublishedPick.status == "settled",
                        PublishedPick.is_sportybet_special.is_(True),
                        PublishedPick.pick_date >= start_date,
                        PublishedPick.pick_date <= end_date,
                    )
                    .order_by(PublishedPick.pick_date.asc(), PublishedPick.id.asc())
                ).all()
            )

        def run_bucket_sim(bucket_rows: list[PublishedPick]) -> dict[str, Any]:
            by_day: dict[str, list[PublishedPick]] = {}
            for r in bucket_rows:
                if r.result in ("WIN", "LOSS", "PUSH", "VOID"):
                    by_day.setdefault(r.pick_date, []).append(r)

            bal = float(starting_bankroll)
            d_log: list[dict[str, Any]] = []
            w_cnt, l_cnt, p_cnt = 0, 0, 0
            by_sp: dict[str, dict[str, int]] = {}

            for day_str in sorted(by_day.keys()):
                day_picks = by_day[day_str]
                k = len(day_picks)
                if k == 0 or bal <= 0:
                    continue

                before_bal = bal
                day_frac = compute_daily_risk_fraction(
                    k,
                    max_per_game_fraction=max_per_game_fraction,
                    two_game_daily_fraction=two_game_daily_fraction,
                    max_daily_fraction=daily_risk_fraction,
                )
                daily_pool = before_bal * day_frac
                stake_each = daily_pool / k
                returned = 0.0
                dw, dl, dp = 0, 0, 0

                for p in day_picks:
                    sp = by_sp.setdefault(p.sport, {"wins": 0, "losses": 0, "pushes": 0})
                    if p.result == "WIN":
                        returned += stake_each * float(p.odds_decimal)
                        w_cnt += 1
                        dw += 1
                        sp["wins"] += 1
                    elif p.result in ("PUSH", "VOID"):
                        returned += stake_each
                        p_cnt += 1
                        dp += 1
                        sp["pushes"] += 1
                    else:
                        l_cnt += 1
                        dl += 1
                        sp["losses"] += 1

                bal = (before_bal - daily_pool) + returned
                d_log.append(
                    {
                        "date": day_str,
                        "picks_count": k,
                        "wins": dw,
                        "losses": dl,
                        "pushes": dp,
                        "stake_each": round(stake_each, 2),
                        "before": round(before_bal, 2),
                        "after": round(bal, 2),
                        "net": round(bal - before_bal, 2),
                    }
                )

            decided = w_cnt + l_cnt
            wr = (w_cnt / decided * 100.0) if decided > 0 else 0.0
            net_p = bal - starting_bankroll
            gr_pct = (net_p / starting_bankroll * 100.0) if starting_bankroll > 0 else 0.0
            return {
                "ending_bankroll": round(bal, 2),
                "net_profit": round(net_p, 2),
                "growth_percent": round(gr_pct, 1),
                "total_picks": len(bucket_rows),
                "wins": w_cnt,
                "losses": l_cnt,
                "pushes": p_cnt,
                "win_rate": round(wr, 1),
                "active_days": len(d_log),
                "daily_log": d_log,
                "by_sport": by_sp,
            }

        main_res = run_bucket_sim(rows)
        sb_res = run_bucket_sim(sb_rows)

        return {
            "start_date": start_date,
            "end_date": end_date,
            "starting_bankroll": round(starting_bankroll, 2),
            "daily_risk_percent": int(round(daily_risk_fraction * 100)),
            "max_per_game_percent": int(round(max_per_game_fraction * 100)),
            **main_res,
            "sportybet_sim": sb_res,
            "sportybet_wins": sb_res["wins"],
            "sportybet_losses": sb_res["losses"],
        }

    def create_compressed_backup(self, backup_dir: Path) -> Path:
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        raw_copy = backup_dir / f"sports_tips_{ts}.db"
        gz_path = backup_dir / f"sports_tips_{ts}.db.gz"

        src_conn = sqlite3.connect(str(self.db_path))
        dst_conn = sqlite3.connect(str(raw_copy))
        with dst_conn:
            src_conn.backup(dst_conn)
        dst_conn.close()
        src_conn.close()

        with open(raw_copy, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        raw_copy.unlink(missing_ok=True)
        return gz_path
