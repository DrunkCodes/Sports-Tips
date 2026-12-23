from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.kambi_odds import sync_kambi_odds
from src.ingest.sportybet_ng import sync_sportybet_ng_early_payout_odds

logger = logging.getLogger(__name__)


def compute_clv_percent(
    taken_odds: float,
    closing_implied_prob: float,
    closing_odds: float | None = None,
    opening_implied_prob: float | None = None,
) -> float:
    """
    True Closing Line Value (CLV%):
      - When opening & closing no-vig fair probabilities are both known (same retail market):
          CLV% = ((closing_no_vig_prob / opening_no_vig_prob) - 1.0) * 100
        This measures pure vig-free line movement so retail bookmaker margin (~5-8%) never
        turns a steam-beating pick (e.g. 1.52 -> 1.47) into fake negative CLV.
      - Else when closing_odds is given: ((taken_odds / closing_odds) - 1.0) * 100.
      - Legacy fallback (sharp no-vig close): ((taken_odds * closing_implied_prob) - 1.0) * 100.
    """
    if taken_odds <= 1.0 or closing_implied_prob <= 0.0 or closing_implied_prob >= 1.0:
        return 0.0
    if opening_implied_prob is not None and 0.01 < opening_implied_prob < 0.99:
        return round(((closing_implied_prob / opening_implied_prob) - 1.0) * 100.0, 2)
    if closing_odds is not None and closing_odds > 1.0:
        return round(((taken_odds / closing_odds) - 1.0) * 100.0, 2)
    return round(((taken_odds * closing_implied_prob) - 1.0) * 100.0, 2)


async def capture_closing_lines_for_upcoming_picks(
    repo: Repository,
    leagues: list[LeagueConfig],
    now_utc: datetime | None = None,
) -> dict[str, int]:
    """
    Lightweight 15-minute job that snapshots pre-kickoff closing odds (5–35 min before kickoff)
    for published/pending picks so the bot builds real Closing Line Value (CLV) ground truth.
    Exits in <1 ms with zero HTTP calls whenever no open pick is kicking off soon.
    """
    now = now_utc or datetime.now(timezone.utc)
    due_picks = repo.get_picks_needing_closing_line(now, min_minutes=5, max_minutes=35)
    if not due_picks:
        return {"checked": 0, "captured": 0}

    target_sports = {p.sport for p in due_picks}
    target_leagues = [lg for lg in leagues if lg.enabled and lg.sport in target_sports]

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; SportsBehavioralBot/1.0)",
        "Accept": "application/json, */*",
    }
    try:
        async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
            await sync_kambi_odds(client, repo, target_leagues)
            if "soccer" in target_sports:
                await sync_sportybet_ng_early_payout_odds(client, repo, target_leagues, max_pages=3)
    except Exception as exc:
        logger.warning("CLV pre-kickoff odds refresh warning: %s", exc)

    captured = 0
    for pick in due_picks:
        odds_rows = repo.get_odds_for_match(pick.match_key)
        match_snap = next(
            (
                o for o in odds_rows
                if o.market_code == pick.market_code
                and o.selection == pick.selection
                and abs(float(o.line) - float(pick.line)) < 0.01
            ),
            None,
        )
        if not match_snap:
            continue
        clv_pct = compute_clv_percent(
            float(pick.odds_decimal),
            float(match_snap.implied_prob_fair),
            closing_odds=float(match_snap.odds_decimal),
            opening_implied_prob=float(pick.market_prob) if pick.market_prob else None,
        )
        repo.update_pick_closing_line(
            pick.id,
            closing_odds=float(match_snap.odds_decimal),
            closing_implied_prob=float(match_snap.implied_prob_fair),
            clv_percent=clv_pct,
        )
        captured += 1
        logger.info(
            "CLV captured | %s vs %s (%s) | Taken %.2f -> Close %.2f (fair %.1f%%) | CLV=%+.2f%%",
            pick.home_team, pick.away_team, pick.market_label,
            pick.odds_decimal, match_snap.odds_decimal,
            match_snap.implied_prob_fair * 100.0, clv_pct,
        )

    return {"checked": len(due_picks), "captured": captured}
