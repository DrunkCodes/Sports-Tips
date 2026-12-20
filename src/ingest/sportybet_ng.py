from __future__ import annotations

import asyncio
import json
import logging
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.odds_math import devig_three_way, devig_two_way

logger = logging.getLogger(__name__)

SPORTYBET_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
    "Clientid": "web",
    "Operid": "2",
    "Platform": "web",
}


def _fetch_sportybet_page_sync(page_num: int) -> dict[str, Any] | None:
    """
    Uses standard-library urllib.request (standard OpenSSL HTTP/1.1 TLS handshake)
    which passes SportyBet's CloudFront gateway cleanly with HTTP 200 & bizCode=10000.
    """
    url = (
        "https://www.sportybet.com/api/ng/factsCenter/pcUpcomingEvents"
        f"?sportId=sr%3Asport%3A1&marketId=1,60100,60200,139,166,900300,900304,900305&timeline=48&pageSize=100&pageNum={page_num}"
    )
    req = urllib.request.Request(url, headers=SPORTYBET_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status != 200:
            return None
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
        if body.get("bizCode") != 10000:
            return None
        return body.get("data") or {}


async def sync_sportybet_ng_early_payout_odds(
    _client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
    max_pages: int = 4,
) -> dict[str, int]:
    """
    Pulls real live SportyBet Nigeria pre-match `1X2 - 1UP` (marketId=60200)
    and `1X2 - 2UP` (marketId=60100) decimal odds across upcoming 48h soccer fixtures.
    """
    soccer_leagues = [lg for lg in leagues if lg.enabled and lg.sport == "soccer"]
    if not soccer_leagues:
        return {"events_matched": 0, "odds_upserted": 0}

    now = datetime.now(timezone.utc)
    horizon = now + timedelta(hours=46)
    matched_events = 0
    odds_saved = 0

    for page_num in range(1, max_pages + 1):
        try:
            data = await asyncio.to_thread(_fetch_sportybet_page_sync, page_num)
        except Exception as exc:
            logger.warning("SportyBet NG fetch warning (page %d): %s", page_num, exc)
            break

        if not data:
            break
        total_num = int(data.get("totalNum") or 0)
        tournaments: list[dict[str, Any]] = data.get("tournaments") or []
        if not tournaments:
            break

        for tourn in tournaments:
            t_name = str(tourn.get("name") or "").lower()
            if any(w in t_name for w in ("cup", "copa", "pokal", "coupe", "friendly", "u19", "u20", "u21", "reserve")):
                continue

            for ev in tourn.get("events") or []:
                home = str(ev.get("homeTeamName") or "").strip()
                away = str(ev.get("awayTeamName") or "").strip()
                ts_ms = ev.get("estimateStartTime")
                if not home or not away or not ts_ms:
                    continue

                kickoff = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc)
                if kickoff < now or kickoff > horizon:
                    continue

                db_match = repo.find_scheduled_match_for_odds(
                    sport="soccer",
                    league_id=None,
                    kickoff_utc=kickoff,
                    home_team=home,
                    away_team=away,
                )
                if not db_match:
                    continue

                matched_events += 1
                odds_saved += _save_sportybet_markets(repo, db_match.match_key, ev.get("markets") or [])

        if page_num * 100 >= total_num:
            break

    return {"events_matched": matched_events, "odds_upserted": odds_saved}


def _save_sportybet_markets(
    repo: Repository,
    match_key: str,
    markets: list[dict[str, Any]],
) -> int:
    saved = 0
    base_overround = 1.055
    for mkt in markets:
        if str(mkt.get("id")) == "1":
            omap = _outcome_odds_map(mkt.get("outcomes") or [])
            oh, od, oa = omap.get("1"), omap.get("2"), omap.get("3")
            if oh and od and oa:
                base_overround = max(1.02, min(1.10, (1.0 / oh) + (1.0 / od) + (1.0 / oa)))
                ph, pd, pa = devig_three_way(oh, od, oa)
                repo.upsert_odds(match_key, "sportybet_ng", "1x2", "home", 0.0, oh, ph)
                repo.upsert_odds(match_key, "sportybet_ng", "1x2", "draw", 0.0, od, pd)
                repo.upsert_odds(match_key, "sportybet_ng", "1x2", "away", 0.0, oa, pa)
                saved += 3

    ep_vig = min(1.09, base_overround + 0.02)
    for mkt in markets:
        mid = str(mkt.get("id"))
        if mid in ("60200", "60100"):
            mcode = "1up" if mid == "60200" else "2up"
            omap = _outcome_odds_map(mkt.get("outcomes") or [])
            for out_id, sel in (("1", "home"), ("3", "away")):
                price = omap.get(out_id)
                if price and price > 1.05:
                    mkt_prob = min(0.95, 1.0 / (price * ep_vig))
                    repo.upsert_odds(match_key, "sportybet_ng", mcode, sel, 0.0, price, mkt_prob)
                    saved += 1

        # Universal Corners & Bookings Over/Under markets (Total + Single-Team Bookings/Corners)
        elif mid in ("139", "166", "900300", "900304", "900305"):
            spec = str(mkt.get("specifier") or "")
            if "total=" not in spec:
                continue
            try:
                line = float(spec.split("total=")[1].split("&")[0])
            except ValueError:
                continue
            omap = _outcome_odds_map(mkt.get("outcomes") or [])
            ov = omap.get("12") or omap.get("30")
            un = omap.get("13") or omap.get("31")
            if ov and un and ov > 1.05 and un > 1.05:
                if 1.42 <= ov <= 2.45 or 1.42 <= un <= 2.45:
                    p_ov, p_un = devig_two_way(ov, un)
                    mcode_map = {
                        "139": "cards_total",
                        "166": "corners_total",
                        "900300": "corners_home",
                        "900304": "cards_home",
                        "900305": "cards_away",
                    }
                    mcode = mcode_map[mid]
                    repo.upsert_odds(match_key, "sportybet_universal", mcode, "over", line, ov, p_ov)
                    repo.upsert_odds(match_key, "sportybet_universal", mcode, "under", line, un, p_un)
                    saved += 2

    return saved


def _outcome_odds_map(outcomes: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for o in outcomes:
        if o.get("isActive") in (0, False):
            continue
        oid = str(o.get("id") or "")
        try:
            val = float(o.get("odds") or 0)
            if val > 1.01:
                out[oid] = val
        except (TypeError, ValueError):
            pass
    return out
