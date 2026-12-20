from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.odds_math import derive_dnb_from_1x2, devig_three_way, devig_two_way

logger = logging.getLogger(__name__)

ODDS_API_BASE = "https://api.the-odds-api.com/v4"


async def sync_the_odds_api_budgeted(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
    api_key: str,
    daily_credit_cap: int = 10,
) -> dict[str, int]:
    """
    Budget-guarded cross-check & secondary Hockey/Basketball odds + scores sync.
    Hard-capped to `daily_credit_cap` credits/day (~300/month, safely below 500 free limit).
    """
    if not api_key:
        return {"credits_used_today": 0, "odds_upserted": 0, "scores_upserted": 0}

    # Priority order: Non-Major Hockey & Basketball leagues not fully covered by FDUK/OpenLigaDB
    priority_ids = [
        "ahl",
        "swe_shl",
        "swe_allsvenskan",
        "fin_liiga",
        "euroleague_domestic",
        "ncaab_mid_major",
    ]
    target_leagues = [
        lg for pid in priority_ids
        for lg in leagues
        if lg.id == pid and lg.enabled and lg.odds_api_key
    ]

    # /v4/sports costs 0 quota credits — check which sport keys are actively in-season
    active_keys: set[str] = set()
    try:
        sp_resp = await client.get(f"{ODDS_API_BASE}/sports/", params={"apiKey": api_key}, timeout=10.0)
        if sp_resp.status_code == 200:
            active_keys = {str(item.get("key")) for item in sp_resp.json() if item.get("active")}
            rem = sp_resp.headers.get("x-requests-remaining")
            if rem is not None:
                repo.set_state("odds_api_remaining_monthly", str(rem))
    except Exception as exc:
        logger.debug("TheOddsAPI /sports check skipped: %s", exc)
        return {"credits_used_today": repo.get_odds_api_used_today(), "odds_upserted": 0, "scores_upserted": 0}

    odds_saved = 0
    scores_saved = 0

    # 0. Highest-priority: Always fetch final scores for any league that currently has an unsettled published pick!
    unsettled = repo.get_unsettled_published_picks()
    unsettled_league_ids = {p.league_id for p in unsettled}
    for lg in leagues:
        if lg.id in unsettled_league_ids and lg.odds_api_key:
            if not active_keys or lg.odds_api_key in active_keys:
                scores_saved += await _pull_odds_api_scores(client, repo, lg, lg.odds_api_key, api_key)

    for lg in target_leagues:
        skey = lg.odds_api_key
        if not skey or (active_keys and skey not in active_keys):
            continue

        # 1. Recent 3-day scores for SHL / Allsvenskan / Liiga / EuroLeague (costs 2 credits; only run for those 4)
        if lg.id in ("swe_shl", "swe_allsvenskan", "fin_liiga", "euroleague_domestic"):
            if repo.consume_odds_api_credit(daily_credit_cap):
                # Consume 1 extra credit because daysFrom>0 costs 2 credits on The Odds API
                repo.consume_odds_api_credit(daily_credit_cap + 1)
                scores_saved += await _pull_odds_api_scores(client, repo, lg, skey, api_key)

        # 2. Pre-match h2h + totals/spreads in a single EU region call (1–2 credits)
        if not repo.consume_odds_api_credit(daily_credit_cap):
            break

        try:
            resp = await client.get(
                f"{ODDS_API_BASE}/sports/{skey}/odds/",
                params={
                    "apiKey": api_key,
                    "regions": "eu",
                    "markets": "h2h,totals",
                    "oddsFormat": "decimal",
                },
                timeout=12.0,
            )
            rem = resp.headers.get("x-requests-remaining")
            if rem is not None:
                repo.set_state("odds_api_remaining_monthly", str(rem))
            if resp.status_code != 200:
                continue
            events: list[dict[str, Any]] = resp.json()
        except Exception as exc:
            logger.debug("TheOddsAPI odds skipped %s: %s", skey, exc)
            continue

        for ev in events:
            home = (ev.get("home_team") or "").strip()
            away = (ev.get("away_team") or "").strip()
            comm = ev.get("commence_time")
            if not home or not away or not comm:
                continue
            kickoff = datetime.fromisoformat(comm.replace("Z", "+00:00")).astimezone(timezone.utc)
            db_match = repo.find_scheduled_match_for_odds(lg.sport, lg.id, kickoff, home, away)
            if not db_match:
                db_match = repo.upsert_match(
                    {
                        "sport": lg.sport,
                        "league_id": lg.id,
                        "league_name": lg.name,
                        "tier": lg.tier,
                        "kickoff_utc": kickoff,
                        "status": "scheduled",
                        "home_team": home,
                        "away_team": away,
                        "source": "the_odds_api",
                    }
                )
            odds_saved += _parse_odds_api_bookmakers(repo, db_match.match_key, lg.sport, home, away, ev.get("bookmakers") or [])

    return {
        "credits_used_today": repo.get_odds_api_used_today(),
        "odds_upserted": odds_saved,
        "scores_upserted": scores_saved,
    }


async def _pull_odds_api_scores(
    client: httpx.AsyncClient,
    repo: Repository,
    lg: LeagueConfig,
    skey: str,
    api_key: str,
) -> int:
    try:
        resp = await client.get(
            f"{ODDS_API_BASE}/sports/{skey}/scores/",
            params={"apiKey": api_key, "daysFrom": 3},
            timeout=12.0,
        )
        if resp.status_code != 200:
            return 0
        items = resp.json()
    except Exception:
        return 0

    cnt = 0
    for ev in items:
        home = (ev.get("home_team") or "").strip()
        away = (ev.get("away_team") or "").strip()
        comm = ev.get("commence_time")
        if not home or not away or not comm:
            continue
        kickoff = datetime.fromisoformat(comm.replace("Z", "+00:00")).astimezone(timezone.utc)
        completed = bool(ev.get("completed", False))
        h_sc: int | None = None
        a_sc: int | None = None
        for sc_obj in ev.get("scores") or []:
            if sc_obj.get("name") == home and sc_obj.get("score") is not None:
                h_sc = int(float(sc_obj["score"]))
            elif sc_obj.get("name") == away and sc_obj.get("score") is not None:
                a_sc = int(float(sc_obj["score"]))

        repo.upsert_match(
            {
                "sport": lg.sport,
                "league_id": lg.id,
                "league_name": lg.name,
                "tier": lg.tier,
                "kickoff_utc": kickoff,
                "status": "completed" if (completed and h_sc is not None and a_sc is not None) else "scheduled",
                "home_team": home,
                "away_team": away,
                "home_score": h_sc if completed else None,
                "away_score": a_sc if completed else None,
                "source": "the_odds_api_scores",
            }
        )
        cnt += 1
    return cnt


def _parse_odds_api_bookmakers(
    repo: Repository,
    match_key: str,
    sport: str,
    home: str,
    away: str,
    bookmakers: list[dict[str, Any]],
) -> int:
    if not bookmakers:
        return 0
    # Prefer Pinnacle if available for sharp fair probability, otherwise first EU bookmaker
    chosen = next((b for b in bookmakers if b.get("key") == "pinnacle"), bookmakers[0])
    saved = 0

    for mkt in chosen.get("markets") or []:
        mkey = mkt.get("key")
        outcomes = mkt.get("outcomes") or []
        if mkey == "h2h":
            oh = next((float(o["price"]) for o in outcomes if o.get("name") == home), None)
            oa = next((float(o["price"]) for o in outcomes if o.get("name") == away), None)
            od = next((float(o["price"]) for o in outcomes if str(o.get("name", "")).lower() == "draw"), None)
            if oh and od and oa:
                ph, pd, pa = devig_three_way(oh, od, oa)
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", "1x2", "home", 0.0, oh, ph)
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", "1x2", "draw", 0.0, od, pd)
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", "1x2", "away", 0.0, oa, pa)
                dh, da, pdh, pda = derive_dnb_from_1x2(oh, od, oa)
                repo.upsert_odds(match_key, "oddsapi_derived", "dnb", "home", 0.0, dh, pdh)
                repo.upsert_odds(match_key, "oddsapi_derived", "dnb", "away", 0.0, da, pda)
                saved += 5
            elif oh and oa:
                ph, pa = devig_two_way(oh, oa)
                mcode = "dnb" if sport == "hockey" else "moneyline"
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", mcode, "home", 0.0, oh, ph)
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", mcode, "away", 0.0, oa, pa)
                saved += 2
        elif mkey == "totals":
            o_ov = next((o for o in outcomes if str(o.get("name", "")).lower() == "over"), None)
            o_un = next((o for o in outcomes if str(o.get("name", "")).lower() == "under"), None)
            if o_ov and o_un and o_ov.get("point") is not None:
                line = float(o_ov["point"])
                ov = float(o_ov["price"])
                un = float(o_un["price"])
                p_ov, p_un = devig_two_way(ov, un)
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", "total", "over", line, ov, p_ov)
                repo.upsert_odds(match_key, f"oddsapi_{chosen.get('key')}", "total", "under", line, un, p_un)
                saved += 2

    return saved
