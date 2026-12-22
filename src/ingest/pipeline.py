from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from src.config import LeagueConfig, Settings
from src.db.repository import Repository
from src.ingest.espn_client import sync_espn_leagues
from src.ingest.football_data_uk import sync_football_data_uk
from src.ingest.kambi_odds import sync_kambi_odds
from src.ingest.open_feeds import (
    sync_ahl_hockeytech,
    sync_eurobasketball_incrowd,
    sync_liiga_api,
    sync_nba_actionnetwork,
    sync_nhl_web_api,
    sync_openligadb,
    sync_shl_and_allsvenskan_api,
)
from src.ingest.sportybet_ng import sync_sportybet_ng_early_payout_odds
from src.ingest.the_odds_api import sync_the_odds_api_budgeted
from src.ingest.tier1_sports_feeds import (
    sync_danish_handball,
    sync_polish_plusliga_volleyball,
    sync_tennis_data_uk,
)

logger = logging.getLogger(__name__)


async def run_data_sync_pipeline(
    repo: Repository,
    settings: Settings,
    leagues: list[LeagueConfig],
    thresholds: dict[str, Any],
    bootstrap: bool = False,
) -> dict[str, Any]:
    """
    Master ingestion pipeline:
    1. Football-Data.co.uk (Tier-1/2/3/4 European Soccer full season + fixtures.csv odds)
    2. OpenLigaDB (Germany DEL2, DEL, 2. Bundesliga, 3. Liga full season + period splits)
    3. AHL HockeyTech (Full 1,152-game season schedule & scores for 3-in-3 bus detection)
    4. ESPN Public JSON (Tier-2 Soccer, Mid-Major NCAAB, NBA, NHL period splits + DraftKings odds)
    5. Kambi Public Offering CDN (Pre-match secondary markets: DNB, Team Over 1.5, BTTS, Spreads, Totals)
    6. Budget-Guarded The Odds API (Max 10 credits/day for secondary Hockey/Euro Basketball cross-check)
    """
    disabled_ids = set(
        filter(None, (repo.get_state("disabled_leagues", "") or "").split(","))
    )
    active_leagues = [lg for lg in leagues if lg.enabled and lg.id not in disabled_ids]

    # On first database bootstrap, pull 25 days of ESPN history for NBA/NCAAB/NHL/non-FDUK leagues
    is_empty = repo.compute_stats_summary()["db_matches"] < 100
    espn_days_back = 25 if (bootstrap or is_empty) else 4

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; SportsBehavioralBot/1.0)",
        "Accept": "application/json, text/csv, */*",
    }

    summary: dict[str, Any] = {}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        fduk_res = await sync_football_data_uk(client, repo, active_leagues)
        summary["fduk"] = fduk_res

        ol_cnt = await sync_openligadb(client, repo, active_leagues)
        summary["openligadb_matches"] = ol_cnt

        ahl_cnt = await sync_ahl_hockeytech(client, repo, active_leagues)
        summary["ahl_matches"] = ahl_cnt

        liiga_cnt = await sync_liiga_api(client, repo, active_leagues)
        summary["liiga_matches"] = liiga_cnt

        shl_cnt = await sync_shl_and_allsvenskan_api(client, repo, active_leagues)
        summary["shl_allsvenskan_matches"] = shl_cnt

        eb_cnt = await sync_eurobasketball_incrowd(client, repo, active_leagues)
        summary["eurobasketball_matches"] = eb_cnt

        nba_res = await sync_nba_actionnetwork(
            client, repo, active_leagues, days_back=(22 if (bootstrap or is_empty) else 4), days_ahead=2
        )
        summary["nba_actionnet"] = nba_res

        nhl_cnt = await sync_nhl_web_api(
            client, repo, active_leagues, days_back=(22 if (bootstrap or is_empty) else 4), days_ahead=2
        )
        summary["nhl_matches"] = nhl_cnt

        espn_res = await sync_espn_leagues(
            client, repo, active_leagues, days_back=espn_days_back, days_ahead=2
        )
        summary["espn"] = espn_res

        tennis_cnt = await sync_tennis_data_uk(client, repo, active_leagues)
        summary["tennis_matches"] = tennis_cnt

        handball_cnt = await sync_danish_handball(client, repo, active_leagues)
        summary["handball_matches"] = handball_cnt

        volleyball_cnt = await sync_polish_plusliga_volleyball(client, repo, active_leagues)
        summary["volleyball_matches"] = volleyball_cnt

        kambi_res = await sync_kambi_odds(client, repo, active_leagues)
        summary["kambi"] = kambi_res

        sporty_res = await sync_sportybet_ng_early_payout_odds(client, repo, active_leagues)
        summary["sportybet_ng"] = sporty_res

        daily_cap = int((thresholds.get("engine") or {}).get("odds_api_daily_credit_cap", 10))
        odds_api_res = await sync_the_odds_api_budgeted(
            client, repo, active_leagues, settings.the_odds_api_key, daily_credit_cap=daily_cap
        )
        summary["the_odds_api"] = odds_api_res

    repo.set_state("last_sync_utc", datetime.now(timezone.utc).isoformat())
    logger.info("Data sync pipeline finished: %s", summary)
    return summary
