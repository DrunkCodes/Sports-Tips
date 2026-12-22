from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.odds_math import (
    american_to_decimal,
    derive_dnb_from_1x2,
    devig_three_way,
    devig_two_way,
)

logger = logging.getLogger(__name__)

ESPN_SPORT_MAP = {
    "soccer": "soccer",
    "hockey": "hockey",
    "basketball": "basketball",
}


def _parse_espn_iso(dt_str: str) -> datetime:
    s = dt_str.replace("Z", "+00:00")
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def _extract_periods(sport: str, linescores: list[dict[str, Any]]) -> tuple[int | None, int | None, int | None, bool]:
    """Normalize ESPN linescores into (p1, p2, p3, went_overtime)."""
    if not linescores:
        return (None, None, None, False)
    vals: list[int] = []
    for item in linescores:
        v = item.get("value")
        if v is not None:
            try:
                vals.append(int(float(v)))
            except (TypeError, ValueError):
                pass
    if not vals:
        return (None, None, None, False)

    if sport == "soccer":
        p1 = vals[0] if len(vals) >= 1 else None
        p2 = vals[1] if len(vals) >= 2 else None
        ot = len(vals) > 2
        return (p1, p2, None, ot)

    if sport == "basketball":
        # NBA has 4 quarters; NCAA has 2 halves
        if len(vals) >= 4:
            p1 = vals[0] + vals[1]
            p2 = vals[2] + vals[3]
            ot = len(vals) > 4
            return (p1, p2, None, ot)
        if len(vals) >= 2:
            return (vals[0], vals[1], None, len(vals) > 2)
        return (vals[0], None, None, False)

    # Hockey: 3 periods + optional OT/SO
    p1 = vals[0] if len(vals) >= 1 else None
    p2 = vals[1] if len(vals) >= 2 else None
    p3 = vals[2] if len(vals) >= 3 else None
    ot = len(vals) > 3
    return (p1, p2, p3, ot)


def _parse_spread_details(details: str | None, home_abbr: str, away_abbr: str) -> float | None:
    """Parse ESPN spread string like 'POR -3.5' or 'CHA +3.5' or 'EVEN' into home spread line."""
    if not details:
        return None
    d = details.strip().upper()
    if d in ("EVEN", "PK", "PICK"):
        return 0.0
    m = re.match(r"^([A-Z0-9&\.\-]+)\s+([+-]?\d+(?:\.\d+)?)$", d)
    if not m:
        return None
    abbr, num_s = m.group(1), m.group(2)
    val = float(num_s)
    if abbr == home_abbr.upper():
        return val
    if abbr == away_abbr.upper():
        return -val
    return None


async def sync_espn_leagues(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
    days_back: int = 4,
    days_ahead: int = 2,
) -> dict[str, int]:
    """
    Sync completed period splits + upcoming fixtures + built-in ESPN/DraftKings odds
    across Soccer (Tier-2 & Major), Mid-Major/Major Basketball, and NHL.
    """
    espn_leagues = [lg for lg in leagues if lg.enabled and lg.espn_slug]
    if not espn_leagues:
        return {"matches_upserted": 0, "odds_upserted": 0}

    now = datetime.now(timezone.utc)
    dates = [
        (now + timedelta(days=offset)).strftime("%Y%m%d")
        for offset in range(-days_back, days_ahead + 1)
    ]

    # Fast-fail probe: many cloud VPS IPs get HTTP 403 from ESPN; avoid spamming 100+ dead requests
    probe_lg = espn_leagues[0]
    probe_url = f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_SPORT_MAP[probe_lg.sport]}/{probe_lg.espn_slug}/scoreboard"
    try:
        probe_resp = await client.get(probe_url, params={"dates": dates[-1], "limit": 5}, timeout=8.0)
        if probe_resp.status_code == 403:
            logger.info("ESPN API returned HTTP 403 from this IP — skipping ESPN sync cleanly.")
            return {"matches_upserted": 0, "odds_upserted": 0}
    except Exception:
        return {"matches_upserted": 0, "odds_upserted": 0}

    matches_saved = 0
    odds_saved = 0
    sem = asyncio.Semaphore(6)

    async def fetch_day(lg: LeagueConfig, ymd: str) -> tuple[int, int]:
        sport_path = ESPN_SPORT_MAP[lg.sport]
        params: dict[str, Any] = {"dates": ymd, "limit": 250}
        if lg.espn_groups:
            params["groups"] = lg.espn_groups

        url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/{lg.espn_slug}/scoreboard"
        async with sem:
            try:
                resp = await client.get(url, params=params, timeout=15.0)
                if resp.status_code != 200:
                    return (0, 0)
                payload = resp.json()
            except Exception as exc:
                logger.debug("ESPN fetch skipped %s %s: %s", lg.espn_slug, ymd, exc)
                return (0, 0)

        m_cnt = 0
        o_cnt = 0
        excluded_confs = {c.lower() for c in lg.exclude_power_conferences}

        for ev in payload.get("events", []):
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            competitors = comp.get("competitors") or []
            if len(competitors) != 2:
                continue

            home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

            # Filter out Power-5 conference clashes if this is our Mid-Major Basketball bucket
            if excluded_confs:
                h_conf = str((home_c.get("team") or {}).get("conferenceId") or "")
                # Also check groups/notes if present; keep match if at least one team is Mid-Major
                groups_name = str((comp.get("groups") or {}).get("shortName") or "").lower()
                if any(ec in groups_name for ec in excluded_confs) and h_conf in {"1", "2", "4", "7", "8", "23"}:
                    continue

            home_name = (home_c.get("team") or {}).get("displayName") or (home_c.get("team") or {}).get("name") or ""
            away_name = (away_c.get("team") or {}).get("displayName") or (away_c.get("team") or {}).get("name") or ""
            if not home_name or not away_name:
                continue

            home_abbr = (home_c.get("team") or {}).get("abbreviation") or ""
            away_abbr = (away_c.get("team") or {}).get("abbreviation") or ""

            kickoff = _parse_espn_iso(comp.get("date") or ev.get("date"))
            state = ((comp.get("status") or {}).get("type") or {}).get("state", "pre")
            completed = bool(((comp.get("status") or {}).get("type") or {}).get("completed", False))
            status = "completed" if completed else ("postponed" if state == "post" else "scheduled")

            h_score = int(float(home_c["score"])) if completed and home_c.get("score") is not None else None
            a_score = int(float(away_c["score"])) if completed and away_c.get("score") is not None else None

            hp1, hp2, hp3, hot = _extract_periods(lg.sport, home_c.get("linescores") or [])
            ap1, ap2, ap3, aot = _extract_periods(lg.sport, away_c.get("linescores") or [])

            # Extract soccer/hockey shots or corners from ESPN statistics array when present
            h_sot, a_sot, h_corners, a_corners, h_shots, a_shots = _extract_espn_team_stats(home_c, away_c)

            venue_obj = comp.get("venue") or {}
            venue_city = (venue_obj.get("address") or {}).get("city")

            rec = repo.upsert_match(
                {
                    "sport": lg.sport,
                    "league_id": lg.id,
                    "league_name": lg.name,
                    "tier": lg.tier,
                    "kickoff_utc": kickoff,
                    "status": status,
                    "home_team": home_name,
                    "away_team": away_name,
                    "venue_name": venue_obj.get("fullName"),
                    "venue_city": venue_city,
                    "home_score": h_score,
                    "away_score": a_score,
                    "went_overtime": hot or aot,
                    "home_p1": hp1,
                    "away_p1": ap1,
                    "home_p2": hp2,
                    "away_p2": ap2,
                    "home_p3": hp3,
                    "away_p3": ap3,
                    "home_shots": h_shots,
                    "away_shots": a_shots,
                    "home_sot": h_sot,
                    "away_sot": a_sot,
                    "home_corners": h_corners,
                    "away_corners": a_corners,
                    "source": "espn",
                }
            )
            m_cnt += 1

            # Extract scoreboard odds if upcoming
            if status == "scheduled":
                odds_arr = comp.get("odds") or []
                if odds_arr:
                    o_cnt += _save_espn_odds_dict(repo, rec.match_key, lg.sport, odds_arr[0], home_abbr, away_abbr)
                elif (kickoff - now).total_seconds() <= 36 * 3600 and lg.sport in ("basketball", "hockey"):
                    # Fetch ESPN core odds for upcoming 36h basketball/hockey games lacking inline odds
                    ev_id = ev.get("id")
                    if ev_id:
                        o_cnt += await _fetch_espn_core_odds(
                            client, repo, rec.match_key, lg.sport, lg.espn_slug, str(ev_id), home_abbr, away_abbr
                        )

        return (m_cnt, o_cnt)

    tasks = [fetch_day(lg, d) for lg in espn_leagues for d in dates]
    results = await asyncio.gather(*tasks)
    for mc, oc in results:
        matches_saved += mc
        odds_saved += oc

    return {"matches_upserted": matches_saved, "odds_upserted": odds_saved}


def _extract_espn_team_stats(
    home_c: dict[str, Any], away_c: dict[str, Any]
) -> tuple[int | None, int | None, int | None, int | None, int | None, int | None]:
    def stat_map(comp_obj: dict[str, Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        for st in comp_obj.get("statistics") or []:
            name = (st.get("name") or "").lower()
            dv = st.get("displayValue")
            if dv is not None:
                try:
                    out[name] = int(float(str(dv)))
                except ValueError:
                    pass
        return out

    hs = stat_map(home_c)
    as_ = stat_map(away_c)
    h_shots = hs.get("totalshots") or hs.get("shots")
    a_shots = as_.get("totalshots") or as_.get("shots")
    h_sot = hs.get("shotsontarget") or hs.get("shots")
    a_sot = as_.get("shotsontarget") or as_.get("shots")
    h_cor = hs.get("woncorners") or hs.get("cornerkicks")
    a_cor = as_.get("woncorners") or as_.get("cornerkicks")
    return (h_sot, a_sot, h_cor, a_cor, h_shots, a_shots)


async def _fetch_espn_core_odds(
    client: httpx.AsyncClient,
    repo: Repository,
    match_key: str,
    sport: str,
    slug: str | None,
    event_id: str,
    home_abbr: str,
    away_abbr: str,
) -> int:
    if not slug:
        return 0
    url = f"https://sports.core.api.espn.com/v2/sports/{sport}/leagues/{slug}/events/{event_id}/competitions/{event_id}/odds"
    try:
        resp = await client.get(url, timeout=6.0)
        if resp.status_code != 200:
            return 0
        items = resp.json().get("items") or []
        if not items:
            return 0
        return _save_espn_odds_dict(repo, match_key, sport, items[0], home_abbr, away_abbr)
    except Exception:
        return 0


def _save_espn_odds_dict(
    repo: Repository,
    match_key: str,
    sport: str,
    item: dict[str, Any],
    home_abbr: str,
    away_abbr: str,
) -> int:
    saved = 0
    # 1. Moneyline / 1X2
    hto = item.get("homeTeamOdds") or {}
    ato = item.get("awayTeamOdds") or {}
    dto = item.get("drawOdds") or {}

    h_ml = american_to_decimal(hto.get("moneyLine"))
    a_ml = american_to_decimal(ato.get("moneyLine"))
    d_ml = american_to_decimal(dto.get("moneyLine"))

    if sport == "soccer" and h_ml and d_ml and a_ml:
        ph, pd, pa = devig_three_way(h_ml, d_ml, a_ml)
        repo.upsert_odds(match_key, "espn_dk", "1x2", "home", 0.0, h_ml, ph)
        repo.upsert_odds(match_key, "espn_dk", "1x2", "draw", 0.0, d_ml, pd)
        repo.upsert_odds(match_key, "espn_dk", "1x2", "away", 0.0, a_ml, pa)
        dnb_h, dnb_a, p_dh, p_da = derive_dnb_from_1x2(h_ml, d_ml, a_ml)
        repo.upsert_odds(match_key, "espn_derived", "dnb", "home", 0.0, dnb_h, p_dh)
        repo.upsert_odds(match_key, "espn_derived", "dnb", "away", 0.0, dnb_a, p_da)
        saved += 5
    elif h_ml and a_ml:
        ph, pa = devig_two_way(h_ml, a_ml)
        mcode = "dnb" if sport == "hockey" else "moneyline"
        repo.upsert_odds(match_key, "espn_dk", mcode, "home", 0.0, h_ml, ph)
        repo.upsert_odds(match_key, "espn_dk", mcode, "away", 0.0, a_ml, pa)
        saved += 2

    # 2. Over/Under Total
    ou_val = item.get("overUnder")
    if ou_val is not None:
        try:
            line = float(ou_val)
            ov_odds = american_to_decimal(item.get("overOdds")) or 1.91
            un_odds = american_to_decimal(item.get("underOdds")) or 1.91
            p_ov, p_un = devig_two_way(ov_odds, un_odds)
            repo.upsert_odds(match_key, "espn_dk", "total", "over", line, ov_odds, p_ov)
            repo.upsert_odds(match_key, "espn_dk", "total", "under", line, un_odds, p_un)
            saved += 2
        except (TypeError, ValueError):
            pass

    # 3. Spread
    spread_line = _parse_spread_details(item.get("details"), home_abbr, away_abbr)
    if spread_line is None and item.get("spread") is not None:
        try:
            raw_sp = float(item["spread"])
            # ESPN 'spread' numeric field is relative to favorite; check favorite flag
            if hto.get("favorite") is True:
                spread_line = -abs(raw_sp)
            elif ato.get("favorite") is True:
                spread_line = abs(raw_sp)
        except (TypeError, ValueError):
            pass

    if spread_line is not None:
        h_sp_odds = american_to_decimal(hto.get("spreadOdds")) or 1.91
        a_sp_odds = american_to_decimal(ato.get("spreadOdds")) or 1.91
        p_hsp, p_asp = devig_two_way(h_sp_odds, a_sp_odds)
        repo.upsert_odds(match_key, "espn_dk", "spread", "home", spread_line, h_sp_odds, p_hsp)
        repo.upsert_odds(match_key, "espn_dk", "spread", "away", -spread_line, a_sp_odds, p_asp)
        saved += 2

    return saved
