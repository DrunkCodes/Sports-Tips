from __future__ import annotations

import csv
import io
import logging
from datetime import datetime, timezone
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.odds_math import derive_dnb_from_1x2, devig_three_way, devig_two_way

logger = logging.getLogger(__name__)


def current_fduk_season_code(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(timezone.utc)
    start_year = dt.year if dt.month >= 7 else (dt.year - 1)
    end_year = start_year + 1
    return f"{str(start_year)[-2:]}{str(end_year)[-2:]}"


def _parse_int(val: str | None) -> int | None:
    if val is None or val.strip() == "":
        return None
    try:
        return int(float(val.strip()))
    except ValueError:
        return None


def _parse_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    try:
        v = float(val.strip())
        return v if v > 0 else None
    except ValueError:
        return None


def _parse_fduk_datetime(date_str: str, time_str: str | None) -> datetime | None:
    date_str = (date_str or "").strip()
    if not date_str:
        return None
    t_str = (time_str or "15:00").strip() or "15:00"
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
        try:
            return datetime.strptime(f"{date_str} {t_str}", fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6), reraise=True)
async def _fetch_csv_text(client: httpx.AsyncClient, url: str) -> str:
    resp = await client.get(url, timeout=20.0)
    resp.raise_for_status()
    return resp.content.decode("utf-8-sig", errors="replace")


async def sync_football_data_uk(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> dict[str, int]:
    """
    Sync completed current-season CSVs + upcoming fixtures.csv (with pre-match odds)
    from Football-Data.co.uk for all configured soccer leagues with fduk_code.
    """
    fduk_map: dict[str, LeagueConfig] = {
        lg.fduk_code: lg for lg in leagues if lg.sport == "soccer" and lg.enabled and lg.fduk_code
    }
    if not fduk_map:
        return {"historical_upserted": 0, "fixtures_upserted": 0, "odds_upserted": 0}

    season_code = current_fduk_season_code()
    hist_count = 0
    fix_count = 0
    odds_count = 0

    # 1. Completed current-season league CSVs
    for code, lg in fduk_map.items():
        url = f"https://www.football-data.co.uk/mmz4281/{season_code}/{code}.csv"
        try:
            text = await _fetch_csv_text(client, url)
        except Exception as exc:
            logger.warning("FDUK season CSV fetch skipped for %s (%s): %s", code, url, exc)
            continue

        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            home = (row.get("HomeTeam") or "").strip()
            away = (row.get("AwayTeam") or "").strip()
            kickoff = _parse_fduk_datetime(row.get("Date", ""), row.get("Time"))
            if not home or not away or not kickoff:
                continue

            fthg = _parse_int(row.get("FTHG"))
            ftag = _parse_int(row.get("FTAG"))
            hthg = _parse_int(row.get("HTHG"))
            htag = _parse_int(row.get("HTAG"))

            status = "completed" if (fthg is not None and ftag is not None) else "scheduled"
            home_p2 = (fthg - hthg) if (fthg is not None and hthg is not None and fthg >= hthg) else None
            away_p2 = (ftag - htag) if (ftag is not None and htag is not None and ftag >= htag) else None

            hy, ay = _parse_int(row.get("HY")), _parse_int(row.get("AY"))
            hr, ar = _parse_int(row.get("HR")) or 0, _parse_int(row.get("AR")) or 0
            # Standard booking card count (Yellow=1, Red=2 booking points on European books)
            h_cards = (hy + 2 * hr) if hy is not None else None
            a_cards = (ay + 2 * ar) if ay is not None else None

            repo.upsert_match(
                {
                    "sport": "soccer",
                    "league_id": lg.id,
                    "league_name": lg.name,
                    "tier": lg.tier,
                    "kickoff_utc": kickoff,
                    "status": status,
                    "home_team": home,
                    "away_team": away,
                    "home_score": fthg,
                    "away_score": ftag,
                    "home_p1": hthg,
                    "away_p1": htag,
                    "home_p2": home_p2,
                    "away_p2": away_p2,
                    "home_shots": _parse_int(row.get("HS")),
                    "away_shots": _parse_int(row.get("AS")),
                    "home_sot": _parse_int(row.get("HST")),
                    "away_sot": _parse_int(row.get("AST")),
                    "home_corners": _parse_int(row.get("HC")),
                    "away_corners": _parse_int(row.get("AC")),
                    "home_cards": h_cards,
                    "away_cards": a_cards,
                    "source": "football_data_uk",
                }
            )
            hist_count += 1

    # 2. Upcoming fixtures.csv + Pre-Match Odds
    fix_url = "https://www.football-data.co.uk/fixtures.csv"
    try:
        fix_text = await _fetch_csv_text(client, fix_url)
        reader = csv.DictReader(io.StringIO(fix_text))
        for row in reader:
            div = (row.get("Div") or "").strip()
            lg = fduk_map.get(div)
            if not lg:
                continue
            home = (row.get("HomeTeam") or "").strip()
            away = (row.get("AwayTeam") or "").strip()
            kickoff = _parse_fduk_datetime(row.get("Date", ""), row.get("Time"))
            if not home or not away or not kickoff:
                continue

            rec = repo.upsert_match(
                {
                    "sport": "soccer",
                    "league_id": lg.id,
                    "league_name": lg.name,
                    "tier": lg.tier,
                    "kickoff_utc": kickoff,
                    "status": "scheduled",
                    "home_team": home,
                    "away_team": away,
                    "source": "football_data_uk_fixtures",
                }
            )
            fix_count += 1
            odds_count += _extract_fduk_row_odds(repo, rec.match_key, row)
    except Exception as exc:
        logger.warning("FDUK fixtures.csv sync warning: %s", exc)

    return {
        "historical_upserted": hist_count,
        "fixtures_upserted": fix_count,
        "odds_upserted": odds_count,
    }


def _extract_fduk_row_odds(repo: Repository, match_key: str, row: dict[str, Any]) -> int:
    saved = 0
    oh = _parse_float(row.get("AvgH")) or _parse_float(row.get("B365H"))
    od = _parse_float(row.get("AvgD")) or _parse_float(row.get("B365D"))
    oa = _parse_float(row.get("AvgA")) or _parse_float(row.get("B365A"))

    if oh and od and oa:
        ph, pd, pa = devig_three_way(oh, od, oa)
        repo.upsert_odds(match_key, "fduk_avg", "1x2", "home", 0.0, oh, ph)
        repo.upsert_odds(match_key, "fduk_avg", "1x2", "draw", 0.0, od, pd)
        repo.upsert_odds(match_key, "fduk_avg", "1x2", "away", 0.0, oa, pa)
        saved += 3

        # Derived Draw-No-Bet & Double Chance 1X
        dnb_h, dnb_a, p_dnb_h, p_dnb_a = derive_dnb_from_1x2(oh, od, oa)
        repo.upsert_odds(match_key, "fduk_derived", "dnb", "home", 0.0, dnb_h, p_dnb_h)
        repo.upsert_odds(match_key, "fduk_derived", "dnb", "away", 0.0, dnb_a, p_dnb_a)
        p_1x = ph + pd
        if 0.05 < p_1x < 0.96:
            dc_1x_odds = round(1.0 / min(0.98, p_1x * 1.045), 3)
            repo.upsert_odds(match_key, "fduk_derived", "double_chance", "1x", 0.0, dc_1x_odds, p_1x)
        saved += 3

    o_over = _parse_float(row.get("Avg>2.5")) or _parse_float(row.get("B365>2.5"))
    o_under = _parse_float(row.get("Avg<2.5")) or _parse_float(row.get("B365<2.5"))
    if o_over and o_under:
        p_ov, p_un = devig_two_way(o_over, o_under)
        repo.upsert_odds(match_key, "fduk_avg", "total", "over", 2.5, o_over, p_ov)
        repo.upsert_odds(match_key, "fduk_avg", "total", "under", 2.5, o_under, p_un)
        saved += 2

    ah_line_str = (row.get("AHh") or "").strip()
    if ah_line_str:
        try:
            ah_line = float(ah_line_str)
            ahh = _parse_float(row.get("AvgAHH")) or _parse_float(row.get("B365AHH"))
            aha = _parse_float(row.get("AvgAHA")) or _parse_float(row.get("B365AHA"))
            if ahh and aha:
                p_ahh, p_aha = devig_two_way(ahh, aha)
                repo.upsert_odds(match_key, "fduk_avg", "spread", "home", ah_line, ahh, p_ahh)
                repo.upsert_odds(match_key, "fduk_avg", "spread", "away", -ah_line, aha, p_aha)
                saved += 2
        except ValueError:
            pass

    return saved
