from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.odds_math import derive_dnb_from_1x2, devig_three_way, devig_two_way
from src.utils.team_matching import strip_accents, team_similarity

logger = logging.getLogger(__name__)

KAMBI_BASE = "https://eu-offering-api.kambicdn.com/offering/v2018/paf"

KAMBI_SPORT_ENDPOINTS = {
    "soccer": "football",
    "hockey": "ice_hockey",
    "basketball": "basketball",
    "tennis": "tennis",
    "handball": "handball",
    "volleyball": "volleyball",
}


def _match_kambi_league(event_obj: dict[str, Any], sport: str, sport_leagues: list[LeagueConfig]) -> LeagueConfig | None:
    group = strip_accents(str(event_obj.get("group") or "")).strip().lower()
    path_names = [strip_accents(str(p.get("englishName") or "")).strip().lower() for p in (event_obj.get("path") or [])]
    path_blob = " | ".join(path_names + [group])
    home_l = str(event_obj.get("homeName") or "").lower()
    away_l = str(event_obj.get("awayName") or "").lower()

    # Dedicated Tennis matching: allow WTA women's tour, block doubles & low-tier ITF/Challenger/UTR
    if sport == "tennis":
        if "/" in home_l or "/" in away_l or "doubles" in path_blob:
            return None
        if any(w in path_blob for w in ("itf", "challenger", "utr", "exhibition", "junior", "125k")):
            return None
        if "wta" in path_blob:
            return next((lg for lg in sport_leagues if lg.id == "wta_tour"), None)
        if "atp" in path_blob:
            return next((lg for lg in sport_leagues if lg.id == "atp_tour"), None)
        return None

    # Ignore domestic cup competitions, women's leagues, and youth/reserve divisions for men's team sports
    if any(w in group for w in ("cup", "copa", "pokal", "coupe", "trofeo", "trophy", "shield", "supercup")):
        return None
    fixture_blob = f"{path_blob} | {home_l} | {away_l}"
    if any(w in fixture_blob for w in ("(w)", "women", "frauen", "femin", "u21", "u23", "u19", "u18", "youth", "reserves", "premier league 2", "pl2")):
        return None

    for lg in sport_leagues:
        if not lg.kambi_terms:
            continue
        terms = [strip_accents(t).lower() for t in lg.kambi_terms]
        country_l = strip_accents(lg.country).lower()
        if country_l not in ("north america", "europe", "usa"):
            if country_l not in path_blob:
                continue
        if any(term == group or (len(term) >= 5 and term in group) for term in terms):
            return lg
    return None


async def sync_kambi_odds(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> dict[str, int]:
    """
    Pull live pre-match odds + secondary derivative markets (DNB, Team Over 1.5, BTTS,
    Totals, Spreads, Team Corners) from Kambi Public CDN (zero key, zero credit cap).
    """
    now = datetime.now(timezone.utc)
    horizon = now + timedelta(hours=40)
    odds_saved = 0
    events_matched = 0
    deep_fetch_queue: list[tuple[str, str, int, str, str]] = []  # (match_key, sport, kambi_event_id, home, away)

    for sport, kambi_slug in KAMBI_SPORT_ENDPOINTS.items():
        sport_leagues = [lg for lg in leagues if lg.enabled and lg.sport == sport]
        if not sport_leagues:
            continue

        url = f"{KAMBI_BASE}/listView/{kambi_slug}.json?lang=en_GB&market=GB&useCombined=true"
        try:
            resp = await client.get(url, timeout=18.0)
            if resp.status_code != 200:
                continue
            events = resp.json().get("events") or []
        except Exception as exc:
            logger.warning("Kambi listView fetch warning (%s): %s", kambi_slug, exc)
            continue

        for wrapper in events:
            ev = wrapper.get("event") or {}
            if ev.get("state") == "STARTED":
                continue
            home = (ev.get("homeName") or "").strip()
            away = (ev.get("awayName") or "").strip()
            start_str = ev.get("start")
            if not home or not away or not start_str:
                continue

            try:
                kickoff = datetime.fromisoformat(start_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue

            if kickoff < now or kickoff > horizon:
                continue

            matched_lg = _match_kambi_league(ev, sport, sport_leagues)
            db_match = repo.find_scheduled_match_for_odds(
                sport=sport,
                league_id=matched_lg.id if matched_lg else None,
                kickoff_utc=kickoff,
                home_team=home,
                away_team=away,
            )
            if not db_match and matched_lg:
                # Register upcoming scheduled fixture for Kambi-tracked secondary leagues & ATP/WTA Tour
                venue_hint = None
                if sport == "tennis":
                    grp = str(ev.get("group") or "").strip()
                    venue_hint = grp or None
                db_match = repo.upsert_match(
                    {
                        "sport": sport,
                        "league_id": matched_lg.id,
                        "league_name": matched_lg.name,
                        "tier": matched_lg.tier,
                        "kickoff_utc": kickoff,
                        "status": "scheduled",
                        "home_team": home,
                        "away_team": away,
                        "venue_name": venue_hint,
                        "source": "kambi_schedule",
                    }
                )

            if not db_match:
                continue

            events_matched += 1
            odds_saved += _parse_kambi_bet_offers(
                repo, db_match.match_key, sport, wrapper.get("betOffers") or [],
                home_team=home, away_team=away,
            )

            ev_id = ev.get("id")
            if ev_id and (kickoff - now).total_seconds() <= 30 * 3600:
                deep_fetch_queue.append((db_match.match_key, sport, int(ev_id), home, away))

    # Fetch rich secondary betOffers (Team Totals, BTTS, DNB, Team Corners & Cards) for upcoming 30h matches
    sem = asyncio.Semaphore(6)

    async def fetch_event_markets(mkey: str, sp: str, eid: int, h_name: str, a_name: str) -> int:
        ev_url = f"{KAMBI_BASE}/betoffer/event/{eid}.json?lang=en_GB&market=GB"
        async with sem:
            try:
                r = await client.get(ev_url, timeout=10.0)
                if r.status_code != 200:
                    return 0
                offers = r.json().get("betOffers") or []
                return _parse_kambi_bet_offers(repo, mkey, sp, offers, home_team=h_name, away_team=a_name)
            except Exception:
                return 0

    # Cap deep per-event fetches to 60 upcoming matches per run to stay fast & polite
    if deep_fetch_queue:
        extra_counts = await asyncio.gather(
            *(fetch_event_markets(mk, sp, eid, hn, an) for mk, sp, eid, hn, an in deep_fetch_queue[:60])
        )
        odds_saved += sum(extra_counts)

    return {"events_matched": events_matched, "odds_upserted": odds_saved}


def _detect_kambi_team_side(label_norm: str, home_team: str, away_team: str) -> str | None:
    """
    Identifies whether a Kambi team-specific market like:
      - 'total goals by aston villa'
      - 'total points by detroit pistons - including overtime'
      - 'total corners by leeds united'
      - 'total goals by home team'
    belongs to the Home side or Away side.
    """
    if "by home team" in label_norm or "home team " in label_norm:
        return "home"
    if "by away team" in label_norm or "away team " in label_norm:
        return "away"
    if " by " not in label_norm or not home_team or not away_team:
        return None
    team_part = label_norm.split(" by ", 1)[1].split(" - ", 1)[0].strip()
    if not team_part or "the player" in team_part or "player" in team_part:
        return None

    h_norm = strip_accents(home_team).lower().strip()
    a_norm = strip_accents(away_team).lower().strip()
    if team_part == h_norm:
        return "home"
    if team_part == a_norm:
        return "away"
    sim_h = team_similarity(team_part, home_team)
    sim_a = team_similarity(team_part, away_team)
    if sim_h >= 0.72 and sim_h > sim_a + 0.08:
        return "home"
    if sim_a >= 0.72 and sim_a > sim_h + 0.08:
        return "away"
    return None


def _parse_kambi_bet_offers(
    repo: Repository,
    match_key: str,
    sport: str,
    bet_offers: list[dict[str, Any]],
    home_team: str = "",
    away_team: str = "",
) -> int:
    saved = 0
    for bo in bet_offers:
        crit = bo.get("criterion") or {}
        label = strip_accents(str(crit.get("englishLabel") or crit.get("label") or "")).lower().strip()
        bo_type = str((bo.get("betOfferType") or {}).get("englishName") or "").lower()
        outcomes = [o for o in (bo.get("outcomes") or []) if o.get("status") == "OPEN" and o.get("odds")]
        if len(outcomes) < 2:
            continue

        is_period_or_player = any(
            w in label for w in ("1st half", "2nd half", "quarter", "period", "0:00", "interval", "player", "odd/even", "shot")
        )

        # 1. Full Time / Regular Time 1X2
        if label in ("full time", "regular time", "match odds - regular time", "1x2") and len(outcomes) == 3:
            o_map = {str(o.get("type")): float(o["odds"]) / 1000.0 for o in outcomes}
            oh, od, oa = o_map.get("OT_ONE"), o_map.get("OT_CROSS"), o_map.get("OT_TWO")
            if oh and od and oa:
                ph, pd, pa = devig_three_way(oh, od, oa)
                repo.upsert_odds(match_key, "kambi", "1x2", "home", 0.0, oh, ph)
                repo.upsert_odds(match_key, "kambi", "1x2", "draw", 0.0, od, pd)
                repo.upsert_odds(match_key, "kambi", "1x2", "away", 0.0, oa, pa)
                dh, da, pdh, pda = derive_dnb_from_1x2(oh, od, oa)
                repo.upsert_odds(match_key, "kambi_derived", "dnb", "home", 0.0, dh, pdh)
                repo.upsert_odds(match_key, "kambi_derived", "dnb", "away", 0.0, da, pda)
                saved += 5

        # 2. Draw No Bet or Moneyline (Including OT) — strictly exclude Spreads/Handicaps & Totals!
        elif (
            (
                "draw no bet" in label
                or label in (
                    "match odds",
                    "moneyline",
                    "moneyline - including overtime",
                    "match odds - including overtime",
                    "winner (incl. overtime)",
                )
                or (
                    "including overtime" in label
                    and bo_type == "match"
                    and "handicap" not in label
                    and "spread" not in label
                    and "total" not in label
                )
            )
            and len(outcomes) == 2
            and all(o.get("line") is None for o in outcomes)
        ):
            o_map = {str(o.get("type")): float(o["odds"]) / 1000.0 for o in outcomes}
            oh, oa = o_map.get("OT_ONE"), o_map.get("OT_TWO")
            if oh and oa:
                ph, pa = devig_two_way(oh, oa)
                mcode = "dnb" if ("draw no bet" in label or sport == "hockey") else "moneyline"
                repo.upsert_odds(match_key, "kambi", mcode, "home", 0.0, oh, ph)
                repo.upsert_odds(match_key, "kambi", mcode, "away", 0.0, oa, pa)
                saved += 2

        # 3. Both Teams To Score
        elif label == "both teams to score" and len(outcomes) == 2:
            o_map = {str(o.get("type")): float(o["odds"]) / 1000.0 for o in outcomes}
            oy, on = o_map.get("OT_YES"), o_map.get("OT_NO")
            if oy and on:
                py, pn = devig_two_way(oy, on)
                repo.upsert_odds(match_key, "kambi", "btts", "yes", 0.0, oy, py)
                repo.upsert_odds(match_key, "kambi", "btts", "no", 0.0, on, pn)
                saved += 2

        # 4. Single-Team Total Goals / Points (Home OR Away across Soccer, Basketball, Hockey, Handball!)
        elif (
            not is_period_or_player
            and len(outcomes) == 2
            and (
                (sport in ("soccer", "handball") and (label.startswith("total goals by ") or "team total goals" in label))
                or (
                    sport == "hockey"
                    and (label.startswith("total goals by ") or "team total goals" in label)
                    and ("including overtime" in label or "regular time" not in label)
                )
                or (
                    sport == "basketball"
                    and (label.startswith("total points by ") or "team total points" in label)
                    and ("including overtime" in label or " - " not in label)
                )
            )
        ):
            side = _detect_kambi_team_side(label, home_team, away_team)
            if side in ("home", "away"):
                saved += _save_kambi_over_under(repo, match_key, f"team_total_{side}", outcomes)

        # 5. Single-Team & Match Corners / Bookings (Cards)
        elif (
            not is_period_or_player
            and len(outcomes) == 2
            and (label.startswith("total corners by ") or "team total corners" in label)
        ):
            side = _detect_kambi_team_side(label, home_team, away_team)
            if side in ("home", "away"):
                saved += _save_kambi_over_under(repo, match_key, f"corners_{side}", outcomes)

        elif label in ("total corners", "total corners - regular time") and len(outcomes) == 2:
            saved += _save_kambi_over_under(repo, match_key, "corners_total", outcomes)

        elif label in ("total cards", "total bookings", "total cards - regular time") and len(outcomes) == 2:
            saved += _save_kambi_over_under(repo, match_key, "cards_total", outcomes)

        elif (
            not is_period_or_player
            and len(outcomes) == 2
            and (
                label.startswith("total cards by ")
                or label.startswith("total bookings by ")
                or "team total cards" in label
            )
        ):
            side = _detect_kambi_team_side(label, home_team, away_team)
            if side in ("home", "away"):
                saved += _save_kambi_over_under(repo, match_key, f"cards_{side}", outcomes)

        # 6. Basketball & Handball 1st Half / 1st Quarter Totals
        elif sport == "basketball" and label in ("total points - 1st half", "1st half - total points") and len(outcomes) == 2:
            saved += _save_kambi_over_under(repo, match_key, "h1_total", outcomes)

        elif sport == "handball" and label in ("total goals - 1st half", "1st half - total goals") and len(outcomes) == 2:
            saved += _save_kambi_over_under(repo, match_key, "h1_total", outcomes)

        elif sport == "basketball" and label in ("total points - quarter 1", "total points - 1st quarter", "quarter 1 - total points") and len(outcomes) == 2:
            saved += _save_kambi_over_under(repo, match_key, "q1_total", outcomes)

        # 7. Match Total Goals / Total Points / Total Games (Tennis)
        elif label in (
            "total goals",
            "total goals - regular time",
            "total points",
            "total points - including overtime",
            "total games",
        ) and len(outcomes) == 2:
            saved += _save_kambi_over_under(repo, match_key, "total", outcomes)

        # 8. Basketball 1st Half & 1st Quarter Spreads
        elif sport == "basketball" and label in ("handicap - 1st half", "handicap - quarter 1") and len(outcomes) == 2:
            mcode_p = "h1_spread" if "half" in label else "q1_spread"
            o_home = next((o for o in outcomes if o.get("type") == "OT_ONE"), None)
            o_away = next((o for o in outcomes if o.get("type") == "OT_TWO"), None)
            if o_home and o_away and o_home.get("line") is not None:
                hline = float(o_home["line"]) / 1000.0
                oh = float(o_home["odds"]) / 1000.0
                oa = float(o_away["odds"]) / 1000.0
                ph, pa = devig_two_way(oh, oa)
                repo.upsert_odds(match_key, "kambi", mcode_p, "home", hline, oh, ph)
                repo.upsert_odds(match_key, "kambi", mcode_p, "away", -hline, oa, pa)
                saved += 2

        # 8b. Set Handicap (Tennis & Volleyball: -1.5 / +1.5 sets!)
        elif sport in ("tennis", "volleyball") and label == "set handicap" and len(outcomes) == 2:
            o_home = next((o for o in outcomes if o.get("type") == "OT_ONE"), None)
            o_away = next((o for o in outcomes if o.get("type") == "OT_TWO"), None)
            if o_home and o_away and o_home.get("line") is not None:
                hline = float(o_home["line"]) / 1000.0
                oh = float(o_home["odds"]) / 1000.0
                oa = float(o_away["odds"]) / 1000.0
                ph, pa = devig_two_way(oh, oa)
                repo.upsert_odds(match_key, "kambi", "set_spread", "home", hline, oh, ph)
                repo.upsert_odds(match_key, "kambi", "set_spread", "away", -hline, oa, pa)
                saved += 2

        # 9. Full-Game Handicap / Spread (exclude period/corner/tennis-game/volleyball-point handicaps)
        elif ("handicap" in bo_type or "handicap" in label or "point spread" in label) and "3-way" not in label and len(outcomes) == 2:
            if (
                sport not in ("tennis", "volleyball")
                and "half" not in label
                and "period" not in label
                and "quarter" not in label
                and "corner" not in label
                and "set" not in label
            ):
                o_home = next((o for o in outcomes if o.get("type") == "OT_ONE"), None)
                o_away = next((o for o in outcomes if o.get("type") == "OT_TWO"), None)
                if o_home and o_away and o_home.get("line") is not None:
                    hline = float(o_home["line"]) / 1000.0
                    oh = float(o_home["odds"]) / 1000.0
                    oa = float(o_away["odds"]) / 1000.0
                    ph, pa = devig_two_way(oh, oa)
                    repo.upsert_odds(match_key, "kambi", "spread", "home", hline, oh, ph)
                    repo.upsert_odds(match_key, "kambi", "spread", "away", -hline, oa, pa)
                    saved += 2

    return saved


def _save_kambi_over_under(
    repo: Repository,
    match_key: str,
    market_code: str,
    outcomes: list[dict[str, Any]],
) -> int:
    o_ov = next((o for o in outcomes if o.get("type") == "OT_OVER"), None)
    o_un = next((o for o in outcomes if o.get("type") == "OT_UNDER"), None)
    if not o_ov or not o_un or o_ov.get("line") is None:
        return 0
    line = float(o_ov["line"]) / 1000.0
    ov = float(o_ov["odds"]) / 1000.0
    un = float(o_un["odds"]) / 1000.0
    # Skip Kambi-only extreme alt corner/card lines (e.g. Under 12.5 @ 1.32 / Over 12.5 @ 3.00) missing on most bookies
    if market_code in ("corners_total", "corners_home", "corners_away", "cards_total", "cards_home", "cards_away"):
        if not (1.42 <= ov <= 2.45 or 1.42 <= un <= 2.45):
            return 0
    p_ov, p_un = devig_two_way(ov, un)
    repo.upsert_odds(match_key, "kambi", market_code, "over", line, ov, p_ov)
    repo.upsert_odds(match_key, "kambi", market_code, "under", line, un, p_un)
    return 2
