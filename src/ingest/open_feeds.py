from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository
from src.ingest.odds_math import american_to_decimal, devig_two_way

logger = logging.getLogger(__name__)

HOCKEYTECH_AHL_KEY = "50c2cd9b5e18e390"


def _current_openligadb_season(now_utc: datetime | None = None) -> int:
    dt = now_utc or datetime.now(timezone.utc)
    return dt.year if dt.month >= 7 else (dt.year - 1)


async def sync_openligadb(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync Germany DEL2, DEL, 2. Bundesliga (bl2), and 3. Liga (bl3)
    with full period/half splits from OpenLigaDB (zero auth).
    """
    ol_leagues = [lg for lg in leagues if lg.enabled and lg.openligadb_shortcut]
    if not ol_leagues:
        return 0

    season = _current_openligadb_season()
    upserted = 0

    for lg in ol_leagues:
        url = f"https://api.openligadb.de/getmatchdata/{lg.openligadb_shortcut}/{season}"
        try:
            resp = await client.get(url, timeout=20.0)
            if resp.status_code != 200:
                continue
            matches: list[dict[str, Any]] = resp.json()
        except Exception as exc:
            logger.warning("OpenLigaDB fetch failed for %s: %s", lg.openligadb_shortcut, exc)
            continue

        for m in matches:
            t1 = (m.get("team1") or {}).get("teamName") or ""
            t2 = (m.get("team2") or {}).get("teamName") or ""
            dt_utc_str = m.get("matchDateTimeUTC") or m.get("matchDateTime")
            if not t1 or not t2 or not dt_utc_str:
                continue

            try:
                kickoff = datetime.fromisoformat(dt_utc_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue

            finished = bool(m.get("matchIsFinished", False))
            status = "completed" if finished else "scheduled"
            grp_name = str((m.get("group") or {}).get("groupName") or "").lower()
            is_ko = any(
                kw in grp_name
                for kw in ("playoff", "playdown", "finale", "viertelfinale", "halbfinale", "relegation", "pre-playoff")
            )
            comp_phase = "playoff_knockout" if is_ko else "regular_season"

            h_score: int | None = None
            a_score: int | None = None
            hp1: int | None = None
            ap1: int | None = None
            hp2: int | None = None
            ap2: int | None = None
            hp3: int | None = None
            ap3: int | None = None
            went_ot = False

            results_sorted = sorted(
                (m.get("matchResults") or []),
                key=lambda x: int(x.get("resultOrderID") or 0),
            )

            if lg.sport == "soccer":
                for res in results_sorted:
                    rname = (res.get("resultName") or "").lower()
                    p1_pts, p2_pts = res.get("pointsTeam1"), res.get("pointsTeam2")
                    if p1_pts is None or p2_pts is None:
                        continue
                    if "endergebnis" in rname or "endstand" in rname:
                        h_score, a_score = int(p1_pts), int(p2_pts)
                    elif "halbzeit" in rname:
                        hp1, ap1 = int(p1_pts), int(p2_pts)
                if finished and h_score is not None and hp1 is not None:
                    hp2 = max(0, h_score - hp1)
                    ap2 = max(0, (a_score or 0) - (ap1 or 0))

            # Extract exact goal-by-goal max lead timeline from OpenLigaDB `goals` array (for 1UP / 2UP settlement!)
            max_h_lead: int | None = None
            max_a_lead: int | None = None
            goals_arr = m.get("goals") or []
            if finished and lg.sport == "soccer" and goals_arr:
                max_h_lead = 0
                max_a_lead = 0
                for g_ev in sorted(goals_arr, key=lambda x: int(x.get("goalID") or 0)):
                    s1, s2 = g_ev.get("scoreTeam1"), g_ev.get("scoreTeam2")
                    if s1 is not None and s2 is not None:
                        diff = int(s1) - int(s2)
                        if diff > max_h_lead:
                            max_h_lead = diff
                        if -diff > max_a_lead:
                            max_a_lead = -diff
            else:
                # OpenLigaDB Hockey (DEL / DEL2): rows are cumulative scores ordered by resultOrderID (1.Drittel, 2.Drittel, 3.Drittel, Overtime, Penalty)
                cum_drittel: dict[int, tuple[int, int]] = {}
                final_pair: tuple[int, int] | None = None
                for res in results_sorted:
                    rname = (res.get("resultName") or "").lower()
                    p1_pts, p2_pts = res.get("pointsTeam1"), res.get("pointsTeam2")
                    if p1_pts is None or p2_pts is None:
                        continue
                    c1, c2 = int(p1_pts), int(p2_pts)
                    if "1.drittel" in rname or "1. drittel" in rname:
                        cum_drittel[1] = (c1, c2)
                        final_pair = (c1, c2)
                    elif "2.drittel" in rname or "2. drittel" in rname:
                        cum_drittel[2] = (c1, c2)
                        if (c1 + c2) >= sum(final_pair or (0, 0)):
                            final_pair = (c1, c2)
                    elif "3.drittel" in rname or "3. drittel" in rname:
                        # Guard against corrupt 0-0 3rd-period placeholder when 2nd period already had goals
                        prev_sum = sum(cum_drittel.get(2, (0, 0)))
                        if (c1 + c2) >= prev_sum:
                            cum_drittel[3] = (c1, c2)
                            final_pair = (c1, c2)
                        else:
                            final_pair = None
                    elif any(k in rname for k in ("overtime", "verlängerung", "penalty", "penaltyschießen")):
                        went_ot = True
                        if (c1 + c2) >= sum(final_pair or (0, 0)):
                            final_pair = (c1, c2)
                    elif "endergebnis" in rname or "endstand" in rname:
                        final_pair = (c1, c2)

                if finished and final_pair is not None and 3 in cum_drittel:
                    h_score, a_score = final_pair
                    c1_h, c1_a = cum_drittel.get(1, (0, 0))
                    c2_h, c2_a = cum_drittel.get(2, (c1_h, c1_a))
                    c3_h, c3_a = cum_drittel[3]
                    hp1, ap1 = c1_h, c1_a
                    hp2, ap2 = max(0, c2_h - c1_h), max(0, c2_a - c1_a)
                    hp3, ap3 = max(0, c3_h - c2_h), max(0, c3_a - c2_a)
                    if c3_h == c3_a or (h_score != c3_h or a_score != c3_a):
                        went_ot = True

            loc = m.get("location") or {}
            repo.upsert_match(
                {
                    "sport": lg.sport,
                    "league_id": lg.id,
                    "league_name": lg.name,
                    "tier": lg.tier,
                    "kickoff_utc": kickoff,
                    "status": status if (not finished or h_score is not None) else "scheduled",
                    "competition_phase": comp_phase,
                    "home_team": t1,
                    "away_team": t2,
                    "venue_name": loc.get("locationStadium"),
                    "venue_city": loc.get("locationCity"),
                    "home_score": h_score if finished else None,
                    "away_score": a_score if finished else None,
                    "went_overtime": went_ot,
                    "home_p1": hp1 if finished else None,
                    "away_p1": ap1 if finished else None,
                    "home_p2": hp2 if finished else None,
                    "away_p2": ap2 if finished else None,
                    "home_p3": hp3 if finished else None,
                    "away_p3": ap3 if finished else None,
                    "max_home_lead": max_h_lead if lg.sport == "soccer" else None,
                    "max_away_lead": max_a_lead if lg.sport == "soccer" else None,
                    "source": "openligadb",
                }
            )
            upserted += 1

    return upserted


async def sync_eurobasketball_incrowd(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync EuroLeague (E) & EuroCup (U — Non-Major European Basketball clubs)
    with full Quarter splits (Q1-Q4 + OT) from InCrowdSports public JSON feed (VPS-safe, zero auth).
    """
    eb_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "euroleague_domestic"), None)
    if not eb_cfg:
        return 0

    now = datetime.now(timezone.utc)
    season_yr = now.year if now.month >= 7 else (now.year - 1)
    upserted = 0

    for comp_code in ("E", "U"):
        url = (
            f"https://feeds.incrowdsports.com/provider/euroleague-feeds/v2/"
            f"competitions/{comp_code}/seasons/{comp_code}{season_yr}/games"
        )
        try:
            resp = await client.get(url, params={"limit": 400}, timeout=20.0)
            if resp.status_code != 200:
                continue
            games: list[dict[str, Any]] = resp.json().get("data") or []
        except Exception as exc:
            logger.warning("EuroBasketball (%s) sync warning: %s", comp_code, exc)
            continue

        for g in games:
            h_obj = g.get("home") or {}
            a_obj = g.get("away") or {}
            home = (h_obj.get("name") or "").strip()
            away = (a_obj.get("name") or "").strip()
            dt_str = g.get("date")
            if not home or not away or not dt_str:
                continue

            try:
                kickoff = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue

            st_raw = str(g.get("status") or "").lower()
            completed = st_raw in ("result", "final", "finished", "played")
            h_sc = int(h_obj["score"]) if completed and h_obj.get("score") is not None else None
            a_sc = int(a_obj["score"]) if completed and a_obj.get("score") is not None else None

            hq = h_obj.get("quarters") or {}
            aq = a_obj.get("quarters") or {}
            hq1 = int(hq["q1"]) if completed and hq.get("q1") is not None else None
            aq1 = int(aq["q1"]) if completed and aq.get("q1") is not None else None
            hp1 = (int(hq["q1"]) + int(hq["q2"])) if completed and hq.get("q1") is not None and hq.get("q2") is not None else None
            ap1 = (int(aq["q1"]) + int(aq["q2"])) if completed and aq.get("q1") is not None and aq.get("q2") is not None else None
            hp2 = (int(hq["q3"]) + int(hq["q4"])) if completed and hq.get("q3") is not None and hq.get("q4") is not None else None
            ap2 = (int(aq["q3"]) + int(aq["q4"])) if completed and aq.get("q3") is not None and aq.get("q4") is not None else None
            went_ot = bool(completed and (hq.get("ot1") is not None and int(hq.get("ot1") or 0) > 0))

            phase_str = str((g.get("phaseType") or {}).get("name") or g.get("phaseType") or "").lower()
            comp_phase = (
                "playoff_knockout"
                if any(k in phase_str for k in ("playoff", "play-in", "quarter", "semi", "final", "eighth"))
                else "regular_season"
            )
            venue_obj = g.get("venue") or {}
            repo.upsert_match(
                {
                    "sport": "basketball",
                    "league_id": eb_cfg.id,
                    "league_name": "EuroCup" if comp_code == "U" else "EuroLeague",
                    "tier": "non_major",
                    "kickoff_utc": kickoff,
                    "status": "completed" if (completed and h_sc is not None) else "scheduled",
                    "competition_phase": comp_phase,
                    "home_team": home,
                    "away_team": away,
                    "venue_name": venue_obj.get("name"),
                    "home_score": h_sc,
                    "away_score": a_sc,
                    "went_overtime": went_ot,
                    "home_q1": hq1,
                    "away_q1": aq1,
                    "home_p1": hp1,
                    "away_p1": ap1,
                    "home_p2": hp2,
                    "away_p2": ap2,
                    "source": f"incrowd_{comp_code.lower()}",
                }
            )
            upserted += 1

    return upserted


async def sync_nhl_web_api(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
    days_back: int = 20,
    days_ahead: int = 2,
) -> int:
    """
    Sync NHL fixtures, scores, Shots on Goal (SOG), and OT/SO flags directly
    from api-web.nhle.com (VPS-safe, zero auth).
    """
    nhl_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "nhl"), None)
    if not nhl_cfg:
        return 0

    now = datetime.now(timezone.utc)
    upserted = 0

    for offset in range(-days_back, days_ahead + 1):
        day_str = (now + timedelta(days=offset)).strftime("%Y-%m-%d")
        url = f"https://api-web.nhle.com/v1/score/{day_str}"
        try:
            resp = await client.get(url, timeout=10.0)
            if resp.status_code != 200:
                continue
            games: list[dict[str, Any]] = resp.json().get("games") or []
        except Exception:
            continue

        for g in games:
            ht = g.get("homeTeam") or {}
            at = g.get("awayTeam") or {}
            h_place = ((ht.get("placeName") or {}).get("default") or "").strip()
            h_name = ((ht.get("name") or {}).get("default") or "").strip()
            a_place = ((at.get("placeName") or {}).get("default") or "").strip()
            a_name = ((at.get("name") or {}).get("default") or "").strip()
            home_full = f"{h_place} {h_name}".strip() if h_place and h_place.lower() not in h_name.lower() else h_name
            away_full = f"{a_place} {a_name}".strip() if a_place and a_place.lower() not in a_name.lower() else a_name
            start_str = g.get("startTimeUTC")
            if not home_full or not away_full or not start_str:
                continue

            try:
                kickoff = datetime.fromisoformat(start_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue

            gstate = str(g.get("gameState") or "").upper()
            completed = gstate in ("OFF", "FINAL")
            h_sc = int(ht["score"]) if completed and ht.get("score") is not None else None
            a_sc = int(at["score"]) if completed and at.get("score") is not None else None
            last_per = str((g.get("gameOutcome") or {}).get("lastPeriodType") or "REG").upper()
            went_ot = completed and last_per != "REG"

            repo.upsert_match(
                {
                    "sport": "hockey",
                    "league_id": nhl_cfg.id,
                    "league_name": nhl_cfg.name,
                    "tier": nhl_cfg.tier,
                    "kickoff_utc": kickoff,
                    "status": "completed" if (completed and h_sc is not None) else "scheduled",
                    "home_team": home_full,
                    "away_team": away_full,
                    "venue_name": ((g.get("venue") or {}).get("default")),
                    "venue_city": h_place or None,
                    "home_score": h_sc,
                    "away_score": a_sc,
                    "went_overtime": went_ot,
                    "home_sot": int(ht["sog"]) if ht.get("sog") is not None else None,
                    "away_sot": int(at["sog"]) if at.get("sog") is not None else None,
                    "source": "nhl_web_api",
                }
            )
            upserted += 1

    return upserted


async def sync_nba_actionnetwork(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
    days_back: int = 20,
    days_ahead: int = 2,
) -> dict[str, int]:
    """
    VPS-safe NBA sync pulling exact 1st Quarter (Q1), 1st Half (1H), 2nd Half (2H),
    full-game scores, AND pre-match Q1 / 1H / Full-Game Total & Spread odds.
    """
    nba_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "nba"), None)
    if not nba_cfg:
        return {"matches_upserted": 0, "odds_upserted": 0}

    now = datetime.now(timezone.utc)
    m_cnt = 0
    o_cnt = 0

    for offset in range(-days_back, days_ahead + 1):
        ymd = (now + timedelta(days=offset)).strftime("%Y%m%d")
        url = f"https://api.actionnetwork.com/web/v2/scoreboard/nba?date={ymd}"
        try:
            resp = await client.get(url, timeout=10.0)
            if resp.status_code != 200:
                continue
            games: list[dict[str, Any]] = resp.json().get("games") or []
        except Exception:
            continue

        for g in games:
            teams = {int(t["id"]): t.get("full_name", "") for t in (g.get("teams") or []) if t.get("id")}
            hid = g.get("home_team_id")
            aid = g.get("away_team_id")
            home = (teams.get(int(hid), "") if hid else "").strip()
            away = (teams.get(int(aid), "") if aid else "").strip()
            st_iso = g.get("start_time")
            if not home or not away or not st_iso:
                continue

            try:
                kickoff = datetime.fromisoformat(st_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue

            g_status = str(g.get("status") or "").lower()
            completed = g_status in ("complete", "closed", "final")
            box = g.get("boxscore") or {}

            h_sc = int(box["total_home_points"]) if completed and box.get("total_home_points") is not None else None
            a_sc = int(box["total_away_points"]) if completed and box.get("total_away_points") is not None else None
            hp1 = int(box["total_home_firsthalf_points"]) if completed and box.get("total_home_firsthalf_points") is not None else None
            ap1 = int(box["total_away_firsthalf_points"]) if completed and box.get("total_away_firsthalf_points") is not None else None
            hp2 = int(box["total_home_secondhalf_points"]) if completed and box.get("total_home_secondhalf_points") is not None else None
            ap2 = int(box["total_away_secondhalf_points"]) if completed and box.get("total_away_secondhalf_points") is not None else None

            hq1: int | None = None
            aq1: int | None = None
            linescore = box.get("linescore") or []
            for ls in linescore:
                if str(ls.get("abbr")) == "1" or ls.get("id") == 1:
                    if completed and ls.get("home_points") is not None and ls.get("away_points") is not None:
                        hq1, aq1 = int(ls["home_points"]), int(ls["away_points"])
            went_ot = completed and len(linescore) > 4

            rec = repo.upsert_match(
                {
                    "sport": "basketball",
                    "league_id": nba_cfg.id,
                    "league_name": nba_cfg.name,
                    "tier": nba_cfg.tier,
                    "kickoff_utc": kickoff,
                    "status": "completed" if (completed and h_sc is not None) else "scheduled",
                    "home_team": home,
                    "away_team": away,
                    "home_score": h_sc,
                    "away_score": a_sc,
                    "went_overtime": went_ot,
                    "home_q1": hq1,
                    "away_q1": aq1,
                    "home_p1": hp1,
                    "away_p1": ap1,
                    "home_p2": hp2,
                    "away_p2": ap2,
                    "source": "actionnet_nba",
                }
            )
            m_cnt += 1

            # Extract upcoming Full-Game, 1st Half (h1_total), and 1st Quarter (q1_total) odds!
            if not completed:
                lo = box.get("latest_odds") or {}
                for period_key, mcode_tot, mcode_sp in (
                    ("game", "total", "spread"),
                    ("firsthalf", "h1_total", "h1_spread"),
                    ("firstquarter", "q1_total", "q1_spread"),
                ):
                    po = lo.get(period_key) or {}
                    tot_line = po.get("total")
                    ov_am, un_am = po.get("over"), po.get("under")
                    if tot_line is not None and ov_am is not None and un_am is not None:
                        ov_d = american_to_decimal(ov_am)
                        un_d = american_to_decimal(un_am)
                        if ov_d and un_d:
                            p_ov, p_un = devig_two_way(ov_d, un_d)
                            repo.upsert_odds(rec.match_key, "actionnet", mcode_tot, "over", float(tot_line), ov_d, p_ov)
                            repo.upsert_odds(rec.match_key, "actionnet", mcode_tot, "under", float(tot_line), un_d, p_un)
                            o_cnt += 2
                    sp_h = po.get("spread_home")
                    sp_h_am, sp_a_am = po.get("spread_home_line"), po.get("spread_away_line")
                    if sp_h is not None and sp_h_am is not None and sp_a_am is not None:
                        sh_d = american_to_decimal(sp_h_am)
                        sa_d = american_to_decimal(sp_a_am)
                        if sh_d and sa_d:
                            p_sh, p_sa = devig_two_way(sh_d, sa_d)
                            repo.upsert_odds(rec.match_key, "actionnet", mcode_sp, "home", float(sp_h), sh_d, p_sh)
                            repo.upsert_odds(rec.match_key, "actionnet", mcode_sp, "away", -float(sp_h), sa_d, p_sa)
                            o_cnt += 2

    return {"matches_upserted": m_cnt, "odds_upserted": o_cnt}


async def sync_ahl_hockeytech(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync AHL full regular-season schedule & results from HockeyTech public JSON feed.
    Essential for tracking AHL 3-in-3 overnight bus schedules.
    """
    ahl_cfg = next((lg for lg in leagues if lg.enabled and lg.hockeytech_client == "ahl"), None)
    if not ahl_cfg:
        return 0

    seasons_url = (
        "https://lscluster.hockeytech.com/feed/index.php"
        f"?feed=modulekit&view=seasons&key={HOCKEYTECH_AHL_KEY}&fmt=json&client_code=ahl&lang=en"
    )
    try:
        s_resp = await client.get(seasons_url, timeout=20.0)
        s_resp.raise_for_status()
        seasons = (s_resp.json().get("SiteKit") or {}).get("Seasons") or []
        reg_season = next(
            (s for s in seasons if str(s.get("career")) == "1" and "regular" in str(s.get("season_name", "")).lower()),
            seasons[0] if seasons else None,
        )
        if not reg_season:
            return 0
        season_id = reg_season["season_id"]

        sched_url = (
            "https://lscluster.hockeytech.com/feed/index.php"
            f"?feed=modulekit&view=schedule&key={HOCKEYTECH_AHL_KEY}&fmt=json&client_code=ahl&lang=en&season_id={season_id}"
        )
        resp = await client.get(sched_url, timeout=25.0)
        resp.raise_for_status()
        games: list[dict[str, Any]] = (resp.json().get("SiteKit") or {}).get("Schedule") or []
    except Exception as exc:
        logger.warning("AHL HockeyTech sync warning: %s", exc)
        return 0

    upserted = 0
    for g in games:
        home = (g.get("home_team_name") or "").strip()
        away = (g.get("visiting_team_name") or "").strip()
        iso_str = (g.get("GameDateISO8601") or g.get("date_time_played") or "").strip()
        if not home or not away or not iso_str:
            continue

        try:
            kickoff = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue

        is_final = str(g.get("final")) == "1" or "final" in str(g.get("game_status", "")).lower()
        status = "completed" if is_final else "scheduled"

        h_goals = int(g["home_goal_count"]) if is_final and str(g.get("home_goal_count", "")).isdigit() else None
        a_goals = int(g["visiting_goal_count"]) if is_final and str(g.get("visiting_goal_count", "")).isdigit() else None
        went_ot = str(g.get("overtime", "0")) != "0" or str(g.get("shootout", "0")) != "0"

        repo.upsert_match(
            {
                "sport": "hockey",
                "league_id": ahl_cfg.id,
                "league_name": ahl_cfg.name,
                "tier": ahl_cfg.tier,
                "kickoff_utc": kickoff,
                "status": status,
                "home_team": home,
                "away_team": away,
                "venue_name": g.get("venue_name"),
                "venue_city": g.get("venue_location") or g.get("home_team_city"),
                "home_score": h_goals,
                "away_score": a_goals,
                "went_overtime": went_ot,
                "source": "hockeytech_ahl",
            }
        )
        upserted += 1

    return upserted


async def sync_liiga_api(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync Finland Liiga full regular-season schedule, scores, exact P1/P2/P3 period splits,
    and OT/SO flags directly from the official public `liiga.fi/api/v2/games` JSON API.
    """
    liiga_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "fin_liiga"), None)
    if not liiga_cfg:
        return 0

    now = datetime.now(timezone.utc)
    # Liiga labels season by ending year (e.g. 2026-27 season -> season=2027)
    end_year = (now.year + 1) if now.month >= 7 else now.year
    url = f"https://liiga.fi/api/v2/games?tournament=runkosarja&season={end_year}"
    try:
        resp = await client.get(url, timeout=22.0)
        resp.raise_for_status()
        games: list[dict[str, Any]] = resp.json() or []
    except Exception as exc:
        logger.warning("Liiga API sync warning: %s", exc)
        return 0

    upserted = 0
    for g in games:
        ht = g.get("homeTeam") or {}
        at = g.get("awayTeam") or {}
        home = str(ht.get("teamName") or "").strip()
        away = str(at.get("teamName") or "").strip()
        start_str = str(g.get("start") or "").strip()
        if not home or not away or not start_str:
            continue

        try:
            kickoff = datetime.fromisoformat(start_str.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue

        ended = bool(g.get("ended"))
        h_sc = int(ht["goals"]) if ended and ht.get("goals") is not None else None
        a_sc = int(at["goals"]) if ended and at.get("goals") is not None else None
        fin_type = str(g.get("finishedType") or "").upper()
        went_ot = ended and fin_type not in ("", "ENDED_DURING_REGULAR_GAME_TIME")

        p_map: dict[int, tuple[int, int]] = {}
        for p in g.get("periods") or []:
            idx = p.get("index")
            if idx in (1, 2, 3) and p.get("homeTeamGoals") is not None and p.get("awayTeamGoals") is not None:
                p_map[int(idx)] = (int(p["homeTeamGoals"]), int(p["awayTeamGoals"]))

        hp1, ap1 = p_map.get(1, (None, None))
        hp2, ap2 = p_map.get(2, (None, None))
        hp3, ap3 = p_map.get(3, (None, None))

        rink = g.get("iceRink") if isinstance(g.get("iceRink"), dict) else {}
        repo.upsert_match(
            {
                "sport": "hockey",
                "league_id": liiga_cfg.id,
                "league_name": liiga_cfg.name,
                "tier": liiga_cfg.tier,
                "kickoff_utc": kickoff,
                "status": "completed" if (ended and h_sc is not None) else "scheduled",
                "home_team": home,
                "away_team": away,
                "venue_name": rink.get("name"),
                "venue_city": rink.get("city"),
                "venue_lat": float(rink["latitude"]) if rink.get("latitude") is not None else None,
                "venue_lon": float(rink["longitude"]) if rink.get("longitude") is not None else None,
                "home_score": h_sc,
                "away_score": a_sc,
                "went_overtime": went_ot,
                "home_p1": hp1,
                "away_p1": ap1,
                "home_p2": hp2,
                "away_p2": ap2,
                "home_p3": hp3,
                "away_p3": ap3,
                "source": "liiga_api_v2",
            }
        )
        upserted += 1

    return upserted


SHL_SERIES_MAP: dict[str, tuple[str, str]] = {
    # league_id: (seriesUuid, regular_season_gameTypeUuid)
    "swe_shl": ("qQ9-bb0bzEWUk", "qQ9-af37Ti40B"),
    "swe_allsvenskan": ("qQ9-594cW8OWD", "qQ9-af37Ti40B"),
}


async def sync_shl_and_allsvenskan_api(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync Sweden SHL and HockeyAllsvenskan full regular-season schedules, scores, and OT/SO flags
    directly from the official `shl.se/api/sports-v2/game-schedule` JSON API (dynamically discovering
    the current seasonUuid from shl.se/spelschema).
    """
    import re

    targets = [lg for lg in leagues if lg.enabled and lg.id in SHL_SERIES_MAP]
    if not targets:
        return 0

    season_uuid = "ndcf81nlb3"
    try:
        page = await client.get("https://www.shl.se/spelschema", timeout=15.0)
        if page.status_code == 200:
            m = re.search(r'seasonUuid["\':=\s]+([A-Za-z0-9_\-]+)', page.text)
            if m:
                season_uuid = m.group(1)
    except Exception as exc:
        logger.warning("SHL season discovery fallback (%s): %s", season_uuid, exc)

    upserted = 0
    for lg in targets:
        series_uuid, gtype_uuid = SHL_SERIES_MAP[lg.id]
        url = (
            "https://www.shl.se/api/sports-v2/game-schedule"
            f"?seasonUuid={season_uuid}&seriesUuid={series_uuid}&gameTypeUuid={gtype_uuid}&gamePlace=all&played=all"
        )
        try:
            resp = await client.get(url, timeout=20.0)
            resp.raise_for_status()
            games: list[dict[str, Any]] = (resp.json() or {}).get("gameInfo") or []
        except Exception as exc:
            logger.warning("SHL/Allsvenskan sync warning (%s): %s", lg.id, exc)
            continue

        for g in games:
            ht = g.get("homeTeamInfo") or {}
            at = g.get("awayTeamInfo") or {}
            h_names = ht.get("names") or {}
            a_names = at.get("names") or {}
            home = str(h_names.get("long") or h_names.get("short") or "").strip()
            away = str(a_names.get("long") or a_names.get("short") or "").strip()
            start_str = str(g.get("rawStartDateTime") or "").strip()
            if not home or not away or not start_str:
                continue

            try:
                kickoff = datetime.fromisoformat(start_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue

            state = str(g.get("state") or "").lower()
            is_final = state in ("post-game", "finished", "final")
            h_raw, a_raw = ht.get("score"), at.get("score")
            h_sc = int(h_raw) if (is_final and isinstance(h_raw, (int, float))) else None
            a_sc = int(a_raw) if (is_final and isinstance(a_raw, (int, float))) else None
            went_ot = is_final and (bool(g.get("overtime")) or bool(g.get("shootout")))

            repo.upsert_match(
                {
                    "sport": "hockey",
                    "league_id": lg.id,
                    "league_name": lg.name,
                    "tier": lg.tier,
                    "kickoff_utc": kickoff,
                    "status": "completed" if (is_final and h_sc is not None) else "scheduled",
                    "home_team": home,
                    "away_team": away,
                    "venue_name": (g.get("venueInfo") or {}).get("name"),
                    "home_score": h_sc,
                    "away_score": a_sc,
                    "went_overtime": went_ot,
                    "source": "shl_sports_v2",
                }
            )
            upserted += 1

    return upserted
