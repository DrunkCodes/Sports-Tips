from __future__ import annotations

import hashlib
import html as html_lib
import io
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from src.config import LeagueConfig
from src.db.repository import Repository

logger = logging.getLogger(__name__)

POLISH_MONTHS: dict[str, int] = {
    "sty": 1, "lut": 2, "mar": 3, "kwi": 4, "maj": 5, "cze": 6,
    "lip": 7, "sie": 8, "wrz": 9, "paź": 10, "paz": 10, "lis": 11, "gru": 12,
}


def _read_xlsx_dicts(content: bytes) -> list[dict[str, str]]:
    """
    Lightweight zero-dependency `.xlsx` reader using Python's stdlib `zipfile` + `xml.etree.ElementTree`.
    Parses the first worksheet into a list of `{header: value}` dicts.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"a": sroot.tag.split("}")[0].strip("{")} if "}" in sroot.tag else {}
            for si in sroot.findall(".//a:si" if ns else ".//si", ns):
                txt = "".join(t.text or "" for t in si.findall(".//a:t" if ns else ".//t", ns))
                shared_strings.append(txt)

        sheets = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not sheets:
            return []
        root = ET.fromstring(z.read(sheets[0]))
        ns = {"a": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        rows = root.findall(".//a:row" if ns else ".//row", ns)
        if not rows:
            return []

        def col_idx(cell_ref: str) -> int:
            letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch) - ord("A") + 1)
            return max(0, idx - 1)

        def parse_row(r_el: ET.Element) -> list[str]:
            cells = r_el.findall("a:c" if ns else "c", ns)
            out: list[str] = []
            for c in cells:
                ci = col_idx(c.attrib.get("r", "")) if c.attrib.get("r") else len(out)
                while len(out) <= ci:
                    out.append("")
                t = c.attrib.get("t")
                v = c.find("a:v" if ns else "v", ns)
                if v is None or v.text is None:
                    val = ""
                elif t == "s":
                    s_idx = int(v.text)
                    val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                else:
                    val = v.text
                out[ci] = val.strip()
            return out

        headers = parse_row(rows[0])
        records: list[dict[str, str]] = []
        for r_el in rows[1:]:
            vals = parse_row(r_el)
            if not any(vals):
                continue
            rec = {headers[i]: (vals[i] if i < len(vals) else "") for i in range(len(headers)) if headers[i]}
            records.append(rec)
        return records


def _excel_serial_to_utc(serial_str: str) -> datetime | None:
    try:
        days = float(serial_str)
        if days < 35000 or days > 60000:
            return None
        # Excel epoch: 1899-12-30
        return datetime(1899, 12, 30, 12, 0, tzinfo=timezone.utc) + timedelta(days=int(days))
    except (TypeError, ValueError):
        return None


def _safe_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


async def sync_tennis_data_uk(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
    recent_days: int = 240,
) -> int:
    """
    Sync ATP & WTA Tour completed matches (Surface, Court, Sets, Games, Ranks) directly from
    `tennis-data.co.uk` official current-year `.xlsx` files (zero-key, zero external deps).
    Uses deterministic 50/50 side assignment so neutral-court tennis never creates fake home bias!
    """
    atp_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "atp_tour"), None)
    wta_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "wta_tour"), None)
    if not atp_cfg and not wta_cfg:
        return 0

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=recent_days)
    yr = now.year

    try:
        page = await client.get("https://www.tennis-data.co.uk/alldata.php", timeout=15.0)
        page.raise_for_status()
        html_txt = page.text
    except Exception as exc:
        logger.warning("Tennis-Data index fetch warning: %s", exc)
        return 0

    targets: list[tuple[LeagueConfig, str]] = []
    if atp_cfg:
        m_atp = re.search(rf'href="([^"]*{yr}/{yr}\.xlsx)"', html_txt, re.I) or re.search(rf'href="([^"]*{yr-1}/{yr-1}\.xlsx)"', html_txt, re.I)
        if m_atp:
            targets.append((atp_cfg, "https://www.tennis-data.co.uk/" + m_atp.group(1).lstrip("/")))
    if wta_cfg:
        m_wta = re.search(rf'href="([^"]*{yr}w/{yr}\.xlsx)"', html_txt, re.I) or re.search(rf'href="([^"]*{yr-1}w/{yr-1}\.xlsx)"', html_txt, re.I)
        if m_wta:
            targets.append((wta_cfg, "https://www.tennis-data.co.uk/" + m_wta.group(1).lstrip("/")))

    upserted = 0
    for lg, url in targets:
        try:
            rx = await client.get(url, timeout=25.0)
            rx.raise_for_status()
            rows = _read_xlsx_dicts(rx.content)
        except Exception as exc:
            logger.warning("Tennis-Data xlsx fetch warning (%s): %s", lg.id, exc)
            continue

        for row in rows:
            winner = (row.get("Winner") or "").strip()
            loser = (row.get("Loser") or "").strip()
            ko = _excel_serial_to_utc(row.get("Date", ""))
            if not winner or not loser or not ko or ko < cutoff:
                continue
            comment = (row.get("Comment") or "").lower()
            if "walkover" in comment or "retired" in comment:
                continue

            w_sets = _safe_int(row.get("Wsets"))
            l_sets = _safe_int(row.get("Lsets"))
            if w_sets is None or l_sets is None:
                continue

            w_games = sum(_safe_int(row.get(f"W{k}")) or 0 for k in range(1, 6))
            l_games = sum(_safe_int(row.get(f"L{k}")) or 0 for k in range(1, 6))
            surface = (row.get("Surface") or "Hard").strip()
            court = (row.get("Court") or "Outdoor").strip()
            best_of = _safe_int(row.get("Best of")) or 3
            went_decider = (w_sets + l_sets) >= best_of

            # Deterministic 50/50 side assignment so neutral-court tennis has zero artificial home bias!
            digest = hashlib.md5(f"{ko.strftime('%Y-%m-%d')}:{winner}:{loser}".encode("utf-8")).digest()[0]
            winner_as_home = (digest % 2 == 0)
            h_team, a_team = (winner, loser) if winner_as_home else (loser, winner)
            h_sets, a_sets = (w_sets, l_sets) if winner_as_home else (l_sets, w_sets)
            h_gms, a_gms = (w_games, l_games) if winner_as_home else (l_games, w_games)

            repo.upsert_match(
                {
                    "sport": "tennis",
                    "league_id": lg.id,
                    "league_name": lg.name,
                    "tier": lg.tier,
                    "kickoff_utc": ko,
                    "status": "completed",
                    "home_team": h_team,
                    "away_team": a_team,
                    "venue_name": f"{surface} ({court})",
                    "venue_city": (row.get("Location") or "").strip() or None,
                    "home_score": h_sets,
                    "away_score": a_sets,
                    "went_overtime": went_decider,
                    "home_p1": h_gms if h_gms > 0 else None,
                    "away_p1": a_gms if a_gms > 0 else None,
                    "source": "tennis_data_uk",
                }
            )
            upserted += 1

    return upserted


async def sync_danish_handball(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync Denmark Herre Håndbold Ligaen full regular-season schedule & completed scores
    from `tophaandbold.dk/kampprogram/herre-haandbold-ligaen` (zero-key public HTML).
    """
    hb_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "den_herreligaen"), None)
    if not hb_cfg:
        return 0

    url = "https://tophaandbold.dk/kampprogram/herre-haandbold-ligaen"
    try:
        resp = await client.get(url, timeout=20.0)
        resp.raise_for_status()
        txt = resp.text
    except Exception as exc:
        logger.warning("Danish Handball sync warning: %s", exc)
        return 0

    cph = ZoneInfo("Europe/Copenhagen")
    blocks = re.split(r'<div class="match-program__row\b[^>]*>', txt)[1:]
    upserted = 0

    for blk in blocks:
        m_dt = re.search(r'match-program__row__date">\s*(\d{2}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*<', blk)
        teams = re.findall(r'match-program__row__team">\s*(?:<img[^>]*>)?\s*([^<]+?)\s*</div>', blk, re.S)
        if not m_dt or len(teams) < 2:
            continue

        try:
            local_dt = datetime.strptime(m_dt.group(1).strip(), "%d-%m-%y %H:%M").replace(tzinfo=cph)
            kickoff = local_dt.astimezone(timezone.utc)
        except ValueError:
            continue

        home = html_lib.unescape(re.sub(r"\s+", " ", teams[0]).strip())
        away = html_lib.unescape(re.sub(r"\s+", " ", teams[1]).strip())
        if not home or not away:
            continue

        m_sc = re.search(r'match-program__row__score">\s*(\d{1,2})\s*-\s*(\d{1,2})\s*<', blk)
        h_sc = int(m_sc.group(1)) if m_sc else None
        a_sc = int(m_sc.group(2)) if m_sc else None

        repo.upsert_match(
            {
                "sport": "handball",
                "league_id": hb_cfg.id,
                "league_name": hb_cfg.name,
                "tier": hb_cfg.tier,
                "kickoff_utc": kickoff,
                "status": "completed" if (h_sc is not None and a_sc is not None) else "scheduled",
                "home_team": home,
                "away_team": away,
                "home_score": h_sc,
                "away_score": a_sc,
                "source": "tophaandbold_dk",
            }
        )
        upserted += 1

    return upserted


def _infer_polish_season_dt(date_str: str, now_utc: datetime) -> datetime | None:
    # Example: "niedziela, 13 gru, 15:00"
    m = re.search(r"(\d{1,2})\s+([a-ząćęłńóśźż]{3,4}),?\s+(\d{1,2}):(\d{2})", date_str.lower())
    if not m:
        return None
    day = int(m.group(1))
    mon_key = m.group(2)[:3]
    month = POLISH_MONTHS.get(mon_key) or POLISH_MONTHS.get(m.group(2))
    if not month:
        return None
    hour, minute = int(m.group(3)), int(m.group(4))
    # European volleyball season runs Sep..May: months 8..12 belong to season_start_year, months 1..7 to season_start_year+1
    season_start_year = now_utc.year if now_utc.month >= 8 else (now_utc.year - 1)
    yr = season_start_year if month >= 8 else (season_start_year + 1)
    try:
        local_dt = datetime(yr, month, day, hour, minute, tzinfo=ZoneInfo("Europe/Warsaw"))
        return local_dt.astimezone(timezone.utc)
    except ValueError:
        return None


async def sync_polish_plusliga_volleyball(
    client: httpx.AsyncClient,
    repo: Repository,
    leagues: list[LeagueConfig],
) -> int:
    """
    Sync Poland PlusLiga Volleyball full regular-season schedule & completed set scores (3-0, 3-1, 3-2)
    directly from `plusliga.pl/games.html` (zero-key public HTML).
    """
    vb_cfg = next((lg for lg in leagues if lg.enabled and lg.id == "pol_plusliga"), None)
    if not vb_cfg:
        return 0

    url = "https://www.plusliga.pl/games.html"
    try:
        resp = await client.get(url, timeout=20.0)
        resp.raise_for_status()
        txt = resp.text
    except Exception as exc:
        logger.warning("Poland PlusLiga Volleyball sync warning: %s", exc)
        return 0

    now = datetime.now(timezone.utc)
    warsaw = ZoneInfo("Europe/Warsaw")
    cards = txt.split('data-game-id="')[1:]
    upserted = 0

    for card in cards:
        # Format A (Main full-season list): <div class="game-date">...<span>16.10.2026, 17:30</span>
        kickoff: datetime | None = None
        m_full_dt = re.search(r'<div class="game-date">.*?<span>\s*(\d{2}\.\d{2}\.\d{4}),?\s*(\d{2}:\d{2})\s*</span>', card, re.S)
        if m_full_dt:
            try:
                local_dt = datetime.strptime(f"{m_full_dt.group(1)} {m_full_dt.group(2)}", "%d.%m.%Y %H:%M").replace(tzinfo=warsaw)
                kickoff = local_dt.astimezone(timezone.utc)
            except ValueError:
                kickoff = None
        else:
            # Format B (Top carousel widget): <div class="date">niedziela, 13 gru, 15:00</div>
            m_dt = re.search(r'<div class="date">([^<]+)</div>', card)
            if m_dt:
                kickoff = _infer_polish_season_dt(m_dt.group(1), now)

        if not kickoff:
            continue

        names = re.findall(r'<div class="notranslate game-team[^"]*"[^>]*>\s*([^<]+?)\s*</div>', card, re.S)
        if len(names) < 2:
            names = re.findall(r'<div class="name notranslate">([^<]+)</div>', card)
        if len(names) < 2:
            continue

        home = html_lib.unescape(re.sub(r"\s+", " ", names[0]).strip())
        away = html_lib.unescape(re.sub(r"\s+", " ", names[1]).strip())
        if not home or not away:
            continue

        m_sa = re.search(r'data-synced-games-content="setsTeamA"[^>]*>\s*(\d+)\s*<', card)
        m_sb = re.search(r'data-synced-games-content="setsTeamB"[^>]*>\s*(\d+)\s*<', card)
        h_sets = int(m_sa.group(1)) if (m_sa and m_sb) else None
        a_sets = int(m_sb.group(1)) if (m_sa and m_sb) else None
        # Only mark completed if match actually reached 3 sets by winner (best-of-5 finished!)
        is_finished = (h_sets is not None and a_sets is not None and max(h_sets, a_sets) >= 3)

        repo.upsert_match(
            {
                "sport": "volleyball",
                "league_id": vb_cfg.id,
                "league_name": vb_cfg.name,
                "tier": vb_cfg.tier,
                "kickoff_utc": kickoff,
                "status": "completed" if is_finished else "scheduled",
                "home_team": home,
                "away_team": away,
                "home_score": h_sets if is_finished else None,
                "away_score": a_sets if is_finished else None,
                "went_overtime": bool(is_finished and h_sets is not None and a_sets is not None and (h_sets + a_sets) == 5),
                "source": "plusliga_pl",
            }
        )
        upserted += 1

    return upserted
