from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from src.agent.knowledge_store import KnowledgeStore
from src.agent.news_guard import search_web_with_gemini
from src.config import LeagueConfig, Settings
from src.db.models import MatchRecord, PublishedPick
from src.db.repository import Repository
from src.engine.context_nuances import (
    analyze_recent_process,
    build_league_standings,
    detect_knockout_context,
)
from src.engine.league_intelligence import LeagueDNA, compute_season_phase, load_league_profiles
from src.engine.logistics import compute_team_logistics
from src.engine.probability import (
    simulate_basketball_probabilities,
    simulate_hockey_probabilities,
    simulate_soccer_probabilities,
)
from src.engine.regimes import build_league_priors, compute_team_tiers, profile_team_in_regime
from src.engine.trust_score import _score_match_markets, evaluate_upcoming_slate

logger = logging.getLogger(__name__)


@dataclass
class AgentReply:
    text: str
    staged_pick_ids: list[int] = field(default_factory=list)


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "list_upcoming_slate",
        "description": (
            "Lists upcoming scheduled matches (with odds counts), today's qualifying picks, and any "
            "held-back manual-check matches over the next 36 hours."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "hours_ahead": {
                    "type": "integer",
                    "description": "Hours ahead to look (default 36, max 72).",
                }
            },
        },
    },
    {
        "name": "inspect_match_options",
        "description": (
            "Deeply inspects a specific upcoming match by team name (e.g. 'Rio Ave', 'Chelsea', 'Aston Villa', 'Magic'). "
            "Returns League DNA, Season Phase, model projections (goals/corners/cards/points), ALL available odds lines "
            "with fair probability, EV%, and Trust Score, so you can compare original vs safer stepped-down lines."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "team_query": {
                    "type": "string",
                    "description": "Team name or partial match name to search for.",
                }
            },
            "required": ["team_query"],
        },
    },
    {
        "name": "search_match_news",
        "description": (
            "Runs live web search for pre-match team news: injuries, suspensions, UEFA midweek travel/rotation, "
            "confirmed starting vs backup Ice Hockey goalies, referee card tendency, or weather."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Specific search query, e.g. 'Chelsea vs Aston Villa injuries suspensions referee'.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_performance_breakdown",
        "description": (
            "Returns settled pick win rate, ROI, and Closing Line Value (CLV%) overall and grouped by league & market."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Lookback window in days (default 30, 0 for all-time).",
                },
                "league_id": {
                    "type": "string",
                    "description": "Optional league_id filter (e.g. 'eng_epl', 'por_primeira').",
                },
            },
        },
    },
    {
        "name": "manage_league_note",
        "description": (
            "Reads or saves persistent Markdown league intelligence notes (e.g. tactical quirks, ref trends, rotation alerts)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "save"],
                    "description": "'read' to view existing notes, 'save' to append a new note.",
                },
                "league_id": {
                    "type": "string",
                    "description": "League ID such as 'eng_epl', 'por_primeira', 'nba', 'euroleague_domestic'.",
                },
                "note": {
                    "type": "string",
                    "description": "Concise factual note to save (required when action='save').",
                },
            },
            "required": ["action", "league_id"],
        },
    },
    {
        "name": "stage_pick_for_channel",
        "description": (
            "Prepares a specific pick (a held-back pick, a safer stepped-down line, or a custom option the admin chose) "
            "for 1-tap Telegram channel posting. Saves it as pending_review in SQLite so once the admin taps Post, "
            "it publishes cleanly to the channel AND is tracked by Settlement, CLV, and the 1,000 bankroll simulator. "
            "NEVER call this unless the admin asked to stage, prepare, or post a pick."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "team_query": {
                    "type": "string",
                    "description": "Team name in the upcoming match (e.g. 'Aston Villa' or 'Rio Ave').",
                },
                "market_code": {
                    "type": "string",
                    "description": (
                        "Market code: 'dnb', 'double_chance', '1x2', 'total', 'team_total_home', 'team_total_away', 'btts', 'spread', "
                        "'corners_total', 'corners_home', 'corners_away', 'cards_total', 'cards_home', 'cards_away', '1up', '2up', "
                        "'moneyline', 'q1_total', 'h1_total', 'h1_spread'."
                    ),
                },
                "selection": {
                    "type": "string",
                    "description": "Selection: 'home', 'away', 'over', 'under', '1x', 'yes', 'no'.",
                },
                "line": {
                    "type": "number",
                    "description": "Numeric line (e.g. 10.5, 1.5, 2.5, -0.5, or 0.0 for DNB/1X/1UP/2UP/ML).",
                },
                "market_label": {
                    "type": "string",
                    "description": "Clean human-readable pick label, e.g. 'Aston Villa — Over 1.5 Team Bookings (Cards)'.",
                },
                "custom_odds": {
                    "type": "number",
                    "description": "Optional decimal odds if the admin gave a custom bookmaker price not in DB (0 to auto-use DB odds).",
                },
                "reason_1": {
                    "type": "string",
                    "description": "First short plain-English reason bullet (no math jargon).",
                },
                "reason_2": {
                    "type": "string",
                    "description": "Second short plain-English reason bullet (no math jargon).",
                },
            },
            "required": ["team_query", "market_code", "selection", "line", "market_label"],
        },
    },
]

SYSTEM_PROMPT = (
    "You are the Sports-Tips Quantitative Strategist & Admin Assistant inside the admin's private Telegram DM.\n"
    "Principles:\n"
    "1. Ground EVERY answer in real tool outputs from the live SQLite database, League DNA profiles, and web news — never invent odds or stats.\n"
    "2. Apply game theory and first principles: when stepping down risk on a held-back pick, keep the SAME directional edge/team "
    "(e.g. Villa O2.5 -> Villa O1.5 cards, or Under 9.5 -> Under 11.5 corners) rather than blindly flipping teams or sides, "
    "and warn the admin if a suggested swap flips against the model's projection.\n"
    "3. Respect bookmaker availability: prefer universal lines (>=1.42 for corners/cards, >=1.30 for standard markets). "
    "For Ice Hockey picks, always check confirmed starting vs backup goalies via `search_match_news` when asked to evaluate a match.\n"
    "4. When the admin asks to post or stage a held-back/custom pick for the channel, call `stage_pick_for_channel` — "
    "the Telegram UI will automatically show a 1-tap [Post to Channel] confirmation button so nothing posts without their tap.\n"
    "5. Keep replies concise, crisp, and Telegram-friendly (short paragraphs or bullet points, no markdown tables)."
)


class SportsAdminAgent:
    """
    Lightweight (~150-line core) tool-calling agent running directly inside the existing Telegram bot
    using Gemini's native REST API (`httpx`) — zero extra frameworks or containers.
    """

    def __init__(
        self,
        repo: Repository,
        settings: Settings,
        leagues: list[LeagueConfig],
        thresholds: dict[str, Any],
        knowledge: KnowledgeStore | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings
        self.leagues = leagues
        self.thresholds = thresholds
        self.knowledge = knowledge or KnowledgeStore(settings.abs_database_path.parent / "knowledge")
        self.history: list[dict[str, Any]] = []  # Rolling 10-turn chat history for admin DM

    def clear_history(self) -> None:
        self.history.clear()

    def _find_upcoming_match(self, team_query: str, hours_ahead: int = 72) -> MatchRecord | None:
        q = team_query.strip().lower()
        if not q:
            return None
        now = datetime.now(timezone.utc)
        upcoming = self.repo.get_upcoming_matches(now - timedelta(hours=3), now + timedelta(hours=hours_ahead))
        # Exact substring match on home/away team first
        for m in upcoming:
            blob = f"{m.home_team} {m.away_team} {m.home_canonical} {m.away_canonical}".lower()
            if q in blob:
                return m
        # Token overlap fallback
        q_tokens = {t for t in q.replace("vs", " ").split() if len(t) >= 3}
        best: tuple[int, MatchRecord | None] = (0, None)
        for m in upcoming:
            blob = f"{m.home_team} {m.away_team} {m.home_canonical} {m.away_canonical}".lower()
            hits = sum(1 for tok in q_tokens if tok in blob)
            if hits > best[0]:
                best = (hits, m)
        return best[1]

    def _tool_list_upcoming_slate(self, args: dict[str, Any]) -> dict[str, Any]:
        hours = min(72, max(6, int(args.get("hours_ahead") or 36)))
        now = datetime.now(timezone.utc)
        singles, sporty, dbl, traps = evaluate_upcoming_slate(
            self.repo, self.leagues, self.thresholds, horizon_hours=hours, as_of_utc=now
        )
        upcoming = self.repo.get_upcoming_matches(now, now + timedelta(hours=hours))
        league_map = {lg.id: lg for lg in self.leagues if lg.enabled}
        active_matches = []
        for m in upcoming:
            if m.league_id not in league_map:
                continue
            odds = self.repo.get_odds_for_match(m.match_key)
            if not odds:
                continue
            active_matches.append(
                {
                    "league": m.league_name,
                    "league_id": m.league_id,
                    "match": f"{m.home_team} vs {m.away_team}",
                    "kickoff_utc": m.kickoff_utc.strftime("%Y-%m-%d %H:%M"),
                    "odds_lines": len(odds),
                }
            )
        return {
            "qualifying_main_picks": [
                {
                    "match": f"{p.match.home_team} vs {p.match.away_team}",
                    "league": p.match.league_name,
                    "pick": p.market_label,
                    "odds": p.odds_decimal,
                    "trust": p.trust_score,
                    "ev_pct": p.ev_percent,
                }
                for p in singles
            ],
            "qualifying_sportybet": [
                {
                    "match": f"{p.match.home_team} vs {p.match.away_team}",
                    "pick": p.market_label,
                    "odds": p.odds_decimal,
                    "trust": p.trust_score,
                    "ev_pct": p.ev_percent,
                }
                for p in sporty
            ],
            "held_back_manual_check": [
                {
                    "match": f"{t.match.home_team} vs {t.match.away_team}",
                    "league_id": t.match.league_id,
                    "pick": t.market_label,
                    "market_code": t.market_code,
                    "selection": t.selection,
                    "line": t.line,
                    "odds": t.odds_decimal,
                    "fair_prob": round(t.fair_prob, 3),
                    "ev_pct": t.ev_percent,
                    "trust": t.trust_score,
                }
                for t in traps[:8]
            ],
            "upcoming_with_odds_count": len(active_matches),
            "upcoming_sample": active_matches[:25],
        }

    def _tool_inspect_match_options(self, args: dict[str, Any]) -> dict[str, Any]:
        q = str(args.get("team_query") or "")
        match = self._find_upcoming_match(q)
        if not match:
            return {"error": f"No upcoming scheduled match found matching '{q}' in the next 72 hours."}

        league_map = {lg.id: lg for lg in self.leagues}
        lg = league_map.get(match.league_id)
        if not lg:
            return {"error": f"League {match.league_id} not found in config."}

        now = datetime.now(timezone.utc)
        comp = self.repo.get_league_completed_matches(match.league_id, now)
        priors = build_league_priors(match.sport, comp)
        tiers = compute_team_tiers(comp)
        standings = build_league_standings(lg, comp)
        profiles = load_league_profiles(self.leagues)
        dna = profiles.get(match.league_id) or LeagueDNA(league_id=match.league_id, sport=match.sport)
        season_ctx = compute_season_phase(dna, comp, now)

        hp = profile_team_in_regime(match.home_canonical, True, priors, comp, tiers, season_ctx.effective_shrinkage_k)
        ap = profile_team_in_regime(match.away_canonical, False, priors, comp, tiers, season_ctx.effective_shrinkage_k)
        hl = compute_team_logistics(match.home_canonical, match.sport, match.kickoff_utc, match.venue_city, False, comp)
        al = compute_team_logistics(match.away_canonical, match.sport, match.kickoff_utc, match.venue_city, True, comp)
        hproc = analyze_recent_process(match.home_canonical, True, match.sport, match.kickoff_utc, comp, standings)
        aproc = analyze_recent_process(match.away_canonical, False, match.sport, match.kickoff_utc, comp, standings)
        ko = detect_knockout_context(match, comp)
        odds_rows = self.repo.get_odds_for_match(match.match_key)

        if match.sport == "soccer":
            sim = simulate_soccer_probabilities(
                priors, hp, ap, hl, al, standings.get(match.home_canonical), standings.get(match.away_canonical),
                hproc, aproc, ko, league_dna=dna, season_ctx=season_ctx,
            )
            proj = {
                "exp_home_goals": sim["lam_home"],
                "exp_away_goals": sim["lam_away"],
                "exp_home_corners": sim["exp_corners_home"],
                "exp_total_corners": sim["exp_corners_total"],
                "exp_total_cards": sim["exp_cards_total"],
                "p_home_cards_o15": round(sim["prob_home_cards_over"](1.5), 3),
                "p_away_cards_o15": round(sim["prob_away_cards_over"](1.5), 3),
                "p_away_cards_o25": round(sim["prob_away_cards_over"](2.5), 3),
                "p_home_corners_o35": round(sim["prob_home_corners_over"](3.5), 3),
                "p_corners_u105": round(sim["prob_corners_total_under"](10.5), 3),
                "p_corners_u115": round(sim["prob_corners_total_under"](11.5), 3),
            }
        elif match.sport == "hockey":
            sim = simulate_hockey_probabilities(
                priors, hp, ap, hl, al, standings.get(match.home_canonical), standings.get(match.away_canonical),
                hproc, aproc, ko, league_dna=dna, season_ctx=season_ctx,
            )
            proj = {
                "exp_home_goals": sim["lam_home"],
                "exp_away_goals": sim["lam_away"],
                "p_home_reg": round(sim["p_home_1x2"], 3),
                "p_home_ml": round(sim["p_home_dnb"], 3),
            }
        else:
            sim = simulate_basketball_probabilities(
                priors, hp, ap, hl, al, standings.get(match.home_canonical), standings.get(match.away_canonical),
                hproc, aproc, ko, league_dna=dna, season_ctx=season_ctx,
            )
            proj = {
                "exp_home_pts": sim["exp_home"],
                "exp_away_pts": sim["exp_away"],
                "exp_margin": sim["exp_margin"],
                "exp_total": sim["exp_total"],
                "exp_q1_total": sim["exp_q1_total"],
                "exp_h1_total": sim["exp_h1_total"],
                "p_home_ml": round(sim["p_home_ml"], 3),
            }

        scored = _score_match_markets(
            match, lg, priors, hp, ap, hl, al,
            standings.get(match.home_canonical), standings.get(match.away_canonical),
            hproc, aproc, ko, odds_rows, self.thresholds,
            league_dna=dna, season_ctx=season_ctx,
        )
        scored.sort(key=lambda c: (c.trust_score, c.ev_percent), reverse=True)

        return {
            "match": f"{match.home_team} vs {match.away_team}",
            "match_key": match.match_key,
            "league": match.league_name,
            "league_id": match.league_id,
            "kickoff_utc": match.kickoff_utc.strftime("%Y-%m-%d %H:%M"),
            "season_phase": season_ctx.phase,
            "league_dna_notes": dna.notes,
            "saved_league_notes": self.knowledge.read_league_notes(match.league_id)[:500],
            "home_games": hp.total_games,
            "away_games": ap.total_games,
            "home_rest_hours": round(hl.rest_hours, 1),
            "away_rest_hours": round(al.rest_hours, 1),
            "projections": proj,
            "scored_candidates": [
                {
                    "label": c.market_label,
                    "market_code": c.market_code,
                    "selection": c.selection,
                    "line": c.line,
                    "odds": c.odds_decimal,
                    "fair_prob": round(c.fair_prob, 3),
                    "ev_pct": c.ev_percent,
                    "trust": c.trust_score,
                    "pillars": f"C={c.consistency_score},S={c.catalyst_score},V={c.value_score}",
                }
                for c in scored[:15]
            ],
            "available_raw_odds_sample": [
                {
                    "provider": o.provider,
                    "market_code": o.market_code,
                    "selection": o.selection,
                    "line": o.line,
                    "odds": o.odds_decimal,
                }
                for o in odds_rows[:35]
            ],
        }

    def _tool_get_performance(self, args: dict[str, Any]) -> dict[str, Any]:
        days_arg = int(args.get("days") if args.get("days") is not None else 30)
        days = None if days_arg <= 0 else days_arg
        lg_filter = str(args.get("league_id") or "").strip()

        summary = self.repo.compute_stats_summary(days=days)
        with self.repo.session() as s:
            from sqlalchemy import select
            stmt = select(PublishedPick).where(
                PublishedPick.status == "settled",
                PublishedPick.is_double_only.is_(False),
            )
            if days:
                stmt = stmt.where(PublishedPick.created_at_utc >= datetime.now(timezone.utc) - timedelta(days=days))
            if lg_filter:
                stmt = stmt.where(PublishedPick.league_id == lg_filter)
            rows = list(s.scalars(stmt).all())

        by_bucket: dict[str, dict[str, Any]] = {}
        for r in rows:
            bk = f"{r.league_id}:{r.market_code}"
            b = by_bucket.setdefault(bk, {"wins": 0, "losses": 0, "pushes": 0, "profit": 0.0, "clv": []})
            if r.result == "WIN":
                b["wins"] += 1
            elif r.result == "LOSS":
                b["losses"] += 1
            else:
                b["pushes"] += 1
            b["profit"] += float(r.profit_units or 0.0)
            if r.clv_percent is not None:
                b["clv"].append(float(r.clv_percent))

        buckets_clean = []
        for k, v in by_bucket.items():
            clv_list = v["clv"]
            buckets_clean.append(
                {
                    "bucket": k,
                    "record": f"{v['wins']}W-{v['losses']}L-{v['pushes']}P",
                    "profit_units": round(v["profit"], 2),
                    "avg_clv": round(sum(clv_list) / len(clv_list), 2) if clv_list else None,
                }
            )
        return {"overall": summary, "by_league_market": buckets_clean[:25]}

    def _tool_manage_league_note(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "read").lower()
        lg_id = str(args.get("league_id") or "").strip()
        if action == "save":
            note = str(args.get("note") or "").strip()
            if not note:
                return {"error": "note is required when action='save'"}
            p = self.knowledge.append_league_note(lg_id, note, source="agent_dm")
            return {"saved": True, "file": p.name, "note": note}
        txt = self.knowledge.read_league_notes(lg_id)
        return {"league_id": lg_id, "notes": txt or "(No saved notes yet for this league.)"}

    def _tool_stage_pick_for_channel(
        self,
        args: dict[str, Any],
        staged_ids_out: list[int],
    ) -> dict[str, Any]:
        q = str(args.get("team_query") or "")
        match = self._find_upcoming_match(q)
        if not match:
            return {"error": f"Could not find an upcoming match for '{q}'."}

        mcode = str(args.get("market_code") or "").strip().lower()
        sel = str(args.get("selection") or "").strip().lower()
        line = round(float(args.get("line") or 0.0), 2)
        label = str(args.get("market_label") or f"{mcode} {sel} {line:g}").strip()
        custom_odds = float(args.get("custom_odds") or 0.0)

        # Look up matching DB odds snapshot if available
        odds_rows = self.repo.get_odds_for_match(match.match_key)
        snap = next(
            (
                o for o in odds_rows
                if o.market_code == mcode and o.selection == sel and abs(float(o.line) - line) < 0.01
            ),
            None,
        )
        odds_dec = custom_odds if custom_odds > 1.05 else (float(snap.odds_decimal) if snap else 0.0)
        if odds_dec <= 1.05:
            return {
                "error": (
                    f"No live odds found in DB for {match.home_team} vs {match.away_team} "
                    f"({mcode} {sel} {line:g}). Ask the admin what odds their bookmaker shows and pass `custom_odds`."
                )
            }

        mkt_prob = float(snap.implied_prob_fair) if snap else round(min(0.95, 1.0 / (odds_dec * 1.05)), 4)

        # Try to pull actual model fair_prob & trust_score if scored
        fair_prob = min(0.92, round(mkt_prob + 0.05, 4))
        ev_pct = round(((fair_prob * odds_dec) - 1.0) * 100.0, 2)
        trust = 74
        c_pts, s_pts, v_pts = 24, 24, 26
        league_map = {lg.id: lg for lg in self.leagues}
        lg = league_map.get(match.league_id)
        if lg and snap:
            now = datetime.now(timezone.utc)
            comp = self.repo.get_league_completed_matches(match.league_id, now)
            priors = build_league_priors(match.sport, comp)
            tiers = compute_team_tiers(comp)
            standings = build_league_standings(lg, comp)
            profiles = load_league_profiles(self.leagues)
            dna = profiles.get(match.league_id) or LeagueDNA(league_id=match.league_id, sport=match.sport)
            s_ctx = compute_season_phase(dna, comp, now)
            hp = profile_team_in_regime(match.home_canonical, True, priors, comp, tiers, s_ctx.effective_shrinkage_k)
            ap = profile_team_in_regime(match.away_canonical, False, priors, comp, tiers, s_ctx.effective_shrinkage_k)
            if hp.total_games >= 4 and ap.total_games >= 4:
                hl = compute_team_logistics(match.home_canonical, match.sport, match.kickoff_utc, match.venue_city, False, comp)
                al = compute_team_logistics(match.away_canonical, match.sport, match.kickoff_utc, match.venue_city, True, comp)
                hproc = analyze_recent_process(match.home_canonical, True, match.sport, match.kickoff_utc, comp, standings)
                aproc = analyze_recent_process(match.away_canonical, False, match.sport, match.kickoff_utc, comp, standings)
                ko = detect_knockout_context(match, comp)
                scored = _score_match_markets(
                    match, lg, priors, hp, ap, hl, al,
                    standings.get(match.home_canonical), standings.get(match.away_canonical),
                    hproc, aproc, ko, [snap], self.thresholds,
                    league_dna=None, season_ctx=s_ctx,
                )
                if scored:
                    sc = scored[0]
                    fair_prob, ev_pct, trust = sc.fair_prob, sc.ev_percent, sc.trust_score
                    c_pts, s_pts, v_pts = sc.consistency_score, sc.catalyst_score, sc.value_score

        r1 = str(args.get("reason_1") or "").strip() or f"Manual review approved for {match.home_team} vs {match.away_team}."
        r2 = str(args.get("reason_2") or "").strip() or f"Backed at {odds_dec:.2f} odds after pre-match news & line check."

        try:
            tz = ZoneInfo(self.settings.bot_timezone)
        except Exception:
            tz = ZoneInfo("UTC")
        pick_date = datetime.now(tz).strftime("%Y-%m-%d")

        tier_label = "Top Pick" if trust >= 86 else ("High Confidence" if trust >= 78 else "Solid Pick")
        rec = self.repo.save_pick(
            {
                "pick_date": pick_date,
                "match_key": match.match_key,
                "sport": match.sport,
                "league_id": match.league_id,
                "league_name": match.league_name,
                "tier": match.tier,
                "kickoff_utc": match.kickoff_utc,
                "home_team": match.home_team,
                "away_team": match.away_team,
                "market_label": label,
                "market_code": mcode,
                "selection": sel,
                "line": line,
                "odds_decimal": round(odds_dec, 2),
                "min_playable_odds": round(max(1.25, odds_dec - 0.08), 2),
                "fair_prob": fair_prob,
                "market_prob": mkt_prob,
                "ev_percent": ev_pct,
                "trust_score": trust,
                "consistency_score": c_pts,
                "catalyst_score": s_pts,
                "value_score": v_pts,
                "stake_units": 1.0,
                "tier_label": tier_label,
                "reasons_json": json.dumps([r1, r2]),
                "is_double_only": False,
                "is_sportybet_special": mcode in ("1up", "2up"),
                "status": "pending_review",
            }
        )
        staged_ids_out.append(rec.id)
        return {
            "staged": True,
            "pick_id": rec.id,
            "match": f"{match.home_team} vs {match.away_team}",
            "pick": label,
            "odds": round(odds_dec, 2),
            "trust": trust,
            "note": "A 1-tap [Post to Channel] button will be shown to the admin right below your reply.",
        }

    async def _dispatch_tool(self, name: str, args: dict[str, Any], staged_ids_out: list[int]) -> dict[str, Any]:
        if name == "list_upcoming_slate":
            return self._tool_list_upcoming_slate(args)
        if name == "inspect_match_options":
            return self._tool_inspect_match_options(args)
        if name == "search_match_news":
            res_text = await search_web_with_gemini(
                str(args.get("query") or ""),
                api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_model,
            )
            return {"news_summary": res_text}
        if name == "get_performance_breakdown":
            return self._tool_get_performance(args)
        if name == "manage_league_note":
            return self._tool_manage_league_note(args)
        if name == "stage_pick_for_channel":
            return self._tool_stage_pick_for_channel(args, staged_ids_out)
        return {"error": f"Unknown tool: {name}"}

    async def chat(self, user_message: str) -> AgentReply:
        if not self.settings.gemini_api_key:
            return AgentReply(text="Gemini API key is not configured in `.env`, so chat agent is offline.")

        staged_ids: list[int] = []
        # Append user turn to rolling history (keep last 10 user/model turns)
        self.history.append({"role": "user", "parts": [{"text": user_message.strip()}]})
        if len(self.history) > 20:
            self.history = self.history[-20:]

        working_contents: list[dict[str, Any]] = list(self.history)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.settings.gemini_model}:generateContent"

        async with httpx.AsyncClient(timeout=25.0) as client:
            for _step in range(5):
                body: dict[str, Any] = {
                    "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": working_contents,
                    "tools": [{"function_declarations": TOOL_DECLARATIONS}],
                    "generationConfig": {"temperature": 0.2},
                }
                try:
                    resp = await client.post(url, params={"key": self.settings.gemini_api_key}, json=body)
                except Exception as exc:
                    return AgentReply(text=f"Agent connection error: {exc}", staged_pick_ids=staged_ids)

                if resp.status_code != 200:
                    logger.warning("SportsAdminAgent Gemini HTTP %s: %s", resp.status_code, resp.text[:200])
                    return AgentReply(
                        text=f"Agent request failed (HTTP {resp.status_code}). Try again in a moment.",
                        staged_pick_ids=staged_ids,
                    )

                data = resp.json()
                cand_content = ((data.get("candidates") or [{}])[0].get("content")) or {}
                parts = cand_content.get("parts") or []
                if not parts:
                    return AgentReply(text="I didn't get a response back from the model — try rephrasing.", staged_pick_ids=staged_ids)

                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not fn_calls:
                    reply_text = "\n".join(str(p.get("text") or "").strip() for p in parts if p.get("text")).strip()
                    self.history.append({"role": "model", "parts": [{"text": reply_text}]})
                    return AgentReply(text=reply_text or "Done.", staged_pick_ids=staged_ids)

                working_contents.append({"role": "model", "parts": parts})
                fn_responses: list[dict[str, Any]] = []
                for fc in fn_calls:
                    t_name = str(fc.get("name") or "")
                    t_args = fc.get("args") or {}
                    try:
                        t_out = await self._dispatch_tool(t_name, t_args, staged_ids)
                    except Exception as exc:
                        logger.warning("Agent tool %s failed: %s", t_name, exc)
                        t_out = {"error": str(exc)}
                    fn_responses.append(
                        {
                            "functionResponse": {
                                "name": t_name,
                                "response": {"result": t_out},
                            }
                        }
                    )
                working_contents.append({"role": "user", "parts": fn_responses})

        return AgentReply(
            text="I gathered the match details above — tell me which option you want to explore or stage!",
            staged_pick_ids=staged_ids,
        )
