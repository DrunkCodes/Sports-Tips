from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from src.engine.trust_score import CandidatePick

logger = logging.getLogger(__name__)


@dataclass
class NewsVerdict:
    verdict: str = "CONFIRM"  # CONFIRM | STEP_DOWN | VETO
    note: str = ""
    safer_suggestion: str = ""


async def search_web_with_gemini(
    query: str,
    api_key: str,
    model: str = "gemini-3-flash-preview",
    timeout: float = 18.0,
) -> str:
    """
    Runs live Google Search grounding through Gemini's native REST API (`google_search` tool).
    Zero extra search API keys or SDKs required.
    """
    if not api_key:
        return "Live web search unavailable (GEMINI_API_KEY not configured)."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Use Google Search to gather factual, current sports news for the query below. "
                            "Focus strictly on injuries, suspensions, lineup rotation, midweek European (UCL/UEL/UECL) fatigue, "
                            "referee card tendency, confirmed starting vs backup goalie (for Ice Hockey), or weather. "
                            "Keep response concise (3-5 bullet points max). "
                            "If no notable news is found, state that clearly.\n\n"
                            f"QUERY: {query}"
                        )
                    }
                ],
            }
        ],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1},
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, params={"key": api_key}, json=body)
            if resp.status_code != 200:
                logger.warning("Gemini grounded search HTTP %s: %s", resp.status_code, resp.text[:160])
                return f"Search temporarily unavailable (HTTP {resp.status_code})."
            data = resp.json()
            parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            text_chunks = [str(p.get("text") or "").strip() for p in parts if p.get("text")]
            return "\n".join(text_chunks).strip() or "No relevant team news found."
    except Exception as exc:
        logger.warning("Gemini grounded search failed: %s", exc)
        return f"Search error: {exc}"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


async def check_pick_pre_match_news(
    cand: CandidatePick,
    api_key: str,
    model: str = "gemini-3-flash-preview",
    league_note: str = "",
) -> NewsVerdict:
    """
    Qualitative Pre-Match Guard running strictly on finalist picks & held-back traps.
    Checks live injuries, suspensions, UEFA midweek rotation, or referee news via Gemini Google Search.
    """
    if not api_key:
        return NewsVerdict(verdict="CONFIRM", note="")

    ko_day = cand.match.kickoff_utc.strftime("%Y-%m-%d")
    prompt = (
        "You are a disciplined quantitative sports betting risk officer.\n"
        "Use Google Search to check pre-match team news for the fixture below.\n"
        f"MATCH: {cand.match.home_team} vs {cand.match.away_team} ({cand.match.league_name}, {ko_day})\n"
        f"PROPOSED PICK: {cand.market_label} @ {cand.odds_decimal:.2f}\n"
        f"MODEL REASONS: {'; '.join(cand.reasons[:2])}\n"
        + (f"LEAGUE NOTES: {league_note[:400]}\n" if league_note else "")
        + "\nCheck ONLY for material risks that invalidate this specific market:\n"
        "- Key striker/playmaker/goalkeeper/NBA star ruled OUT or suspended\n"
        "- Heavy lineup rotation (e.g. resting starters before/after UCL/UEL/UECL or already qualified)\n"
        "- For Ice Hockey (NHL/AHL/SHL/DEL/Liiga): confirmed BACKUP GOALIE starting (especially for the team we are backing) or #1 goalie injured/rested, plus top-line scratches\n"
        "- For Cards/Bookings: lenient referee or suspended enforcers\n"
        "- For Totals/Corners: extreme weather or tactical shift\n\n"
        "DECISION RULES:\n"
        "- CONFIRM: No major red flags (default when news is normal or unavailable).\n"
        "- STEP_DOWN: Moderate concern; keep the SAME team/side direction but suggest a safer adjacent line.\n"
        "- VETO: Confirmed major injury/suspension/rotation that directly breaks this exact bet.\n\n"
        "Return ONLY valid JSON: "
        '{"verdict": "CONFIRM"|"STEP_DOWN"|"VETO", "note": "max 18 word factual summary", "safer_suggestion": "optional same-side line or empty string"}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1},
    }

    try:
        async with httpx.AsyncClient(timeout=18.0) as client:
            resp = await client.post(url, params={"key": api_key}, json=body)
            if resp.status_code != 200:
                logger.warning("Pre-match news guard HTTP %s for %s", resp.status_code, cand.match.home_team)
                return NewsVerdict(verdict="CONFIRM", note="")
            data = resp.json()
            parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            raw_text = "\n".join(str(p.get("text") or "") for p in parts if p.get("text")).strip()
            parsed = _extract_json_object(raw_text)
            if not parsed:
                return NewsVerdict(verdict="CONFIRM", note="")
            v = str(parsed.get("verdict") or "CONFIRM").upper().strip()
            if v not in ("CONFIRM", "STEP_DOWN", "VETO"):
                v = "CONFIRM"
            return NewsVerdict(
                verdict=v,
                note=str(parsed.get("note") or "").strip()[:180],
                safer_suggestion=str(parsed.get("safer_suggestion") or "").strip()[:120],
            )
    except Exception as exc:
        logger.warning("Pre-match news guard fallback CONFIRM (%s): %s", cand.match.home_team, exc)
        return NewsVerdict(verdict="CONFIRM", note="")


async def run_news_guard_batch(
    candidates: list[CandidatePick],
    api_key: str,
    model: str = "gemini-3-flash-preview",
    league_notes_map: dict[str, str] | None = None,
) -> dict[str, NewsVerdict]:
    """
    Runs the pre-match news guard concurrently (capped at 4 parallel calls) for a small batch of finalists.
    Returns mapping of `{match_key}:{market_code}:{selection}:{line}` -> NewsVerdict.
    """
    if not api_key or not candidates:
        return {}

    sem = asyncio.Semaphore(4)
    notes_map = league_notes_map or {}

    async def _one(c: CandidatePick) -> tuple[str, NewsVerdict]:
        key = f"{c.match.match_key}:{c.market_code}:{c.selection}:{c.line}"
        async with sem:
            verdict = await check_pick_pre_match_news(
                c, api_key=api_key, model=model, league_note=notes_map.get(c.match.league_id, "")
            )
            return (key, verdict)

    pairs = await asyncio.gather(*(_one(c) for c in candidates))
    return dict(pairs)
