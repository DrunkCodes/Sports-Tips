from __future__ import annotations

import asyncio
import json
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import httpx

from src.engine.trust_score import CandidatePick

logger = logging.getLogger(__name__)

FALLBACK_GEMINI_MODELS = ("gemini-2.5-flash",)
NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_NVIDIA_MODELS = ("nvidia/nemotron-3.5-super-vl-120b-a12b",)


def strip_thinking_tags(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE)
    return cleaned.strip()


@dataclass
class NewsVerdict:
    verdict: str = "CONFIRM"  # CONFIRM | STEP_DOWN | VETO
    note: str = ""
    safer_suggestion: str = ""


async def fetch_google_news_rss(
    query: str,
    max_items: int = 6,
    timeout: float = 10.0,
) -> list[dict[str, str]]:
    """
    Zero-key, zero-quota live sports news search via Google News RSS.
    Fast (~250ms), works cleanly from cloud VPS IPs, and consumes zero Gemini API quota.
    """
    q = query.strip()
    if not q:
        return []
    url = "https://news.google.com/rss/search"
    params = {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SportsTipsBot/3.0)"}
    try:
        async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=timeout) as client:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                logger.warning("Google News RSS HTTP %s for query '%s'", resp.status_code, q)
                return []
            root = ET.fromstring(resp.text)
            items = root.findall(".//item")[:max_items]
            out: list[dict[str, str]] = []
            for it in items:
                title = (it.findtext("title") or "").strip()
                pub = (it.findtext("pubDate") or "").strip()
                src = (it.findtext("source") or "").strip()
                if title:
                    out.append({"title": title, "published": pub, "source": src})
            return out
    except Exception as exc:
        logger.warning("Google News RSS fetch error: %s", exc)
        return []


async def search_web_with_gemini(
    query: str,
    api_key: str = "",
    model: str = "gemini-3-flash-preview",
    timeout: float = 12.0,
) -> str:
    """
    Zero-quota live team news lookup backed by Google News RSS (avoids Gemini Search Grounding 429 limits).
    """
    items = await fetch_google_news_rss(query, max_items=7, timeout=timeout)
    if not items:
        return f"No recent headlines found for '{query}'."
    lines = [f"- {it['title']} ({it['published'][:16]})" for it in items]
    return "\n".join(lines)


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


async def post_gemini_with_fallback(
    client: httpx.AsyncClient,
    api_key: str,
    primary_model: str,
    body: dict[str, Any],
) -> httpx.Response:
    """
    Calls Gemini generateContent with automatic 429 backoff + fallback to `gemini-2.5-flash`
    so transient free-tier RPM/quota spikes never break chat or pre-match news checks.
    """
    models_to_try = [primary_model] + [m for m in FALLBACK_GEMINI_MODELS if m != primary_model]
    last_resp: httpx.Response | None = None

    for idx, mdl in enumerate(models_to_try):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
        for attempt in range(2):
            resp = await client.post(url, params={"key": api_key}, json=body)
            last_resp = resp
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429:
                wait_s = 1.8 * (attempt + 1)
                logger.warning("Gemini HTTP 429 on %s (attempt %d) — backing off %.1fs", mdl, attempt + 1, wait_s)
                await asyncio.sleep(wait_s)
                continue
            break
        if idx == 0 and last_resp is not None and last_resp.status_code == 429:
            logger.info("Falling back from %s to next Gemini model after 429.", mdl)

    assert last_resp is not None
    return last_resp


async def post_nvidia_with_fallback(
    client: httpx.AsyncClient,
    api_key: str,
    primary_model: str,
    payload: dict[str, Any],
    fallback_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
    per_attempt_timeout: float = 15.0,
) -> httpx.Response:
    """Calls NVIDIA NIM OpenAI-compatible chat/completions with fast timeout & automatic fallback."""
    models = [primary_model] + [m for m in (fallback_model, *DEFAULT_NVIDIA_MODELS) if m and m != primary_model]
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    last_resp: httpx.Response | None = None
    for mdl in models[:2]:
        req_body = {**payload, "model": mdl}
        try:
            resp = await client.post(NVIDIA_CHAT_URL, headers=headers, json=req_body, timeout=per_attempt_timeout)
            last_resp = resp
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                logger.warning("NVIDIA NIM HTTP %s on %s — trying fallback model", resp.status_code, mdl)
                await asyncio.sleep(0.8)
                continue
            break
        except Exception as exc:
            logger.warning("NVIDIA NIM error on %s (%s: %s) — trying fallback model", mdl, type(exc).__name__, exc)
            continue
    if last_resp is not None:
        return last_resp
    raise RuntimeError("All NVIDIA NIM models failed.")


async def check_pick_pre_match_news(
    cand: CandidatePick,
    api_key: str = "",
    model: str = "gemini-3-flash-preview",
    league_note: str = "",
    nvidia_api_key: str = "",
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
) -> NewsVerdict:
    """
    Qualitative Pre-Match Guard running strictly on finalist picks & held-back traps:
      1. Pulls real-time headlines via zero-quota Google News RSS (injuries, suspensions, goalies, rotation).
      2. Uses NVIDIA NIM (primary when configured) or Gemini (fallback) to return CONFIRM / STEP_DOWN / VETO.
    """
    if not api_key and not nvidia_api_key:
        return NewsVerdict(verdict="CONFIRM", note="")

    sport_terms_map = {
        "hockey": "starting goalie backup goalie injury lineup",
        "basketball": "injury report out questionable",
        "tennis": "tennis injury retirement withdrawal fatigue",
        "handball": "handball injury lineup champions league",
        "volleyball": "volleyball plusliga injury lineup",
    }
    sport_terms = sport_terms_map.get(cand.match.sport, "injuries suspension lineup referee")
    rss_q = f"{cand.match.home_team} {cand.match.away_team} {sport_terms}"
    headlines = await fetch_google_news_rss(rss_q, max_items=6)
    if not headlines:
        return NewsVerdict(verdict="CONFIRM", note="No breaking injury/rotation headlines found.")

    headline_blob = "\n".join(f"- {h['title']} ({h['published'][:16]})" for h in headlines)
    ko_day = cand.match.kickoff_utc.strftime("%Y-%m-%d")
    prompt = (
        "You are a disciplined quantitative sports betting risk officer.\n"
        f"MATCH: {cand.match.home_team} vs {cand.match.away_team} ({cand.match.league_name}, {ko_day})\n"
        f"PROPOSED PICK: {cand.market_label} @ {cand.odds_decimal:.2f}\n"
        f"MODEL REASONS: {'; '.join(cand.reasons[:2])}\n"
        + (f"LEAGUE NOTES: {league_note[:400]}\n" if league_note else "")
        + f"\nRECENT NEWS HEADLINES:\n{headline_blob}\n"
        + "\nCheck ONLY for material risks in these headlines that invalidate this specific market:\n"
        "- Key striker/playmaker/goalkeeper/NBA star ruled OUT or suspended\n"
        "- Heavy lineup rotation (e.g. resting starters before/after UCL/UEL/UECL)\n"
        "- For Ice Hockey: confirmed BACKUP GOALIE starting or #1 goalie injured/rested\n"
        "- For Cards/Bookings: lenient referee or suspended enforcers\n\n"
        "DECISION RULES:\n"
        "- CONFIRM: No major red flags in headlines (default when news is routine).\n"
        "- STEP_DOWN: Moderate concern; keep the SAME team/side direction and suggest a safer adjacent line.\n"
        "- VETO: Confirmed major injury/suspension/backup-goalie/rotation that directly breaks this exact bet.\n\n"
        "Return ONLY valid JSON: "
        '{"verdict": "CONFIRM"|"STEP_DOWN"|"VETO", "note": "max 18 word factual summary", "safer_suggestion": "optional same-side line or empty string"}'
    )

    try:
        raw_text = ""
        async with httpx.AsyncClient(timeout=20.0) as client:
            if nvidia_api_key:
                try:
                    nv_resp = await post_nvidia_with_fallback(
                        client,
                        nvidia_api_key,
                        nvidia_model,
                        {
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.1,
                            "max_tokens": 280,
                        },
                    )
                    if nv_resp.status_code == 200:
                        msg = ((nv_resp.json().get("choices") or [{}])[0].get("message")) or {}
                        raw_text = strip_thinking_tags(str(msg.get("content") or ""))
                except Exception as exc:
                    logger.warning("Pre-match news guard NVIDIA fallback to Gemini: %s", exc)

            if not raw_text and api_key:
                body: dict[str, Any] = {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                }
                resp = await post_gemini_with_fallback(client, api_key, model, body)
                if resp.status_code == 200:
                    data = resp.json()
                    parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                    raw_text = "\n".join(str(p.get("text") or "") for p in parts if p.get("text")).strip()

            if not raw_text:
                return NewsVerdict(verdict="CONFIRM", note="")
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
        logger.warning("Pre-match news guard fallback CONFIRM (%s): %s: %s", cand.match.home_team, type(exc).__name__, exc)
        return NewsVerdict(verdict="CONFIRM", note="")


async def run_news_guard_batch(
    candidates: list[CandidatePick],
    api_key: str = "",
    model: str = "gemini-3-flash-preview",
    league_notes_map: dict[str, str] | None = None,
    nvidia_api_key: str = "",
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
) -> dict[str, NewsVerdict]:
    """
    Runs the pre-match news guard with gentle concurrency (2 parallel) using NVIDIA NIM primary -> Gemini fallback.
    """
    if (not api_key and not nvidia_api_key) or not candidates:
        return {}

    sem = asyncio.Semaphore(2)
    notes_map = league_notes_map or {}

    async def _one(c: CandidatePick) -> tuple[str, NewsVerdict]:
        key = f"{c.match.match_key}:{c.market_code}:{c.selection}:{c.line}"
        async with sem:
            verdict = await check_pick_pre_match_news(
                c,
                api_key=api_key,
                model=model,
                league_note=notes_map.get(c.match.league_id, ""),
                nvidia_api_key=nvidia_api_key,
                nvidia_model=nvidia_model,
            )
            return (key, verdict)

    pairs = await asyncio.gather(*(_one(c) for c in candidates))
    return dict(pairs)
