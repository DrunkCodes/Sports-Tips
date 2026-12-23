from __future__ import annotations

import json
import logging
import re

import httpx

from src.agent.news_guard import (
    post_gemini_with_fallback,
    post_nvidia_with_fallback,
    strip_thinking_tags,
)
from src.engine.trust_score import CandidatePick

logger = logging.getLogger(__name__)


async def enrich_candidates_with_gemini(
    candidates: list[CandidatePick],
    api_key: str = "",
    model: str = "gemini-3-flash-preview",
    nvidia_api_key: str = "",
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
) -> None:
    """
    Turns the 2 factual reasons per pick into simple, easy-to-read everyday sports English
    (zero math/algorithm buzzwords) inside our fixed card template.
    Uses fast NVIDIA NIM primary (~1.8s) -> Gemini fallback.
    """
    if (not api_key and not nvidia_api_key) or not candidates:
        return

    payload_items = []
    for idx, c in enumerate(candidates):
        payload_items.append(
            {
                "index": idx,
                "sport": c.match.sport,
                "league": c.match.league_name,
                "match": f"{c.match.home_team} vs {c.match.away_team}",
                "pick": c.market_label,
                "odds": c.odds_decimal,
                "facts": c.reasons,
            }
        )

    prompt = (
        "You write short, simple, easy-to-read match reasons for a Telegram sports tips channel.\n"
        "For each item in INPUT, rewrite `facts` into EXACTLY 2 short bullet sentences (max 14 words per bullet) "
        "that any regular sports fan can understand in 3 seconds.\n"
        "STRICT RULES:\n"
        "- NO technical or math words (DO NOT use words like: model, algorithm, EV, expected value, fair probability, "
        "regime, variance, entropy, statistical, LCI, CV, asymmetric).\n"
        "- Keep real team stats/rest/form percentages accurate.\n"
        "- No emojis, no hype, no 'guaranteed win' claims, never change the pick.\n"
        "Return ONLY valid JSON matching: [{\"index\": 0, \"bullets\": [\"simple reason 1\", \"simple reason 2\"]}]\n\n"
        f"INPUT:\n{json.dumps(payload_items)}"
    )

    try:
        text = ""
        async with httpx.AsyncClient(timeout=18.0) as client:
            if nvidia_api_key:
                try:
                    nv_resp = await post_nvidia_with_fallback(
                        client,
                        nvidia_api_key,
                        nvidia_model,
                        {
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2,
                            "max_tokens": 600,
                        },
                        per_attempt_timeout=14.0,
                    )
                    if nv_resp.status_code == 200:
                        msg = ((nv_resp.json().get("choices") or [{}])[0].get("message")) or {}
                        text = strip_thinking_tags(str(msg.get("content") or ""))
                except Exception as exc:
                    logger.warning("Writer NVIDIA fallback to Gemini (%s: %s)", type(exc).__name__, exc)

            if not text and api_key:
                body = {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.25,
                        "responseMimeType": "application/json",
                    },
                }
                resp = await post_gemini_with_fallback(client, api_key, model, body)
                if resp.status_code == 200:
                    data = resp.json()
                    text = (
                        ((data.get("candidates") or [{}])[0].get("content") or {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                    )

        if not text:
            return
        m_arr = re.search(r"\[[\s\S]*\]", text)
        parsed = json.loads(m_arr.group(0) if m_arr else text)
        if isinstance(parsed, list):
            for entry in parsed:
                i = entry.get("index")
                bullets = entry.get("bullets")
                if (
                    isinstance(i, int)
                    and 0 <= i < len(candidates)
                    and isinstance(bullets, list)
                    and len(bullets) >= 2
                ):
                    clean_b = [str(b).strip() for b in bullets[:2] if str(b).strip()]
                    if len(clean_b) == 2:
                        candidates[i].reasons = clean_b
    except Exception as exc:
        logger.warning("Gemini writer fallback to plain bullets: %s: %s", type(exc).__name__, exc)
