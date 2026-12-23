from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from aiogram import Bot
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.agent.knowledge_store import KnowledgeStore
from src.agent.news_guard import run_news_guard_batch
from src.bot.formatter import (
    format_candidate_preview,
    format_channel_picks_post,
    format_settlement_recap,
    format_weekly_bankroll_report,
)
from src.bot.gemini_writer import enrich_candidates_with_gemini
from src.config import LeagueConfig, Settings
from src.db.repository import Repository
from src.engine.settlement import settle_pending_picks
from src.engine.trust_score import evaluate_upcoming_slate, persist_daily_candidates
from src.ingest.pipeline import run_data_sync_pipeline

logger = logging.getLogger(__name__)


def build_review_keyboard(pick_date: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✅ Approve & Post to Channel", callback_data=f"pub_approve:{pick_date}"),
                InlineKeyboardButton(text="⏭ Skip Today", callback_data=f"pub_skip:{pick_date}"),
            ]
        ]
    )


def current_week_bounds(today_local: date) -> tuple[str, str]:
    monday = today_local - timedelta(days=today_local.weekday())
    sunday = monday + timedelta(days=6)
    return (monday.strftime("%Y-%m-%d"), sunday.strftime("%Y-%m-%d"))


def previous_week_bounds(today_local: date) -> tuple[str, str]:
    this_monday = today_local - timedelta(days=today_local.weekday())
    prev_monday = this_monday - timedelta(days=7)
    prev_sunday = this_monday - timedelta(days=1)
    return (prev_monday.strftime("%Y-%m-%d"), prev_sunday.strftime("%Y-%m-%d"))


def get_bankroll_params(thresholds: dict[str, Any]) -> tuple[float, float, float, float]:
    b_cfg = thresholds.get("bankroll_simulation") or {}
    return (
        float(b_cfg.get("starting_amount", 1000.0)),
        float(b_cfg.get("max_daily_fraction", b_cfg.get("daily_risk_fraction", 0.20))),
        float(b_cfg.get("max_per_game_fraction", 0.08)),
        float(b_cfg.get("two_game_daily_fraction", 0.14)),
    )


def build_single_pick_keyboard(pick_id: int, label_preview: str = "") -> InlineKeyboardMarkup:
    btn_txt = f"✅ Post: {label_preview[:42]}" if label_preview else "✅ Post This Pick to Channel"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=btn_txt, callback_data=f"post_single_pick:{pick_id}"),
            ],
            [
                InlineKeyboardButton(text="❌ Discard Draft", callback_data=f"discard_single_pick:{pick_id}"),
            ],
        ]
    )


async def publish_single_pick_to_channel(
    bot: Bot,
    repo: Repository,
    settings: Settings,
    pick_id: int,
) -> tuple[bool, str]:
    pick = repo.get_pick_by_id(pick_id)
    if not pick:
        return (False, f"Pick #{pick_id} was not found.")
    if pick.status == "published":
        return (False, f"Pick #{pick_id} ({pick.home_team} vs {pick.away_team}) was already published.")

    post_html = format_channel_picks_post(pick.pick_date, [pick], None, None, settings.bot_timezone)
    msg = await bot.send_message(
        chat_id=settings.telegram_channel_id,
        text=post_html,
        parse_mode="HTML",
        disable_web_page_preview=True,
    )
    repo.mark_picks_published([pick.id], msg.message_id)
    return (
        True,
        f"✅ Posted <b>{pick.home_team} vs {pick.away_team} — {pick.market_label} @ {pick.odds_decimal:.2f}</b> "
        f"to {settings.telegram_channel_username} (msg #{msg.message_id}). Settlement & CLV tracking are active.",
    )


async def publish_date_to_channel(
    bot: Bot,
    repo: Repository,
    settings: Settings,
    pick_date: str,
) -> tuple[bool, str]:
    picks = repo.get_picks_by_date(pick_date, status="pending_review")
    dbl = repo.get_double_by_date(pick_date)
    if dbl and dbl.status != "pending_review":
        dbl = None

    singles = [p for p in picks if not p.is_double_only and not getattr(p, "is_sportybet_special", False)]
    sporty = [p for p in picks if not p.is_double_only and getattr(p, "is_sportybet_special", False)]
    if not singles and not sporty and not dbl:
        already = repo.get_picks_by_date(pick_date, status="published")
        if already:
            return (False, f"Picks for {pick_date} were already published to {settings.telegram_channel_username}.")
        return (False, f"No pending picks found for {pick_date}.")

    double_legs = None
    if dbl:
        l1 = repo.get_pick_by_id(dbl.leg1_pick_id)
        l2 = repo.get_pick_by_id(dbl.leg2_pick_id)
        if l1 and l2:
            double_legs = (l1, l2)
        else:
            dbl = None

    post_html = format_channel_picks_post(pick_date, picks, dbl, double_legs, settings.bot_timezone)
    msg = await bot.send_message(
        chat_id=settings.telegram_channel_id,
        text=post_html,
        parse_mode="HTML",
        disable_web_page_preview=True,
    )

    repo.mark_picks_published([p.id for p in picks], msg.message_id)
    if dbl:
        repo.mark_double_published(dbl.id, msg.message_id)

    return (
        True,
        f"✅ Published {len(singles)} Main Pick(s)"
        + (f" + {len(sporty)} SportyBet Special(s)" if sporty else "")
        + (" + 1 Optional 2-Game Combo" if dbl else "")
        + f" to {settings.telegram_channel_username} (msg #{msg.message_id}).",
    )


async def execute_settlement_step(
    bot: Bot,
    repo: Repository,
    settings: Settings,
    thresholds: dict[str, Any],
    post_recap_to_channel: bool = True,
    already_synced: bool = False,
    leagues: list[LeagueConfig] | None = None,
) -> dict[str, Any]:
    if not already_synced and leagues is not None:
        await run_data_sync_pipeline(repo, settings, leagues, thresholds, bootstrap=False)

    res = settle_pending_picks(repo)
    settled_items = res["settled_singles"]

    try:
        tz = ZoneInfo(settings.bot_timezone)
    except Exception:
        tz = ZoneInfo("UTC")
    today_local = datetime.now(tz).date()

    if settled_items:
        # Show running 1,000 balance for the week those settled picks belong to
        ref_date = today_local - timedelta(days=1) if today_local.weekday() == 0 else today_local
        w_start, w_end = current_week_bounds(ref_date)
        start_amt, risk_frac, max_pg, two_g = get_bankroll_params(thresholds)
        week_sim = repo.simulate_weekly_bankroll(w_start, w_end, start_amt, risk_frac, max_pg, two_g)

        recap_html = format_settlement_recap(settled_items, week_sim)
        repo.set_state("last_recap_html", recap_html)
        try:
            await bot.send_message(chat_id=settings.telegram_admin_id, text=recap_html, parse_mode="HTML")
        except Exception as exc:
            logger.warning("Admin settlement DM failed: %s", exc)

        if post_recap_to_channel:
            try:
                await bot.send_message(chat_id=settings.telegram_channel_id, text=recap_html, parse_mode="HTML")
            except Exception as exc:
                logger.warning("Channel settlement recap failed: %s", exc)

    return res


async def maybe_publish_weekly_report(
    bot: Bot,
    repo: Repository,
    settings: Settings,
    thresholds: dict[str, Any],
    today_local: date,
    post_to_channel: bool = True,
) -> bool:
    """
    On Monday morning (after Sunday's results are settled and before Monday's picks),
    automatically publish last week's (Mon..Sun) Win Rate & 1,000 Bankroll Tracker once.
    """
    if today_local.weekday() != 0:
        return False

    prev_mon, prev_sun = previous_week_bounds(today_local)
    if repo.get_state("last_weekly_report_end_date", "") == prev_sun:
        return False

    start_amt, risk_frac, max_pg, two_g = get_bankroll_params(thresholds)
    week_sim = repo.simulate_weekly_bankroll(prev_mon, prev_sun, start_amt, risk_frac, max_pg, two_g)
    repo.set_state("last_weekly_report_end_date", prev_sun)

    if week_sim["total_picks"] == 0 and (week_sim.get("sportybet_sim") or {}).get("total_picks", 0) == 0:
        return False

    report_html = format_weekly_bankroll_report(week_sim, is_final_weekly_post=True)
    try:
        await bot.send_message(chat_id=settings.telegram_admin_id, text=report_html, parse_mode="HTML")
    except Exception as exc:
        logger.warning("Admin weekly report DM failed: %s", exc)

    if post_to_channel:
        try:
            await bot.send_message(chat_id=settings.telegram_channel_id, text=report_html, parse_mode="HTML")
            return True
        except Exception as exc:
            logger.warning("Channel weekly report post failed: %s", exc)

    return False


async def execute_morning_pipeline(
    bot: Bot,
    repo: Repository,
    settings: Settings,
    leagues: list[LeagueConfig],
    thresholds: dict[str, Any],
) -> str:
    """
    Unified Daily Morning Workflow (09:00 Africa/Lagos):
    1. Sync all scores, fixtures, and odds across Soccer, Hockey, and Basketball.
    2. Grade yesterday's posted games and post Yesterday's Results Card FIRST.
    3. If today is Monday, post the End-of-Week 1,000 Bankroll & Win-Rate Scorecard.
    4. Scan today's slate, polish simple reasons with Gemini, and post Today's Picks right underneath.
    """
    try:
        tz = ZoneInfo(settings.bot_timezone)
    except Exception:
        tz = ZoneInfo("UTC")
    now_local = datetime.now(tz)
    today_local = now_local.date()
    pick_date = today_local.strftime("%Y-%m-%d")
    mode = repo.get_state("publish_mode", settings.default_publish_mode).upper()
    allow_channel_posts = (mode != "PAUSED")

    # 1. Sync feeds
    await run_data_sync_pipeline(repo, settings, leagues, thresholds, bootstrap=False)

    # 2. Grade & post Yesterday's Results first
    settle_res = await execute_settlement_step(
        bot, repo, settings, thresholds,
        post_recap_to_channel=allow_channel_posts,
        already_synced=True,
    )
    if settle_res["settled_singles"] and allow_channel_posts:
        await asyncio.sleep(5)

    # 3. On Mondays, post End-of-Week 1,000 Bankroll & Win-Rate Report before today's picks
    posted_weekly = await maybe_publish_weekly_report(
        bot, repo, settings, thresholds, today_local, post_to_channel=allow_channel_posts
    )
    if posted_weekly:
        await asyncio.sleep(5)

    # 4. Evaluate today's new predictions
    singles, sporty_specials, double_pair, traps = evaluate_upcoming_slate(repo, leagues, thresholds, horizon_hours=26)

    # 4b. Pre-Match News & Rotation Guard (runs ONLY on finalists & top held-back traps)
    news_verdicts: dict[str, Any] = {}
    vetoed_notes: list[str] = []
    step_down_notes: list[str] = []
    if (settings.nvidia_api_key or settings.gemini_api_key) and (singles or sporty_specials or traps):
        k_store = KnowledgeStore(settings.abs_database_path.parent / "knowledge")
        guard_batch = [*singles, *sporty_specials, *traps[:5]]
        lg_notes = {c.match.league_id: k_store.read_league_notes(c.match.league_id) for c in guard_batch}
        news_verdicts = await run_news_guard_batch(
            guard_batch,
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            league_notes_map=lg_notes,
            nvidia_api_key=settings.nvidia_api_key,
            nvidia_model=settings.nvidia_model,
        )

        def _filter_by_news(items: list[Any]) -> list[Any]:
            kept = []
            for c in items:
                k = f"{c.match.match_key}:{c.market_code}:{c.selection}:{c.line}"
                nv = news_verdicts.get(k)
                if nv and nv.verdict == "VETO":
                    vetoed_notes.append(
                        f"• <b>{c.match.home_team} vs {c.match.away_team}</b> ({c.market_label} @ {c.odds_decimal:.2f}): "
                        f"{nv.note or 'Material injury/rotation risk detected.'}"
                    )
                    continue
                if nv and nv.verdict == "STEP_DOWN":
                    sugg = f" → Safer idea: <b>{nv.safer_suggestion}</b>" if nv.safer_suggestion else ""
                    step_down_notes.append(
                        f"• <b>{c.match.home_team} vs {c.match.away_team}</b> ({c.market_label}): "
                        f"{nv.note}{sugg}"
                    )
                kept.append(c)
            return kept

        singles = _filter_by_news(singles)
        sporty_specials = _filter_by_news(sporty_specials)

    all_to_enrich = [*singles, *sporty_specials]
    if all_to_enrich and (settings.nvidia_api_key or settings.gemini_api_key):
        await enrich_candidates_with_gemini(
            all_to_enrich,
            settings.gemini_api_key,
            settings.gemini_model,
            nvidia_api_key=settings.nvidia_api_key,
            nvidia_model=settings.nvidia_model,
        )

    repo.set_state("last_scan_utc", datetime.now(ZoneInfo("UTC")).isoformat())

    if vetoed_notes or step_down_notes:
        g_lines = ["📰 <b>PRE-MATCH NEWS GUARD REPORT</b>"]
        if vetoed_notes:
            g_lines.append("\n🛑 <b>Auto-Vetoed (Held from Channel):</b>")
            g_lines.extend(vetoed_notes)
        if step_down_notes:
            g_lines.append("\n⚡ <b>Step-Down Advisories:</b>")
            g_lines.extend(step_down_notes)
        g_lines.append("\n<i>💬 Reply here to inspect options or ask me to stage any game for the channel.</i>")
        try:
            await bot.send_message(chat_id=settings.telegram_admin_id, text="\n".join(g_lines), parse_mode="HTML")
        except Exception:
            pass

    if traps:
        preview_traps = format_candidate_preview([], [], None, traps, settings.bot_timezone, news_verdicts=news_verdicts)
        try:
            await bot.send_message(chat_id=settings.telegram_admin_id, text=preview_traps, parse_mode="HTML")
        except Exception:
            pass

    if not singles and not sporty_specials and not double_pair:
        note = (
            f"🛡 <b>Daily Scan Complete ({pick_date})</b>\n"
            "0 games passed our <b>71/100 Trust</b> check today.\n"
            "<i>No forced picks posted — bankroll stays safe.</i>"
        )
        try:
            await bot.send_message(chat_id=settings.telegram_admin_id, text=note, parse_mode="HTML")
        except Exception:
            pass
        return "No qualifying picks today."

    dbl_stake = float((thresholds.get("safety_double") or {}).get("stake_units", 0.5))
    persist_daily_candidates(repo, pick_date, singles, sporty_specials, double_pair, double_stake=dbl_stake)

    total_found = len(singles) + len(sporty_specials)
    if mode == "PAUSED":
        await bot.send_message(
            chat_id=settings.telegram_admin_id,
            text=f"⏸ <b>Scan found {total_found} pick(s) for {pick_date}, while mode is PAUSED.</b>\nApprove below if you want to post:",
            parse_mode="HTML",
            reply_markup=build_review_keyboard(pick_date),
        )
        return "Saved in PAUSED mode."

    if mode == "REVIEW":
        pending = repo.get_picks_by_date(pick_date, status="pending_review")
        dbl = repo.get_double_by_date(pick_date)
        d_legs = None
        if dbl:
            l1, l2 = repo.get_pick_by_id(dbl.leg1_pick_id), repo.get_pick_by_id(dbl.leg2_pick_id)
            if l1 and l2:
                d_legs = (l1, l2)
        draft_html = (
            "📝 <b>REVIEW MODE — DRAFT FOR CHANNEL</b>\n"
            "──────────────────────\n"
            + format_channel_picks_post(pick_date, pending, dbl, d_legs, settings.bot_timezone)
        )
        await bot.send_message(
            chat_id=settings.telegram_admin_id,
            text=draft_html,
            parse_mode="HTML",
            reply_markup=build_review_keyboard(pick_date),
        )
        return f"Sent {total_found} pick(s) to Admin DM for REVIEW."

    # AUTO mode
    ok, status_msg = await publish_date_to_channel(bot, repo, settings, pick_date)
    try:
        await bot.send_message(chat_id=settings.telegram_admin_id, text=f"🤖 <b>MORNING AUTO-POST COMPLETE:</b>\n{status_msg}", parse_mode="HTML")
    except Exception:
        pass
    return status_msg
