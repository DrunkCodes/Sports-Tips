from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from src.agent.knowledge_store import KnowledgeStore
from src.agent.news_guard import run_news_guard_batch
from src.agent.overrides import LearnedOverridesStore
from src.agent.sports_agent import SportsAdminAgent
from src.agent.weekly_learner import (
    apply_stored_learning_proposal,
    execute_weekly_learning_review,
)
from src.bot.formatter import format_candidate_preview, format_weekly_bankroll_report
from src.bot.gemini_writer import enrich_candidates_with_gemini
from src.bot.publisher import (
    build_review_keyboard,
    build_single_pick_keyboard,
    current_week_bounds,
    execute_settlement_step,
    get_bankroll_params,
    previous_week_bounds,
    publish_date_to_channel,
    publish_single_pick_to_channel,
)
from src.config import LeagueConfig, Settings, load_thresholds_config
from src.db.repository import Repository
from src.engine.trust_score import evaluate_upcoming_slate, persist_daily_candidates
from src.ingest.pipeline import run_data_sync_pipeline


def build_admin_router(
    repo: Repository,
    settings: Settings,
    leagues: list[LeagueConfig],
    thresholds: dict[str, Any],
    started_at_utc: datetime,
) -> Router:
    router = Router()
    knowledge_store = KnowledgeStore(settings.abs_database_path.parent / "knowledge")
    admin_agent = SportsAdminAgent(repo, settings, leagues, thresholds, knowledge=knowledge_store)

    def is_admin(user_id: int | None) -> bool:
        return user_id == settings.telegram_admin_id

    @router.message(Command("start", "help"))
    async def cmd_start(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            await message.answer(
                f"👋 Welcome to <b>My Sports Tips</b>!\nJoin our daily tips channel here: {settings.telegram_channel_username}",
                parse_mode="HTML",
            )
            return

        mode = repo.get_state("publish_mode", settings.default_publish_mode).upper()
        text = (
            "🛡 <b>MY SPORTS TIPS — ADMIN CONTROL</b>\n\n"
            f"• Channel: <b>{settings.telegram_channel_username}</b>\n"
            f"• Current Mode: <b>{mode}</b>\n"
            f"• Morning Run ({settings.bot_timezone}): <code>{settings.daily_scan_cron}</code>\n"
            "  <i>(Checks & posts yesterday's results → posts Monday weekly 1,000 report → posts today's picks)</i>\n\n"
            "<b>Commands:</b>\n"
            "/status — Bot health, database & quota status\n"
            "/scan — Preview upcoming 26h picks in DM now\n"
            "/settle — Check scores & grade open picks now\n"
            "/weekly — View this week's live 1,000 bankroll tracker\n"
            "/stats — 7d / 30d / All-time win rate & stats\n"
            "/mode — Switch between AUTO, REVIEW, or PAUSED\n"
            "/leagues — View or toggle active leagues\n"
            "/backup — Download database backup\n"
            "/learn — Run Harness²-Lite self-learning &amp; walk-forward review\n"
            "/rollback — Revert the last applied learned override\n"
            "/ask &lt;question&gt; — Chat with the Sports Strategist Agent (or just type freely in DM!)\n"
            "/clear — Reset agent chat memory"
        )
        await message.answer(text, parse_mode="HTML")

    @router.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        uptime_h = (datetime.now(ZoneInfo("UTC")) - started_at_utc).total_seconds() / 3600.0
        summary = repo.compute_stats_summary()
        mode = repo.get_state("publish_mode", settings.default_publish_mode).upper()
        last_sync = repo.get_state("last_sync_utc", "Never")
        last_scan = repo.get_state("last_scan_utc", "Never")
        last_settle = repo.get_state("last_settle_utc", "Never")
        odds_used = repo.get_odds_api_used_today()
        odds_rem = repo.get_state("odds_api_remaining_monthly", "500")
        db_mb = settings.abs_database_path.stat().st_size / (1024 * 1024) if settings.abs_database_path.exists() else 0.0

        text = (
            "🖥 <b>SYSTEM STATUS</b>\n\n"
            f"• Uptime: <b>{uptime_h:.1f} hours</b>\n"
            f"• Mode: <b>{mode}</b>\n"
            f"• Daily Run ({settings.bot_timezone}): <b>{settings.daily_scan_cron}</b> (Results → Picks)\n"
            f"• Database: <b>{summary['db_matches']:,} matches</b> ({db_mb:.2f} MB)\n"
            f"• Settled Picks: <b>{summary['total_settled']}</b> ({summary['wins']}W-{summary['losses']}L)\n"
            f"• Odds API Used Today: <b>{odds_used}/10</b> (Monthly left: <code>{odds_rem}</code>)\n"
            f"• Last Sync: <code>{last_sync[:19]}Z</code>\n"
            f"• Last Scan: <code>{last_scan[:19]}Z</code>\n"
            f"• Last Result Check: <code>{last_settle[:19]}Z</code>"
        )
        await message.answer(text, parse_mode="HTML")

    @router.message(Command("scan"))
    async def cmd_scan(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        wait_msg = await message.answer("⏳ <i>Checking latest fixtures, odds & team patterns...</i>", parse_mode="HTML")
        sync_info = await run_data_sync_pipeline(repo, settings, leagues, thresholds, bootstrap=False)
        singles, sporty_specials, double_pair, traps = evaluate_upcoming_slate(repo, settings_leagues := leagues, thresholds, horizon_hours=26)
        all_to_enrich = [*singles, *sporty_specials]
        news_verdicts = {}
        if (settings.nvidia_api_key or settings.gemini_api_key) and (all_to_enrich or traps):
            guard_batch = [*all_to_enrich, *traps[:5]]
            lg_notes = {c.match.league_id: knowledge_store.read_league_notes(c.match.league_id) for c in guard_batch}
            news_verdicts = await run_news_guard_batch(
                guard_batch,
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                league_notes_map=lg_notes,
                nvidia_api_key=settings.nvidia_api_key,
                nvidia_model=settings.nvidia_model,
            )
        if all_to_enrich and (settings.nvidia_api_key or settings.gemini_api_key):
            await enrich_candidates_with_gemini(
                all_to_enrich,
                settings.gemini_api_key,
                settings.gemini_model,
                nvidia_api_key=settings.nvidia_api_key,
                nvidia_model=settings.nvidia_model,
            )

        preview_html = format_candidate_preview(
            singles, sporty_specials, double_pair, traps, settings.bot_timezone, news_verdicts=news_verdicts
        )
        kb: InlineKeyboardMarkup | None = None
        if singles or sporty_specials or double_pair:
            try:
                tz = ZoneInfo(settings.bot_timezone)
            except Exception:
                tz = ZoneInfo("UTC")
            pick_date = datetime.now(tz).strftime("%Y-%m-%d")
            dbl_stake = float((thresholds.get("safety_double") or {}).get("stake_units", 0.5))
            persist_daily_candidates(repo, pick_date, singles, sporty_specials, double_pair, double_stake=dbl_stake)
            kb = build_review_keyboard(pick_date)

        kambi_o = (sync_info.get("kambi") or {}).get("odds_upserted", 0)
        sb_o = (sync_info.get("sportybet_ng") or {}).get("odds_upserted", 0)
        footer = f"\n\n<i>Updated {kambi_o:,} global + {sb_o:,} SportyBet NG odds lines.</i>"
        await wait_msg.edit_text(preview_html + footer, parse_mode="HTML", reply_markup=kb)

    @router.message(Command("settle"))
    async def cmd_settle(message: Message, bot: Bot) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        wait_msg = await message.answer("⏳ <i>Checking final scores & grading open picks...</i>", parse_mode="HTML")
        res = await execute_settlement_step(
            bot, repo, settings, thresholds,
            post_recap_to_channel=False, already_synced=False, leagues=leagues,
        )
        cnt = len(res["settled_singles"])
        kb = None
        if cnt > 0:
            kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="📢 Also Post Results to Channel", callback_data="post_last_recap")]
                ]
            )
        await wait_msg.edit_text(
            f"✅ <b>Result check complete:</b> Graded <b>{cnt}</b> pick(s) and <b>{res['settled_doubles_count']}</b> combo(s).",
            parse_mode="HTML",
            reply_markup=kb,
        )

    @router.message(Command("weekly"))
    async def cmd_weekly(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        try:
            tz = ZoneInfo(settings.bot_timezone)
        except Exception:
            tz = ZoneInfo("UTC")
        today_local = datetime.now(tz).date()
        parts = (message.text or "").strip().split()
        use_prev = len(parts) >= 2 and parts[1].lower() in ("last", "prev")

        w_start, w_end = previous_week_bounds(today_local) if use_prev else current_week_bounds(today_local)
        start_amt, risk_frac, max_pg, two_g = get_bankroll_params(thresholds)
        sim = repo.simulate_weekly_bankroll(w_start, w_end, start_amt, risk_frac, max_pg, two_g)
        report_html = format_weekly_bankroll_report(sim, is_final_weekly_post=use_prev)
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="📢 Post Weekly Report to Channel", callback_data=f"pub_weekly:{w_start}:{w_end}")]
            ]
        )
        await message.answer(report_html, parse_mode="HTML", reply_markup=kb)

    @router.message(Command("stats"))
    async def cmd_stats(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        s7 = repo.compute_stats_summary(days=7)
        s30 = repo.compute_stats_summary(days=30)
        sall = repo.compute_stats_summary(days=None)

        def fmt_block(title: str, d: dict[str, Any]) -> str:
            return (
                f"<b>{title}:</b> {d['wins']} Won • {d['losses']} Lost • {d['pushes']} Refund "
                f"(<b>{d['win_rate']}%</b>)"
            )

        sp_lines: list[str] = []
        for sp, sd in sall["by_sport"].items():
            w_i, l_i = int(sd["wins"]), int(sd["losses"])
            rate = round((w_i / (w_i + l_i) * 100.0), 0) if (w_i + l_i) > 0 else 0
            sp_lines.append(f"• {sp.capitalize()}: {w_i}W - {l_i}L ({rate:g}%)")

        clv_block = ""
        if sall.get("clv_tracked", 0) > 0 and sall.get("avg_clv_percent") is not None:
            c_sign = "+" if sall["avg_clv_percent"] >= 0 else ""
            clv_block = (
                f"\n\n📈 <b>Closing Line Value (CLV — {sall['clv_tracked']} picks):</b>\n"
                f"• Avg CLV: <b>{c_sign}{sall['avg_clv_percent']}%</b> | Beat Close: <b>{sall['beat_closing_rate']}%</b>"
            )

        text = (
            "📊 <b>WIN RATE OVERVIEW</b>\n\n"
            + fmt_block("Last 7 Days", s7) + "\n"
            + fmt_block("Last 30 Days", s30) + "\n"
            + fmt_block("All-Time", sall)
            + clv_block
            + ("\n\n<b>By Sport:</b>\n" + "\n".join(sp_lines) if sp_lines else "\n\n<i>No settled picks yet.</i>")
            + "\n\n<i>Tip: Send /weekly to view the 1,000 bankroll simulation.</i>"
        )
        await message.answer(text, parse_mode="HTML")

    @router.message(Command("mode"))
    async def cmd_mode(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        parts = (message.text or "").strip().split()
        if len(parts) >= 2 and parts[1].upper() in ("AUTO", "REVIEW", "PAUSED"):
            new_mode = parts[1].upper()
            repo.set_state("publish_mode", new_mode)
            await message.answer(f"✅ Publish mode updated to: <b>{new_mode}</b>", parse_mode="HTML")
            return

        cur = repo.get_state("publish_mode", settings.default_publish_mode).upper()
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="🤖 AUTO", callback_data="set_mode:AUTO"),
                    InlineKeyboardButton(text="📝 REVIEW", callback_data="set_mode:REVIEW"),
                    InlineKeyboardButton(text="⏸ PAUSED", callback_data="set_mode:PAUSED"),
                ]
            ]
        )
        await message.answer(
            f"⚙️ Current Mode: <b>{cur}</b>\n\n"
            "• <b>AUTO:</b> Automatically posts results + daily picks to channel every morning.\n"
            "• <b>REVIEW:</b> Posts results, then sends today's draft picks to your DM for 1-tap approval.\n"
            "• <b>PAUSED:</b> Pauses channel posting.",
            parse_mode="HTML",
            reply_markup=kb,
        )

    @router.message(Command("leagues"))
    async def cmd_leagues(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        disabled = set(filter(None, (repo.get_state("disabled_leagues", "") or "").split(",")))
        parts = (message.text or "").strip().split()
        if len(parts) >= 2:
            target = parts[1].strip()
            known = {lg.id for lg in leagues}
            if target in known:
                if target in disabled:
                    disabled.remove(target)
                    action = "ENABLED"
                else:
                    disabled.add(target)
                    action = "DISABLED"
                repo.set_state("disabled_leagues", ",".join(sorted(disabled)))
                await message.answer(f"✅ League <code>{html.escape(target)}</code> is now <b>{action}</b>.", parse_mode="HTML")
                return

        lines = ["🌍 <b>ACTIVE LEAGUES</b>", "<i>Toggle any league with:</i> <code>/leagues &lt;id&gt;</code>", ""]
        for lg in leagues:
            st = "❌" if (not lg.enabled or lg.id in disabled) else ("🟢" if lg.tier == "non_major" else "🔵")
            lines.append(f"{st} <code>{lg.id}</code> — {html.escape(lg.name)}")
        await message.answer("\n".join(lines), parse_mode="HTML")

    @router.message(Command("backup"))
    async def cmd_backup(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        gz_path = repo.create_compressed_backup(settings.abs_database_path.parent / "backups")
        await message.answer_document(
            FSInputFile(str(gz_path)),
            caption=f"🗄 Database backup (<code>{gz_path.name}</code>)",
            parse_mode="HTML",
        )

    @router.callback_query(F.data.startswith("set_mode:"))
    async def cb_set_mode(callback: CallbackQuery) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        new_mode = (callback.data or "").split(":", 1)[1].upper()
        repo.set_state("publish_mode", new_mode)
        await callback.answer(f"Mode set to {new_mode}")
        if callback.message:
            await callback.message.edit_text(f"✅ Publish mode updated to: <b>{new_mode}</b>", parse_mode="HTML")

    @router.callback_query(F.data.startswith("pub_approve:"))
    async def cb_pub_approve(callback: CallbackQuery, bot: Bot) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        pick_date = (callback.data or "").split(":", 1)[1]
        ok, msg = await publish_date_to_channel(bot, repo, settings, pick_date)
        await callback.answer("Published!" if ok else "Notice")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)
            await callback.message.answer(msg, parse_mode="HTML")

    @router.callback_query(F.data.startswith("pub_skip:"))
    async def cb_pub_skip(callback: CallbackQuery) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        pick_date = (callback.data or "").split(":", 1)[1]
        repo.mark_date_skipped(pick_date)
        await callback.answer("Skipped for today")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)
            await callback.message.answer(f"⏭ Marked {pick_date} picks as skipped.", parse_mode="HTML")

    @router.callback_query(F.data.startswith("pub_weekly:"))
    async def cb_pub_weekly(callback: CallbackQuery, bot: Bot) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        _, w_start, w_end = (callback.data or "").split(":", 2)
        start_amt, risk_frac, max_pg, two_g = get_bankroll_params(thresholds)
        sim = repo.simulate_weekly_bankroll(w_start, w_end, start_amt, risk_frac, max_pg, two_g)
        report_html = format_weekly_bankroll_report(sim, is_final_weekly_post=True)
        await bot.send_message(chat_id=settings.telegram_channel_id, text=report_html, parse_mode="HTML")
        await callback.answer("Posted weekly report to channel!")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)

    @router.callback_query(F.data == "post_last_recap")
    async def cb_post_last_recap(callback: CallbackQuery, bot: Bot) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        recap_html = repo.get_state("last_recap_html", "")
        if not recap_html:
            await callback.answer("No recent result recap stored.", show_alert=True)
            return
        await bot.send_message(chat_id=settings.telegram_channel_id, text=recap_html, parse_mode="HTML")
        await callback.answer("Posted results to channel!")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)

    @router.callback_query(F.data.startswith("post_single_pick:"))
    async def cb_post_single_pick(callback: CallbackQuery, bot: Bot) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        try:
            pid = int((callback.data or "").split(":", 1)[1])
        except ValueError:
            await callback.answer("Invalid pick ID", show_alert=True)
            return
        ok, msg = await publish_single_pick_to_channel(bot, repo, settings, pid)
        await callback.answer("Posted to channel!" if ok else "Notice")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)
            await callback.message.answer(msg, parse_mode="HTML")

    @router.callback_query(F.data.startswith("discard_single_pick:"))
    async def cb_discard_single_pick(callback: CallbackQuery) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        try:
            pid = int((callback.data or "").split(":", 1)[1])
        except ValueError:
            await callback.answer("Invalid pick ID", show_alert=True)
            return
        with repo.session() as s:
            from src.db.models import PublishedPick
            rec = s.get(PublishedPick, pid)
            if rec and rec.status == "pending_review":
                rec.status = "skipped"
                s.commit()
        await callback.answer("Discarded")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)
            await callback.message.answer(f"🗑 Discarded staged pick #{pid}.")

    def _md_to_telegram_html(raw: str) -> str:
        safe = html.escape(raw or "Done.")
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
        safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
        return safe

    async def _handle_agent_chat(message: Message, prompt_text: str) -> None:
        if not prompt_text.strip():
            await message.answer(
                "💬 Ask me anything about upcoming matches, held-back picks, safer lines, CLV stats, or say "
                "<i>'stage Aston Villa Over 1.5 bookings @ 1.35 to post'</i>.",
                parse_mode="HTML",
            )
            return
        thinking = await message.answer("🧠 <i>Checking database, model lines &amp; live team news...</i>", parse_mode="HTML")
        reply = await admin_agent.chat(prompt_text)
        safe_txt = _md_to_telegram_html(reply.text)
        if len(safe_txt) > 3900:
            safe_txt = safe_txt[:3900] + "\n..."

        kb = None
        if reply.staged_pick_ids:
            staged_rec = repo.get_pick_by_id(reply.staged_pick_ids[-1])
            if staged_rec:
                try:
                    tz = ZoneInfo(settings.bot_timezone)
                except Exception:
                    tz = ZoneInfo("UTC")
                ko_local = staged_rec.kickoff_utc.astimezone(tz).strftime("%a %d %b %H:%M")
                confirm_box = (
                    "\n\n──────────────────────\n"
                    f"📌 <b>READY TO POST (Verify Before Tapping):</b>\n"
                    f"• Match: <b>{html.escape(staged_rec.home_team)} vs {html.escape(staged_rec.away_team)}</b>\n"
                    f"• Kickoff: <b>{ko_local}</b> ({html.escape(settings.bot_timezone)})\n"
                    f"• Pick: <b>{html.escape(staged_rec.market_label)} @ {staged_rec.odds_decimal:.2f}</b>"
                )
                safe_txt = (safe_txt[:3500] + confirm_box)
                btn_lbl = f"{staged_rec.home_team} vs {staged_rec.away_team} @ {staged_rec.odds_decimal:.2f}"
                kb = build_single_pick_keyboard(staged_rec.id, label_preview=btn_lbl)
            else:
                kb = build_single_pick_keyboard(reply.staged_pick_ids[-1])
        try:
            await thinking.edit_text(safe_txt, parse_mode="HTML", reply_markup=kb)
        except Exception:
            await message.answer(safe_txt, parse_mode="HTML", reply_markup=kb)

    @router.message(Command("learn"))
    async def cmd_learn(message: Message, bot: Bot) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        await message.answer("🧬 <i>Running Harness²-Lite performance &amp; walk-forward probe...</i>", parse_mode="HTML")
        await execute_weekly_learning_review(
            bot, repo, settings, leagues, thresholds, send_if_no_proposals=True
        )

    @router.message(Command("rollback"))
    async def cmd_rollback(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        overrides = LearnedOverridesStore(settings.abs_database_path.parent)
        ok, msg = overrides.rollback_last()
        if ok:
            fresh = load_thresholds_config(data_dir=settings.abs_database_path.parent)
            thresholds.clear()
            thresholds.update(fresh)
        await message.answer(f"↩️ {html.escape(msg)}")

    @router.callback_query(F.data.startswith("learn_apply:"))
    async def cb_learn_apply(callback: CallbackQuery) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        pid = (callback.data or "").split(":", 1)[1]
        ok, msg = apply_stored_learning_proposal(repo, settings, thresholds, pid)
        if ok:
            fresh = load_thresholds_config(data_dir=settings.abs_database_path.parent)
            thresholds.clear()
            thresholds.update(fresh)
        await callback.answer("Applied!" if ok else "Notice")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)
            await callback.message.answer(_md_to_telegram_html(msg), parse_mode="HTML")

    @router.callback_query(F.data.startswith("learn_reject:"))
    async def cb_learn_reject(callback: CallbackQuery) -> None:
        if not is_admin(callback.from_user.id if callback.from_user else None):
            await callback.answer("Unauthorized", show_alert=True)
            return
        pid = (callback.data or "").split(":", 1)[1]
        repo.set_state(f"learning_proposal:{pid}", "")
        await callback.answer("Proposal rejected")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)
            await callback.message.answer("⏭ Learning proposal rejected — current rules unchanged.")

    @router.message(Command("clear"))
    async def cmd_clear_agent(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        admin_agent.clear_history()
        await message.answer("🧹 Agent chat memory cleared.")

    @router.message(Command("ask"))
    async def cmd_ask(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        raw = (message.text or "").strip()
        parts = raw.split(maxsplit=1)
        q = parts[1] if len(parts) > 1 else ""
        await _handle_agent_chat(message, q)

    @router.message(F.chat.type == "private", F.text, ~F.text.startswith("/"))
    async def dm_free_chat(message: Message) -> None:
        if not is_admin(message.from_user.id if message.from_user else None):
            return
        await _handle_agent_chat(message, message.text or "")

    return router
