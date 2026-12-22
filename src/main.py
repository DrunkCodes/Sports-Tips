from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aiogram import Bot, Dispatcher
from aiogram.types import BotCommand, BotCommandScopeChat, BotCommandScopeDefault
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from src.agent.weekly_learner import execute_weekly_learning_review
from src.bot.admin_handlers import build_admin_router
from src.bot.publisher import execute_morning_pipeline
from src.config import get_settings, load_leagues_config, load_thresholds_config
from src.db.repository import Repository
from src.engine.clv import capture_closing_lines_for_upcoming_picks
from src.ingest.pipeline import run_data_sync_pipeline


def setup_logging(log_dir_path) -> None:
    log_dir_path.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir_path / "bot.log", encoding="utf-8"),
        ],
    )
    # Prevent httpx from logging full URLs containing query-string API keys
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _parse_hhmm(hhmm: str) -> tuple[int, int]:
    parts = hhmm.strip().split(":")
    return (int(parts[0]), int(parts[1]))


async def main() -> None:
    settings = get_settings()
    setup_logging(settings.abs_log_dir)
    logger = logging.getLogger("main")

    leagues = load_leagues_config()
    thresholds = load_thresholds_config(data_dir=settings.abs_database_path.parent)
    repo = Repository(settings.abs_database_path)

    if not repo.get_state("publish_mode"):
        repo.set_state("publish_mode", settings.default_publish_mode.upper())

    started_at = datetime.now(timezone.utc)
    bot = Bot(token=settings.telegram_bot_token)
    dp = Dispatcher()
    dp.include_router(build_admin_router(repo, settings, leagues, thresholds, started_at))

    # Register native Telegram "/" autocomplete command menu (private admin list vs minimal public list)
    try:
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Welcome & channel link"),
                BotCommand(command="help", description="Show help info"),
            ],
            scope=BotCommandScopeDefault(),
        )
        await bot.set_my_commands(
            [
                BotCommand(command="scan", description="Preview upcoming 26h picks & held-back games"),
                BotCommand(command="ask", description="Chat with the Sports Strategist Agent"),
                BotCommand(command="status", description="System health, DB & API quota"),
                BotCommand(command="weekly", description="Live 1,000 bankroll tracker"),
                BotCommand(command="stats", description="Win rate, ROI & CLV stats"),
                BotCommand(command="settle", description="Check scores & grade open picks"),
                BotCommand(command="learn", description="Run weekly self-learning & backtest probe"),
                BotCommand(command="rollback", description="Revert last applied learned override"),
                BotCommand(command="mode", description="Switch AUTO / REVIEW / PAUSED"),
                BotCommand(command="leagues", description="View or toggle active leagues"),
                BotCommand(command="backup", description="Download SQLite database backup"),
                BotCommand(command="clear", description="Reset agent chat memory"),
                BotCommand(command="help", description="Full admin command guide"),
            ],
            scope=BotCommandScopeChat(chat_id=settings.telegram_admin_id),
        )
        logger.info("Registered Telegram '/' slash-command menu for admin chat.")
    except Exception as exc:
        logger.warning("Telegram command menu registration skipped: %s", exc)

    current_count = repo.compute_stats_summary()["db_matches"]
    if current_count < 100:
        logger.info("Initial database bootstrap (<100 matches found). Syncing multi-sport seasons...")
        try:
            await run_data_sync_pipeline(repo, settings, leagues, thresholds, bootstrap=True)
        except Exception as exc:
            logger.error("Initial bootstrap sync warning: %s", exc)

    try:
        tz = ZoneInfo(settings.bot_timezone)
    except Exception:
        tz = ZoneInfo("UTC")

    scan_h, scan_m = _parse_hhmm(settings.daily_scan_cron)

    scheduler = AsyncIOScheduler(timezone=tz)
    scheduler.add_job(
        execute_morning_pipeline,
        CronTrigger(hour=scan_h, minute=scan_m, timezone=tz),
        args=[bot, repo, settings, leagues, thresholds],
        id="daily_morning_pipeline",
        replace_existing=True,
    )
    scheduler.add_job(
        capture_closing_lines_for_upcoming_picks,
        IntervalTrigger(minutes=15),
        args=[repo, leagues],
        id="clv_closing_line_capture",
        replace_existing=True,
    )
    scheduler.add_job(
        execute_weekly_learning_review,
        CronTrigger(day_of_week="sun", hour=22, minute=0, timezone=tz),
        args=[bot, repo, settings, leagues, thresholds, False],
        id="weekly_learning_review",
        replace_existing=True,
    )
    scheduler.start()

    mode = repo.get_state("publish_mode", settings.default_publish_mode).upper()
    total_matches = repo.compute_stats_summary()["db_matches"]
    logger.info(
        "My Sports Tips Bot online | Mode=%s | DB Matches=%d | Morning Pipeline=%02d:%02d (%s)",
        mode, total_matches, scan_h, scan_m, settings.bot_timezone,
    )

    try:
        await bot.send_message(
            chat_id=settings.telegram_admin_id,
            text=(
                "🟢 <b>My Sports Tips Updated & Online</b>\n"
                f"• Channel: <b>{settings.telegram_channel_username}</b>\n"
                f"• Mode: <b>{mode}</b>\n"
                f"• Daily Run ({settings.bot_timezone}): <code>{settings.daily_scan_cron}</code>\n"
                "  <i>1. Grades & posts yesterday's results\n"
                "  2. Every Monday: Posts weekly 1,000 bankroll & win-rate report\n"
                "  3. Posts today's simplified predictions</i>\n\n"
                "Send /weekly anytime to view the live 1,000 tracker."
            ),
            parse_mode="HTML",
        )
    except Exception as exc:
        logger.warning("Admin startup heartbeat skipped: %s", exc)

    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        scheduler.shutdown(wait=False)
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
