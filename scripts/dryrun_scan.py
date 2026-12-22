from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bot.formatter import format_candidate_preview
from src.bot.gemini_writer import enrich_candidates_with_gemini
from src.config import get_settings, load_leagues_config, load_thresholds_config
from src.db.repository import Repository
from src.engine.trust_score import evaluate_upcoming_slate
from src.ingest.pipeline import run_data_sync_pipeline


async def run_dryrun() -> None:
    settings = get_settings()
    leagues = load_leagues_config()
    thresholds = load_thresholds_config(data_dir=settings.abs_database_path.parent)
    repo = Repository(settings.abs_database_path)

    print("=== 1. Running Multi-Sport Data & Odds Sync ===")
    sync_res = await run_data_sync_pipeline(repo, settings, leagues, thresholds, bootstrap=True)
    print("Sync Summary:", sync_res)
    print("Total DB Matches:", repo.compute_stats_summary()["db_matches"])

    print("\n=== 2. Evaluating Upcoming 26h Slate with Behavioral Trust Scorer ===")
    singles, sporty_specials, double_pair, traps = evaluate_upcoming_slate(repo, leagues, thresholds, horizon_hours=26)
    all_cands = [*singles, *sporty_specials]
    if all_cands and settings.gemini_api_key:
        await enrich_candidates_with_gemini(all_cands, settings.gemini_api_key, settings.gemini_model)
    print(
        f"Main Singles: {len(singles)} | SportyBet Specials: {len(sporty_specials)} | "
        f"Safety Double: {double_pair is not None} | Trap Warnings: {len(traps)}"
    )
    print("\n--- Formatted Telegram Preview ---")
    print(format_candidate_preview(singles, sporty_specials, double_pair, traps, settings.bot_timezone))


if __name__ == "__main__":
    asyncio.run(run_dryrun())
