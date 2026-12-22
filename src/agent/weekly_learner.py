from __future__ import annotations

import html
import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from aiogram import Bot
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.agent.backtest_probe import (
    ProbeResult,
    evaluate_settled_performance,
    probe_mutation_walk_forward,
)
from src.agent.knowledge_store import KnowledgeStore
from src.agent.overrides import LearnedOverridesStore
from src.config import LeagueConfig, Settings
from src.db.repository import Repository

logger = logging.getLogger(__name__)


@dataclass
class LearningProposal:
    proposal_id: str
    title: str
    summary: str
    mutation: dict[str, Any]
    probe: ProbeResult
    lesson_note: str


def generate_verified_learning_proposals(
    repo: Repository,
    thresholds: dict[str, Any],
    min_bucket_picks: int = 20,
    min_clv_picks: int = 12,
    min_total_settled: int = 20,
) -> tuple[dict[str, Any], list[LearningProposal]]:
    """
    Harness²-Lite Propose -> Probe pipeline:
      1. Inspect settled picks + CLV across all (league_id, market_code) buckets.
      2. Propose bounded candidate edits ONLY when sample thresholds are met.
      3. Deterministically Probe every candidate via Out-of-Sample walk-forward validation.
      4. Return only proposals that PASS out-of-sample verification!
    """
    perf = evaluate_settled_performance(
        repo, min_bucket_picks=min_bucket_picks, min_clv_picks=min_clv_picks
    )
    if perf["total_settled"] < min_total_settled:
        return (perf, [])

    candidates: list[tuple[str, str, dict[str, Any], str]] = []

    # Candidate Type 1: Block systematically underperforming (league, market) buckets
    for wb in perf["weak_buckets"][:3]:
        clv_str = f", avg CLV {wb.avg_clv_percent:+.1f}%" if wb.avg_clv_percent is not None else ""
        candidates.append(
            (
                f"Block {wb.market_code} in {wb.league_id}",
                f"Weak bucket: {wb.wins}W-{wb.losses}L ({wb.win_rate}% WR, {wb.roi_percent:+.1f}% ROI{clv_str} over {wb.total} picks).",
                {"target_type": "block_league_market", "league_id": wb.league_id, "market_code": wb.market_code},
                f"Blocked `{wb.market_code}` in `{wb.league_id}` after {wb.total} picks ({wb.roi_percent:+.1f}% ROI{clv_str}).",
            )
        )

    # Candidate Type 2: Tighten min_publish_trust_score by +2 if overall ROI is negative and OOS improves
    cur_min_trust = int((thresholds.get("scoring") or {}).get("min_publish_trust_score", 71))
    if perf["overall"]["roi"] < 0.0 and cur_min_trust < 79:
        nxt_trust = cur_min_trust + 2
        candidates.append(
            (
                f"Raise Trust floor {cur_min_trust} → {nxt_trust}",
                f"Overall ROI is {perf['overall']['roi']:+.1f}% across {perf['total_settled']} picks; testing stricter Trust cutoff.",
                {"target_type": "threshold", "key": "scoring.min_publish_trust_score", "new_value": nxt_trust},
                f"Raised min_publish_trust_score {cur_min_trust}->{nxt_trust} after walk-forward OOS lift.",
            )
        )

    verified: list[LearningProposal] = []
    for title, summary, mutation, lesson_note in candidates:
        probe = probe_mutation_walk_forward(repo, mutation, min_total_settled=min_total_settled)
        if probe.passed:
            verified.append(
                LearningProposal(
                    proposal_id=uuid.uuid4().hex[:8],
                    title=title,
                    summary=summary,
                    mutation=mutation,
                    probe=probe,
                    lesson_note=lesson_note,
                )
            )
        else:
            logger.info("Learning proposal rejected by OOS probe (%s): %s", title, probe.reason)

    return (perf, verified[:2])


def format_learning_report_html(perf: dict[str, Any], proposals: list[LearningProposal]) -> str:
    tot = perf["total_settled"]
    ov = perf["overall"]
    lines = [
        "🧬 <b>WEEKLY SELF-LEARNING REVIEW (Harness²-Lite)</b>",
        f"• Settled Sample: <b>{tot}</b> picks ({ov['wins']}W-{ov['losses']}L | ROI: <b>{ov['roi']:+.1f}%</b>)",
    ]
    if ov.get("avg_clv") is not None:
        lines.append(f"• Avg Closing Line Value (CLV): <b>{ov['avg_clv']:+.2f}%</b>")

    if tot < 20:
        lines.append("")
        lines.append(
            f"🛡 <i>Gathering evidence ({tot}/20 minimum settled picks). "
            "No parameters changed — we never overfit to small samples.</i>"
        )
        return "\n".join(lines)

    if not proposals:
        lines.append("")
        lines.append(
            "✅ <i>No parameter changes passed out-of-sample walk-forward verification this week. "
            "Current rules remain optimal.</i>"
        )
        return "\n".join(lines)

    lines.append("")
    lines.append("🔬 <b>Backtest-Verified Proposal(s) Ready for Your Approval:</b>")
    for idx, prop in enumerate(proposals, start=1):
        p = prop.probe
        lines.append(
            f"\n{idx}. <b>{html.escape(prop.title)}</b>\n"
            f"   • Evidence: <i>{html.escape(prop.summary)}</i>\n"
            f"   • Walk-Forward Proof: OOS ROI <b>{p.oos_roi_before:+.1f}% → {p.oos_roi_after:+.1f}%</b> "
            f"(kept {p.total_after}/{p.total_before} picks)"
        )
    lines.append("\n<i>Tap below to apply &amp; log the lesson, or reject to keep current rules.</i>")
    return "\n".join(lines)


def build_proposal_keyboard(proposal_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✅ Apply & Log Lesson", callback_data=f"learn_apply:{proposal_id}"),
                InlineKeyboardButton(text="❌ Reject", callback_data=f"learn_reject:{proposal_id}"),
            ]
        ]
    )


async def execute_weekly_learning_review(
    bot: Bot,
    repo: Repository,
    settings: Settings,
    leagues: list[LeagueConfig],
    thresholds: dict[str, Any],
    send_if_no_proposals: bool = False,
) -> dict[str, Any]:
    """
    Scheduled Sunday night job (or triggered anytime via /learn):
    Runs Propose -> Walk-Forward Probe and sends 1-tap approval proposals to Admin DM.
    """
    perf, proposals = generate_verified_learning_proposals(repo, thresholds)
    for prop in proposals:
        payload = {
            "proposal_id": prop.proposal_id,
            "title": prop.title,
            "summary": prop.summary,
            "mutation": prop.mutation,
            "lesson_note": prop.lesson_note,
            "probe_reason": prop.probe.reason,
        }
        repo.set_state(f"learning_proposal:{prop.proposal_id}", json.dumps(payload))

    if not proposals and not send_if_no_proposals:
        return {"total_settled": perf["total_settled"], "proposals": 0}

    report_html = format_learning_report_html(perf, proposals)
    kb = build_proposal_keyboard(proposals[0].proposal_id) if proposals else None
    try:
        await bot.send_message(
            chat_id=settings.telegram_admin_id,
            text=report_html,
            parse_mode="HTML",
            reply_markup=kb,
        )
    except Exception as exc:
        logger.warning("Weekly learning DM failed: %s", exc)

    return {"total_settled": perf["total_settled"], "proposals": len(proposals)}


def apply_stored_learning_proposal(
    repo: Repository,
    settings: Settings,
    thresholds: dict[str, Any],
    proposal_id: str,
) -> tuple[bool, str]:
    raw = repo.get_state(f"learning_proposal:{proposal_id}", "")
    if not raw:
        return (False, "Proposal not found or already expired.")
    try:
        payload = json.loads(raw)
    except Exception:
        return (False, "Corrupted proposal payload.")

    overrides = LearnedOverridesStore(settings.abs_database_path.parent)
    ok, msg = overrides.apply_mutation(payload["mutation"], current_thresholds=thresholds)
    if not ok:
        return (False, msg)

    ks = KnowledgeStore(settings.abs_database_path.parent / "knowledge")
    ks.append_lesson(
        payload.get("title", "Applied Learning Proposal"),
        f"- {payload.get('lesson_note', '')}\n- Probe: {payload.get('probe_reason', '')}",
    )
    if payload["mutation"].get("league_id"):
        ks.append_league_note(
            payload["mutation"]["league_id"],
            payload.get("lesson_note", payload.get("title", "")),
            source="weekly_learner",
        )
    repo.set_state(f"learning_proposal:{proposal_id}", "")
    return (True, f"✅ {msg}\nLogged to `data/knowledge/lessons.md`. Use /rollback anytime to revert.")
