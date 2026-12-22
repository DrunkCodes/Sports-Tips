from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from src.db.models import PublishedPick, SafetyDoubleTicket
from src.db.repository import compute_daily_risk_fraction
from src.engine.trust_score import CandidatePick

SPORT_EMOJI = {
    "soccer": "⚽",
    "hockey": "🏒",
    "basketball": "🏀",
    "tennis": "🎾",
    "handball": "🤾",
    "volleyball": "🏐",
}

SPORT_LABEL = {
    "soccer": "Soccer",
    "hockey": "Ice Hockey",
    "basketball": "Basketball",
    "tennis": "Tennis",
    "handball": "Handball",
    "volleyball": "Volleyball",
}

NUM_BADGES = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣"]


def _fmt_kickoff(dt_utc: datetime, tz_name: str) -> str:
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")
    local_dt = dt_utc.astimezone(tz)
    return local_dt.strftime("%H:%M")


def _pretty_date(date_str: str) -> str:
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return dt.strftime("%a, %d %b %Y")
    except ValueError:
        return date_str


def _friendly_tier(raw_label: str, score: int) -> str:
    if score >= 86:
        return "Top Pick"
    if score >= 78:
        return "High Confidence"
    if "Tier" in raw_label:
        return "Solid Pick"
    return raw_label


def format_channel_picks_post(
    pick_date: str,
    picks: list[PublishedPick],
    double_ticket: SafetyDoubleTicket | None,
    double_legs: tuple[PublishedPick, PublishedPick] | None,
    tz_name: str,
) -> str:
    lines: list[str] = [
        f"🎯 <b>TODAY'S PICKS — {html.escape(_pretty_date(pick_date))}</b>",
        "",
    ]

    singles = [
        p for p in picks
        if not p.is_double_only and not getattr(p, "is_sportybet_special", False)
    ]
    sporty_picks = [
        p for p in picks
        if not p.is_double_only and getattr(p, "is_sportybet_special", False)
    ]

    for idx, p in enumerate(singles):
        badge = NUM_BADGES[idx] if idx < len(NUM_BADGES) else f"#{idx + 1}"
        sp_icon = SPORT_EMOJI.get(p.sport, "🏟")
        ko = _fmt_kickoff(p.kickoff_utc, tz_name)
        conf = _friendly_tier(p.tier_label, p.trust_score)
        reasons: list[str] = []
        try:
            reasons = json.loads(p.reasons_json)
        except Exception:
            pass

        lines.append(f"{badge} <b>{html.escape(p.league_name)}</b> • ⏰ {ko}")
        lines.append(f"{sp_icon} <b>{html.escape(p.home_team)} vs {html.escape(p.away_team)}</b>")
        lines.append(f"👉 Pick: <b>{html.escape(p.market_label)}</b>")
        lines.append(
            f"💰 Odds: <b>{p.odds_decimal:.2f}</b>  |  🛡 Trust: <b>{p.trust_score}/100</b> <i>({html.escape(conf)})</i>"
        )
        for r in reasons[:2]:
            lines.append(f"• <i>{html.escape(r)}</i>")
        lines.append("")

    if sporty_picks:
        if singles:
            lines.append("──────────────────────")
        lines.append("⚡ <b>SPORTYBET 1UP / 2UP SECTION</b>")
        lines.append("")
        for p in sporty_picks:
            ko = _fmt_kickoff(p.kickoff_utc, tz_name)
            conf = _friendly_tier(p.tier_label, p.trust_score)
            reasons = []
            try:
                reasons = json.loads(p.reasons_json)
            except Exception:
                pass
            lines.append(f"⚽ <b>{html.escape(p.league_name)}</b> • ⏰ {ko}")
            lines.append(f"<b>{html.escape(p.home_team)} vs {html.escape(p.away_team)}</b>")
            lines.append(f"👉 Pick: <b>{html.escape(p.market_label)}</b>")
            lines.append(
                f"💰 SportyBet Odds: <b>{p.odds_decimal:.2f}</b>  |  🛡 Trust: <b>{p.trust_score}/100</b> <i>({html.escape(conf)})</i>"
            )
            for r in reasons[:2]:
                lines.append(f"• <i>{html.escape(r)}</i>")
            lines.append("")

    if double_ticket and double_legs:
        l1, l2 = double_legs
        lines.append("──────────────────────")
        lines.append("🔒 <b>OPTIONAL 2-GAME COMBO</b>")
        lines.append(f"• {html.escape(l1.market_label)} @ <b>{l1.odds_decimal:.2f}</b>")
        lines.append(f"• {html.escape(l2.market_label)} @ <b>{l2.odds_decimal:.2f}</b>")
        lines.append(f"📈 Combined Odds: <b>{double_ticket.combined_odds:.2f}</b>")
        lines.append("")

    n_main = len(singles)
    n_sb = len(sporty_picks)
    n_all = n_main + n_sb
    if n_all > 0:
        lines.append("💡 <b>Daily Staking Guide (on 1,000 bankroll):</b>")
        if n_main > 0:
            f_main = compute_daily_risk_fraction(n_main)
            tot_m = int(round(1000.0 * f_main))
            each_m = int(round(tot_m / n_main))
            lines.append(f"• <i>Main Picks Only: Stake <b>{each_m}</b> per game ({tot_m} total today)</i>")
        if n_sb > 0 and n_main > 0:
            f_all = compute_daily_risk_fraction(n_all)
            tot_all = int(round(1000.0 * f_all))
            each_all = int(round(tot_all / n_all))
            lines.append(f"• <i>Playing Both Sections: Stake <b>{each_all}</b> across all {n_all} games ({tot_all} total today)</i>")
        elif n_sb > 0 and n_main == 0:
            f_sb = compute_daily_risk_fraction(n_sb)
            tot_sb = int(round(1000.0 * f_sb))
            each_sb = int(round(tot_sb / n_sb))
            lines.append(f"• <i>SportyBet Picks: Stake <b>{each_sb}</b> per game ({tot_sb} total today)</i>")

    return "\n".join(lines)


def format_candidate_preview(
    candidates: list[CandidatePick],
    sporty_candidates: list[CandidatePick],
    double_pair: tuple[CandidatePick, CandidatePick] | None,
    trap_warnings: list[CandidatePick],
    tz_name: str,
    news_verdicts: dict[str, Any] | None = None,
) -> str:
    nv_map = news_verdicts or {}

    def _nv_key(c: CandidatePick) -> str:
        return f"{c.match.match_key}:{c.market_code}:{c.selection}:{c.line}"
    if not candidates and not sporty_candidates and not double_pair:
        msg = (
            "🔍 <b>TODAY'S SCAN PREVIEW</b>\n\n"
            "No upcoming games passed our <b>71/100 Trust</b> safety check today.\n"
            "<i>We skip quiet days rather than forcing weak picks.</i>"
        )
    else:
        lines = [
            f"🔍 <b>TODAY'S SCAN PREVIEW ({len(candidates)} Main + {len(sporty_candidates)} SportyBet)</b>",
            "",
        ]
        for idx, c in enumerate(candidates):
            ko = _fmt_kickoff(c.match.kickoff_utc, tz_name)
            sp_icon = SPORT_EMOJI.get(c.match.sport, "🏟")
            conf = _friendly_tier(c.tier_label, c.trust_score)
            lines.append(
                f"{idx + 1}. {sp_icon} <b>{html.escape(c.match.league_name)}</b> • ⏰ {ko}\n"
                f"   <b>{html.escape(c.match.home_team)} vs {html.escape(c.match.away_team)}</b>"
            )
            lines.append(
                f"   👉 <b>{html.escape(c.market_label)}</b> @ <b>{c.odds_decimal:.2f}</b> | 🛡 <b>{c.trust_score}/100</b> ({html.escape(conf)})"
            )
            for r in c.reasons[:2]:
                lines.append(f"   • <i>{html.escape(r)}</i>")
            lines.append("")

        if sporty_candidates:
            lines.append("⚡ <b>SPORTYBET 1UP / 2UP SECTION</b>")
            for c in sporty_candidates:
                ko = _fmt_kickoff(c.match.kickoff_utc, tz_name)
                conf = _friendly_tier(c.tier_label, c.trust_score)
                lines.append(
                    f"• ⚽ <b>{html.escape(c.match.league_name)}</b> • ⏰ {ko}\n"
                    f"  <b>{html.escape(c.match.home_team)} vs {html.escape(c.match.away_team)}</b>\n"
                    f"  👉 <b>{html.escape(c.market_label)}</b> @ <b>{c.odds_decimal:.2f}</b> | 🛡 <b>{c.trust_score}/100</b> ({html.escape(conf)})"
                )
                for r in c.reasons[:2]:
                    lines.append(f"  • <i>{html.escape(r)}</i>")
                lines.append("")

        if double_pair:
            a, b = double_pair
            comb = round(a.odds_decimal * b.odds_decimal, 2)
            lines.append(
                f"🔒 <b>2-Game Combo Ready ({comb:.2f}):</b>\n"
                f"• {html.escape(a.market_label)} @ {a.odds_decimal:.2f}\n"
                f"• {html.escape(b.market_label)} @ {b.odds_decimal:.2f}"
            )
        msg = "\n".join(lines)

    if trap_warnings:
        w_lines = ["", "⚠️ <b>HELD BACK FOR MANUAL CHECK (Unusual Odds Gap):</b>"]
        seen_matches: set[str] = set()
        shown = 0
        for w in trap_warnings:
            if w.match.match_key in seen_matches:
                continue
            seen_matches.add(w.match.match_key)
            nv = nv_map.get(_nv_key(w))
            news_txt = ""
            if nv and getattr(nv, "note", ""):
                news_txt = f"\n   📰 <i>{html.escape(nv.note)}</i>"
                if getattr(nv, "safer_suggestion", ""):
                    news_txt += f" → <i>Safer: {html.escape(nv.safer_suggestion)}</i>"
            w_lines.append(
                f"• {html.escape(w.match.home_team)} vs {html.escape(w.match.away_team)}: "
                f"{html.escape(w.market_label)} @ {w.odds_decimal:.2f} (check team news){news_txt}"
            )
            shown += 1
            if shown >= 5:
                break
        w_lines.append("<i>💬 Reply to me here to inspect safer lines or ask me to stage any match for the channel.</i>")
        msg += "\n" + "\n".join(w_lines)

    return msg


def format_settlement_recap(
    settled_items: list[dict[str, Any]],
    week_sim: dict[str, Any] | None = None,
) -> str:
    status_word = {
        "WIN": "✅ <b>WON</b>",
        "LOSS": "❌ <b>LOST</b>",
        "PUSH": "➖ <b>REFUND</b>",
        "VOID": "➖ <b>REFUND</b>",
    }

    main_items = [x for x in settled_items if not x.get("is_sportybet_special")]
    sb_items = [x for x in settled_items if x.get("is_sportybet_special")]

    lines = [
        "📋 <b>YESTERDAY'S RESULTS</b>",
        "",
    ]

    for item in main_items:
        badge = status_word.get(item["result"], item["result"])
        lines.append(
            f"{badge} — <b>{html.escape(item['home'])} vs {html.escape(item['away'])}</b> <i>({html.escape(item['score'])})</i>\n"
            f"   👉 {html.escape(item['market'])} @ <b>{item['odds']:.2f}</b>"
        )
        lines.append("")

    if sb_items:
        lines.append("⚡ <b>SportyBet 1UP / 2UP Results:</b>")
        for item in sb_items:
            badge = status_word.get(item["result"], item["result"])
            lines.append(
                f"{badge} — <b>{html.escape(item['home'])} vs {html.escape(item['away'])}</b> <i>({html.escape(item['score'])})</i>\n"
                f"   👉 {html.escape(item['market'])} @ <b>{item['odds']:.2f}</b>"
            )
            lines.append("")

    wins = sum(1 for x in settled_items if x["result"] == "WIN")
    losses = sum(1 for x in settled_items if x["result"] == "LOSS")
    pushes = sum(1 for x in settled_items if x["result"] in ("PUSH", "VOID"))
    decided = wins + losses
    rate = round((wins / decided * 100.0), 1) if decided > 0 else 0.0

    summary_parts = [f"<b>{wins} Won</b>", f"<b>{losses} Lost</b>"]
    if pushes > 0:
        summary_parts.append(f"<b>{pushes} Refund</b>")
    lines.append(f"📊 Result Summary: {' • '.join(summary_parts)}" + (f" (<b>{rate:g}%</b>)" if decided > 0 else ""))

    if week_sim and week_sim.get("total_picks", 0) > 0:
        end_bal = week_sim["ending_bankroll"]
        net = week_sim["net_profit"]
        sign = "+" if net >= 0 else ""
        lines.append(
            f"💰 Main 1,000 Plan: <b>1,000 → {end_bal:,.2f}</b> (<b>{sign}{net:,.2f}</b>)"
        )
    sb_sim = (week_sim or {}).get("sportybet_sim") or {}
    if sb_sim and sb_sim.get("total_picks", 0) > 0:
        sb_end = sb_sim["ending_bankroll"]
        sb_net = sb_sim["net_profit"]
        sb_sign = "+" if sb_net >= 0 else ""
        lines.append(
            f"⚡ SportyBet 1,000 Plan: <b>1,000 → {sb_end:,.2f}</b> (<b>{sb_sign}{sb_net:,.2f}</b>)"
        )

    return "\n".join(lines)


def format_weekly_bankroll_report(week_sim: dict[str, Any], is_final_weekly_post: bool = True) -> str:
    start_d = _pretty_date(week_sim["start_date"])
    end_d = _pretty_date(week_sim["end_date"])
    title = "🏆 <b>WEEKLY PERFORMANCE & 1,000 TRACKER</b>" if is_final_weekly_post else "📊 <b>THIS WEEK'S LIVE 1,000 TRACKER</b>"

    wins = week_sim["wins"]
    losses = week_sim["losses"]
    pushes = week_sim["pushes"]
    win_rate = week_sim["win_rate"]
    start_b = week_sim["starting_bankroll"]
    end_b = week_sim["ending_bankroll"]
    net = week_sim["net_profit"]
    growth = week_sim["growth_percent"]
    risk_pct = week_sim["daily_risk_percent"]
    sign = "+" if net >= 0 else ""

    max_pg = week_sim.get("max_per_game_percent", 8)
    lines = [
        title,
        f"🗓 <i>{html.escape(start_d)} – {html.escape(end_d)}</i>",
        f"🛡 <i>Rule: Max {max_pg}% per game • Max {risk_pct}% per day</i>",
        "",
        "💰 <b>MAIN PICKS 1,000 TRACKER:</b>",
        f"• Win Rate: {wins} Won • {losses} Lost"
        + (f" • {pushes} Refund" if pushes else "")
        + f" (<b>{win_rate:g}%</b>)",
        f"• Balance: <b>{start_b:,.2f} → {end_b:,.2f}</b> (<b>{sign}{net:,.2f}</b> | <b>{sign}{growth:g}%</b>)",
    ]

    sb_sim = week_sim.get("sportybet_sim") or {}
    if sb_sim.get("total_picks", 0) > 0:
        sb_end = sb_sim["ending_bankroll"]
        sb_net = sb_sim["net_profit"]
        sb_gr = sb_sim["growth_percent"]
        sb_wr = sb_sim["win_rate"]
        sb_sign = "+" if sb_net >= 0 else ""
        lines.extend(
            [
                "",
                "⚡ <b>SPORTYBET 1UP / 2UP 1,000 TRACKER:</b>",
                f"• Win Rate: {sb_sim['wins']} Won • {sb_sim['losses']} Lost (<b>{sb_wr:g}%</b>)",
                f"• Balance: <b>{start_b:,.2f} → {sb_end:,.2f}</b> (<b>{sb_sign}{sb_net:,.2f}</b> | <b>{sb_sign}{sb_gr:g}%</b>)",
            ]
        )

    if week_sim.get("daily_log"):
        lines.append("")
        lines.append("📅 <b>Day-by-Day Progress:</b>")
        for d in week_sim["daily_log"]:
            try:
                day_lbl = datetime.strptime(d["date"], "%Y-%m-%d").strftime("%a %d %b")
            except ValueError:
                day_lbl = d["date"]
            ns = "+" if d["net"] >= 0 else ""
            lines.append(
                f"• {day_lbl}: {d['wins']}W-{d['losses']}L → <b>{d['after']:,.2f}</b> ({ns}{d['net']:,.2f})"
            )

    if week_sim.get("by_sport"):
        lines.append("")
        lines.append("🏟 <b>By Sport:</b>")
        for sp_key, sp_data in week_sim["by_sport"].items():
            icon = SPORT_EMOJI.get(sp_key, "•")
            lbl = SPORT_LABEL.get(sp_key, sp_key.capitalize())
            sw, sl = sp_data["wins"], sp_data["losses"]
            sr = round((sw / (sw + sl) * 100.0), 0) if (sw + sl) > 0 else 0
            lines.append(f"{icon} {lbl}: <b>{sw}W - {sl}L</b> ({sr:g}%)")

    sb_w = week_sim.get("sportybet_wins", 0)
    sb_l = week_sim.get("sportybet_losses", 0)
    if (sb_w + sb_l) > 0:
        sb_r = round((sb_w / (sb_w + sb_l) * 100.0), 0)
        lines.append(f"⚡ SportyBet 1UP/2UP Section: <b>{sb_w}W - {sb_l}L</b> ({sb_r:g}%)")

    if is_final_weekly_post:
        lines.append("")
        lines.append("🔄 <i>New week resets to 1,000 today!</i>")

    return "\n".join(lines)
