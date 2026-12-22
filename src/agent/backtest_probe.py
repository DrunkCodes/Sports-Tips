from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from src.db.models import PublishedPick
from src.db.repository import Repository


@dataclass
class BucketStats:
    league_id: str
    market_code: str
    total: int
    wins: int
    losses: int
    pushes: int
    win_rate: float
    profit_units: float
    roi_percent: float
    clv_count: int
    avg_clv_percent: float | None
    beat_close_rate: float | None


@dataclass
class ProbeResult:
    passed: bool
    reason: str
    total_before: int
    total_after: int
    in_sample_roi_before: float
    in_sample_roi_after: float
    oos_roi_before: float
    oos_roi_after: float
    oos_clv_before: float | None
    oos_clv_after: float | None


def load_settled_picks_ordered(repo: Repository) -> list[PublishedPick]:
    with repo.session() as s:
        stmt = (
            select(PublishedPick)
            .where(
                PublishedPick.status == "settled",
                PublishedPick.is_double_only.is_(False),
            )
            .order_by(PublishedPick.kickoff_utc.asc(), PublishedPick.id.asc())
        )
        return list(s.scalars(stmt).all())


def _slice_metrics(rows: list[PublishedPick]) -> dict[str, Any]:
    wins = sum(1 for r in rows if r.result == "WIN")
    losses = sum(1 for r in rows if r.result == "LOSS")
    staked = sum(float(r.stake_units or 1.0) for r in rows if r.result in ("WIN", "LOSS"))
    profit = sum(float(r.profit_units or 0.0) for r in rows)
    roi = round((profit / staked * 100.0), 2) if staked > 0 else 0.0
    wr = round((wins / (wins + losses) * 100.0), 1) if (wins + losses) > 0 else 0.0
    clvs = [float(r.clv_percent) for r in rows if r.clv_percent is not None]
    avg_clv = round(sum(clvs) / len(clvs), 2) if clvs else None
    return {
        "count": len(rows),
        "wins": wins,
        "losses": losses,
        "win_rate": wr,
        "profit": round(profit, 2),
        "roi": roi,
        "avg_clv": avg_clv,
    }


def evaluate_settled_performance(
    repo: Repository,
    min_bucket_picks: int = 20,
    min_clv_picks: int = 12,
) -> dict[str, Any]:
    """
    Aggregates settled picks + CLV by (league_id, market_code) and identifies statistically
    meaningful weak or strong buckets (guarded against tiny-sample noise).
    """
    rows = load_settled_picks_ordered(repo)
    overall = _slice_metrics(rows)

    grouped: dict[tuple[str, str], list[PublishedPick]] = {}
    for r in rows:
        grouped.setdefault((r.league_id, r.market_code), []).append(r)

    buckets: list[BucketStats] = []
    weak_buckets: list[BucketStats] = []
    strong_buckets: list[BucketStats] = []

    for (lg_id, mcode), items in grouped.items():
        m = _slice_metrics(items)
        clvs = [float(x.clv_percent) for x in items if x.clv_percent is not None]
        b = BucketStats(
            league_id=lg_id,
            market_code=mcode,
            total=len(items),
            wins=m["wins"],
            losses=m["losses"],
            pushes=len(items) - m["wins"] - m["losses"],
            win_rate=m["win_rate"],
            profit_units=m["profit"],
            roi_percent=m["roi"],
            clv_count=len(clvs),
            avg_clv_percent=m["avg_clv"],
            beat_close_rate=round(sum(1 for c in clvs if c > 0) / len(clvs) * 100.0, 1) if clvs else None,
        )
        buckets.append(b)

        enough_sample = (b.total >= min_bucket_picks) or (b.clv_count >= min_clv_picks)
        if enough_sample:
            if b.roi_percent <= -4.0 and (b.avg_clv_percent is None or b.avg_clv_percent < 0.0):
                weak_buckets.append(b)
            elif b.roi_percent >= 5.0 and (b.avg_clv_percent is None or b.avg_clv_percent > 1.0):
                strong_buckets.append(b)

    weak_buckets.sort(key=lambda b: (b.avg_clv_percent if b.avg_clv_percent is not None else 0.0, b.roi_percent))
    strong_buckets.sort(key=lambda b: (b.avg_clv_percent if b.avg_clv_percent is not None else 0.0, b.roi_percent), reverse=True)

    return {
        "total_settled": len(rows),
        "overall": overall,
        "buckets": buckets,
        "weak_buckets": weak_buckets,
        "strong_buckets": strong_buckets,
    }


def _passes_proposed_filter(pick: PublishedPick, mutation: dict[str, Any]) -> bool:
    t_type = str(mutation.get("target_type") or "")
    if t_type == "block_league_market":
        return not (
            pick.league_id == mutation.get("league_id")
            and pick.market_code == mutation.get("market_code")
        )
    if t_type == "threshold":
        key = str(mutation.get("key") or "")
        val = float(mutation.get("new_value") or 0.0)
        if key == "scoring.min_publish_trust_score":
            return int(pick.trust_score) >= int(round(val))
        if key == "scoring.extreme_divergence_ev_cap":
            if pick.market_code not in ("corners_home", "corners_total", "cards_total", "cards_home", "cards_away"):
                return float(pick.ev_percent) <= val
        if key == "scoring.derivative_divergence_ev_cap":
            if pick.market_code in ("corners_home", "corners_total", "cards_total", "cards_home", "cards_away"):
                return float(pick.ev_percent) <= val
    return True


def probe_mutation_walk_forward(
    repo: Repository,
    mutation: dict[str, Any],
    min_total_settled: int = 20,
) -> ProbeResult:
    """
    Deterministic Walk-Forward Out-of-Sample Probe (the 'Probe' stage of Harness²):
    Splits chronological settled picks 60% In-Sample / 40% Out-of-Sample and verifies
    whether the proposed harness mutation improves Out-of-Sample ROI and/or CLV without
    collapsing pick volume.
    """
    rows = load_settled_picks_ordered(repo)
    if len(rows) < min_total_settled:
        return ProbeResult(
            passed=False,
            reason=f"Insufficient settled history ({len(rows)} < {min_total_settled} minimum required).",
            total_before=len(rows),
            total_after=len(rows),
            in_sample_roi_before=0.0,
            in_sample_roi_after=0.0,
            oos_roi_before=0.0,
            oos_roi_after=0.0,
            oos_clv_before=None,
            oos_clv_after=None,
        )

    split_idx = max(1, int(len(rows) * 0.60))
    is_before = rows[:split_idx]
    oos_before = rows[split_idx:]

    is_after = [p for p in is_before if _passes_proposed_filter(p, mutation)]
    oos_after = [p for p in oos_before if _passes_proposed_filter(p, mutation)]
    total_after = len(is_after) + len(oos_after)

    m_is_b, m_is_a = _slice_metrics(is_before), _slice_metrics(is_after)
    m_oos_b, m_oos_a = _slice_metrics(oos_before), _slice_metrics(oos_after)

    if total_after == len(rows):
        return ProbeResult(
            passed=False,
            reason="Proposal had zero filtering effect on historical settled picks.",
            total_before=len(rows), total_after=total_after,
            in_sample_roi_before=m_is_b["roi"], in_sample_roi_after=m_is_a["roi"],
            oos_roi_before=m_oos_b["roi"], oos_roi_after=m_oos_a["roi"],
            oos_clv_before=m_oos_b["avg_clv"], oos_clv_after=m_oos_a["avg_clv"],
        )

    if total_after < max(8, int(len(rows) * 0.50)):
        return ProbeResult(
            passed=False,
            reason=f"Proposal removes too much volume ({total_after}/{len(rows)} picks kept).",
            total_before=len(rows), total_after=total_after,
            in_sample_roi_before=m_is_b["roi"], in_sample_roi_after=m_is_a["roi"],
            oos_roi_before=m_oos_b["roi"], oos_roi_after=m_oos_a["roi"],
            oos_clv_before=m_oos_b["avg_clv"], oos_clv_after=m_oos_a["avg_clv"],
        )

    oos_roi_gain = m_oos_a["roi"] - m_oos_b["roi"]
    is_roi_gain = m_is_a["roi"] - m_is_b["roi"]
    oos_clv_gain = (
        (m_oos_a["avg_clv"] - m_oos_b["avg_clv"])
        if (m_oos_a["avg_clv"] is not None and m_oos_b["avg_clv"] is not None)
        else 0.0
    )

    # Require genuine Out-of-Sample improvement (ROI lift >= +0.5% OR CLV lift >= +0.3% without hurting OOS ROI)
    passed = (oos_roi_gain >= 0.5 and is_roi_gain >= -1.0) or (oos_clv_gain >= 0.3 and oos_roi_gain >= 0.0)
    reason = (
        f"Walk-forward PASSED (OOS ROI {m_oos_b['roi']:+.1f}% -> {m_oos_a['roi']:+.1f}%, "
        f"IS ROI {m_is_b['roi']:+.1f}% -> {m_is_a['roi']:+.1f}%)."
        if passed
        else f"Walk-forward REJECTED (OOS ROI {m_oos_b['roi']:+.1f}% -> {m_oos_a['roi']:+.1f}%, no clear OOS edge)."
    )

    return ProbeResult(
        passed=passed,
        reason=reason,
        total_before=len(rows),
        total_after=total_after,
        in_sample_roi_before=m_is_b["roi"],
        in_sample_roi_after=m_is_a["roi"],
        oos_roi_before=m_oos_b["roi"],
        oos_roi_after=m_oos_a["roi"],
        oos_clv_before=m_oos_b["avg_clv"],
        oos_clv_after=m_oos_a["avg_clv"],
    )
