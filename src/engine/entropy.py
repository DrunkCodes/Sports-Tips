from __future__ import annotations

import math


def coefficient_of_variation(values: list[float]) -> float:
    """Dispersion metric CV = std / mean. Lower = tighter behavioral repeatability."""
    n = len(values)
    if n < 3:
        return 0.65
    mean = sum(values) / n
    if mean <= 0.05:
        return 0.50
    var = sum((x - mean) ** 2 for x in values) / n
    return math.sqrt(var) / mean


def binary_shannon_entropy(hit_rate: float) -> float:
    """
    Shannon entropy H(p) in [0.0, 1.0].
    p = 0.50 -> H = 1.00 (pure coin-flip chaos)
    p = 0.85 -> H = 0.61 (strong behavioral lock)
    p = 0.92 -> H = 0.40 (clockwork regime consistency)
    """
    p = max(0.001, min(0.999, hit_rate))
    q = 1.0 - p
    return -(p * math.log2(p) + q * math.log2(q))


def consistency_pillar_score(
    regime_hit_rate: float,
    regime_sample_n: int,
    team_cv: float,
    league_median_cv: float,
    max_points: int = 35,
) -> tuple[int, bool]:
    """
    Computes Pillar 1: Behavioral Consistency / Low Entropy (0–35 pts)
    and returns (points, passes_entropy_gate).
    """
    if regime_sample_n < 4:
        return (0, False)

    # Reject chaotic teams whose scoring dispersion is far worse than league median
    cv_ratio = team_cv / max(0.15, league_median_cv)
    if cv_ratio > 1.38 and regime_hit_rate < 0.68:
        return (8, False)

    # 1. Script Repeatability / Low Binary Entropy (0–22 pts)
    # Only reward directional consistency in favor of our script (hit_rate > 0.55)
    if regime_hit_rate <= 0.52:
        repeat_pts = 0.0
    else:
        entropy = binary_shannon_entropy(regime_hit_rate)
        # Map hit_rate 0.55..0.90 -> 6..22 pts, boosted by low entropy
        repeat_pts = min(22.0, max(0.0, (regime_hit_rate - 0.50) * 52.0 + (1.0 - entropy) * 4.5))

    # 2. Tight Dispersion / Low CV Bonus (0–8 pts)
    if cv_ratio <= 0.82:
        cv_pts = 8.0
    elif cv_ratio <= 0.98:
        cv_pts = 6.0
    elif cv_ratio <= 1.12:
        cv_pts = 4.0
    elif cv_ratio <= 1.28:
        cv_pts = 2.0
    else:
        cv_pts = 0.0

    # 3. Sample Maturity Confidence (0–5 pts)
    sample_pts = min(5.0, max(1.0, (regime_sample_n - 3) * 0.65))

    total = int(round(min(float(max_points), repeat_pts + cv_pts + sample_pts)))
    return (total, True)
