from __future__ import annotations


def american_to_decimal(american: int | float | str | None) -> float | None:
    if american is None:
        return None
    try:
        val = float(str(american).replace("+", "").strip())
    except ValueError:
        return None
    if val == 0:
        return None
    if val > 0:
        return round(1.0 + (val / 100.0), 4)
    return round(1.0 + (100.0 / abs(val)), 4)


def devig_two_way(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Multiplicative de-vigging for 2-outcome markets (Totals, Spreads, DNB, BTTS, ML)."""
    if odds_a <= 1.0 or odds_b <= 1.0:
        return (0.5, 0.5)
    ra = 1.0 / odds_a
    rb = 1.0 / odds_b
    overround = ra + rb
    if overround <= 0:
        return (0.5, 0.5)
    return (ra / overround, rb / overround)


def devig_three_way(odds_home: float, odds_draw: float, odds_away: float) -> tuple[float, float, float]:
    """Multiplicative de-vigging for 3-outcome 1X2 markets."""
    if odds_home <= 1.0 or odds_draw <= 1.0 or odds_away <= 1.0:
        return (0.3333, 0.3333, 0.3334)
    rh = 1.0 / odds_home
    rd = 1.0 / odds_draw
    ra = 1.0 / odds_away
    overround = rh + rd + ra
    if overround <= 0:
        return (0.3333, 0.3333, 0.3334)
    return (rh / overround, rd / overround, ra / overround)


def derive_dnb_from_1x2(odds_home: float, odds_draw: float, odds_away: float, margin_keep: float = 0.985) -> tuple[float, float, float, float]:
    """
    When a feed provides 1X2 odds without explicit Draw-No-Bet, derive realistic DNB decimal odds
    and fair conditional win probabilities P(Home | not Draw), P(Away | not Draw).
    """
    ph, pd, pa = devig_three_way(odds_home, odds_draw, odds_away)
    non_draw = ph + pa
    if non_draw <= 0.05:
        return (1.9, 1.9, 0.5, 0.5)
    p_home_dnb = ph / non_draw
    p_away_dnb = pa / non_draw
    # Estimate realistic bookmaker DNB odds preserving typical bookmaker vig from original 1X2 overround
    raw_overround = (1.0 / odds_home) + (1.0 / odds_draw) + (1.0 / odds_away)
    vig_factor = max(1.03, min(1.08, raw_overround * margin_keep))
    dnb_home_odds = max(1.05, round(1.0 / (p_home_dnb * vig_factor), 3))
    dnb_away_odds = max(1.05, round(1.0 / (p_away_dnb * vig_factor), 3))
    return (dnb_home_odds, dnb_away_odds, p_home_dnb, p_away_dnb)
