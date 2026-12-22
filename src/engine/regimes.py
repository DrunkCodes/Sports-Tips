from __future__ import annotations

import statistics
from dataclasses import dataclass

from src.db.models import MatchRecord
from src.engine.entropy import coefficient_of_variation


def bayes_shrink(sample_mean: float, sample_n: int, prior_mean: float, k: float = 4.0) -> float:
    if sample_n <= 0:
        return prior_mean
    return (sample_n * sample_mean + k * prior_mean) / (sample_n + k)


@dataclass
class LeaguePriors:
    sport: str
    total_games: int
    home_scored_avg: float
    away_scored_avg: float
    total_avg: float
    total_std: float
    margin_std: float
    median_team_cv: float
    home_corners_avg: float
    away_corners_avg: float
    home_cards_avg: float = 2.05
    away_cards_avg: float = 2.30
    q1_home_avg: float = 20.5
    q1_away_avg: float = 19.5
    q1_total_std: float = 7.2
    q1_margin_std: float = 5.8
    h1_home_avg: float = 40.5
    h1_away_avg: float = 38.5
    h1_total_std: float = 10.5
    h1_margin_std: float = 8.2


@dataclass
class TeamRegimeProfile:
    team_canonical: str
    total_games: int
    regime_games: int           # Strictly Home games (if home today) or Away games (if away today)
    strength_diff_per_game: float
    tier_rank: int              # 1 = Top-Third, 2 = Mid-Third, 3 = Bottom-Third

    # Empirical-Bayes shrunk regime rates
    scored_shrunk: float
    conceded_shrunk: float
    total_cv: float

    # Non-standard behavioral state indices
    lock_index: float           # 0..1: 1H cageyness + holding leads (1-0 / Under lock teams)
    late_collapse_index: float  # Ratio of late-period concessions vs early baseline (>=1.35 => thin bench!)
    blank_rate: float           # Frequency of failing to score (Soccer) or scoring <=1 (Hockey) in this regime
    over15_scored_rate: float   # Frequency of scoring >=2 goals in this regime
    under_regime_rate: float    # Frequency of staying Under standard league total in this regime
    win_or_draw_rate: float     # 1X / DNB stability in this regime
    win_reg_rate: float         # Regulation win rate in this regime
    corners_for_shrunk: float
    corners_against_shrunk: float
    hot_shooting_z: float       # > +1.25 indicates unsustainable recent scoring outlier (mean-reversion cue!)
    first_half_goal_share: float = 0.45
    first_half_conceded_share: float = 0.45
    led_or_won_early_rate: float = 0.50
    two_up_or_won_rate: float = 0.40
    cards_for_shrunk: float = 2.10
    cards_against_shrunk: float = 2.10
    team_over15_cards_rate: float = 0.58
    team_over25_cards_rate: float = 0.34
    q1_scored_shrunk: float = 20.0
    q1_conceded_shrunk: float = 20.0
    h1_scored_shrunk: float = 40.0
    h1_conceded_shrunk: float = 40.0


def build_league_priors(sport: str, matches: list[MatchRecord]) -> LeaguePriors:
    if not matches:
        defaults = {
            "soccer": (1.45, 1.15, 2.60, 1.65, 1.75, 0.58, 5.4, 4.3),
            "hockey": (3.15, 2.85, 6.00, 2.35, 2.55, 0.42, 0.0, 0.0),
            "basketball": (78.0, 74.5, 152.5, 16.5, 12.5, 0.11, 0.0, 0.0),
            "handball": (29.5, 27.5, 57.0, 6.8, 5.2, 0.12, 0.0, 0.0),
            "volleyball": (1.95, 1.75, 3.70, 0.78, 2.25, 0.21, 0.0, 0.0),
            "tennis": (1.15, 1.15, 2.30, 0.48, 1.70, 0.22, 0.0, 0.0),
        }.get(sport, (1.45, 1.15, 2.60, 1.65, 1.75, 0.58, 0.0, 0.0))
        return LeaguePriors(sport, 0, *defaults)

    hs = [float(m.home_score or 0) for m in matches]
    as_ = [float(m.away_score or 0) for m in matches]
    tots = [h + a for h, a in zip(hs, as_)]
    margins = [h - a for h, a in zip(hs, as_)]

    h_avg = statistics.mean(hs)
    a_avg = statistics.mean(as_)
    t_avg = statistics.mean(tots)
    t_std = statistics.pstdev(tots) if len(tots) > 2 else max(1.5, t_avg * 0.25)
    m_std = statistics.pstdev(margins) if len(margins) > 2 else max(1.5, t_avg * 0.20)

    # Team CVs across the league
    by_team: dict[str, list[float]] = {}
    for m in matches:
        tot = float((m.home_score or 0) + (m.away_score or 0))
        by_team.setdefault(m.home_canonical, []).append(tot)
        by_team.setdefault(m.away_canonical, []).append(tot)
    cvs = [coefficient_of_variation(v) for v in by_team.values() if len(v) >= 4]
    med_cv = statistics.median(cvs) if cvs else (0.58 if sport == "soccer" else 0.35)

    hc_vals = [float(m.home_corners) for m in matches if m.home_corners is not None]
    ac_vals = [float(m.away_corners) for m in matches if m.away_corners is not None]
    hc_avg = statistics.mean(hc_vals) if hc_vals else 5.3
    ac_avg = statistics.mean(ac_vals) if ac_vals else 4.3

    hcard_vals = [float(m.home_cards) for m in matches if getattr(m, "home_cards", None) is not None]
    acard_vals = [float(m.away_cards) for m in matches if getattr(m, "away_cards", None) is not None]
    hcard_avg = statistics.mean(hcard_vals) if hcard_vals else 2.05
    acard_avg = statistics.mean(acard_vals) if acard_vals else 2.30

    q1_pairs = [(float(m.home_q1), float(m.away_q1)) for m in matches if getattr(m, "home_q1", None) is not None and getattr(m, "away_q1", None) is not None]
    h1_pairs = [(float(m.home_p1), float(m.away_p1)) for m in matches if m.home_p1 is not None and m.away_p1 is not None]

    q1_h = statistics.mean(x[0] for x in q1_pairs) if q1_pairs else (h_avg * 0.252)
    q1_a = statistics.mean(x[1] for x in q1_pairs) if q1_pairs else (a_avg * 0.252)
    q1_t_std = statistics.pstdev(x[0] + x[1] for x in q1_pairs) if len(q1_pairs) > 4 else max(5.5, t_std * 0.48)
    q1_m_std = statistics.pstdev(x[0] - x[1] for x in q1_pairs) if len(q1_pairs) > 4 else max(4.5, m_std * 0.48)

    h1_h = statistics.mean(x[0] for x in h1_pairs) if h1_pairs else (h_avg * 0.502)
    h1_a = statistics.mean(x[1] for x in h1_pairs) if h1_pairs else (a_avg * 0.502)
    h1_t_std = statistics.pstdev(x[0] + x[1] for x in h1_pairs) if len(h1_pairs) > 4 else max(8.5, t_std * 0.68)
    h1_m_std = statistics.pstdev(x[0] - x[1] for x in h1_pairs) if len(h1_pairs) > 4 else max(6.5, m_std * 0.68)

    std_floor = 0.35 if sport in ("tennis", "volleyball") else 1.2
    return LeaguePriors(
        sport=sport,
        total_games=len(matches),
        home_scored_avg=h_avg,
        away_scored_avg=a_avg,
        total_avg=t_avg,
        total_std=max(std_floor, t_std),
        margin_std=max(std_floor, m_std),
        median_team_cv=med_cv,
        home_corners_avg=hc_avg,
        away_corners_avg=ac_avg,
        home_cards_avg=hcard_avg,
        away_cards_avg=acard_avg,
        q1_home_avg=q1_h,
        q1_away_avg=q1_a,
        q1_total_std=max(4.5, q1_t_std),
        q1_margin_std=max(4.0, q1_m_std),
        h1_home_avg=h1_h,
        h1_away_avg=h1_a,
        h1_total_std=max(7.5, h1_t_std),
        h1_margin_std=max(5.5, h1_m_std),
    )


def compute_team_tiers(matches: list[MatchRecord]) -> dict[str, tuple[float, int]]:
    """Rank teams into Top-Third (1), Mid-Third (2), Bottom-Third (3) by per-game differential."""
    diffs: dict[str, list[float]] = {}
    for m in matches:
        if m.home_score is None or m.away_score is None:
            continue
        d = float(m.home_score - m.away_score)
        diffs.setdefault(m.home_canonical, []).append(d)
        diffs.setdefault(m.away_canonical, []).append(-d)

    avg_diffs = [(team, sum(vals) / len(vals)) for team, vals in diffs.items() if len(vals) >= 3]
    avg_diffs.sort(key=lambda x: x[1], reverse=True)
    n = max(1, len(avg_diffs))
    out: dict[str, tuple[float, int]] = {}
    for idx, (team, gd) in enumerate(avg_diffs):
        frac = idx / n
        tier = 1 if frac < 0.34 else (2 if frac < 0.67 else 3)
        out[team] = (gd, tier)
    return out


def _infer_tennis_surface(venue_name: str | None) -> str | None:
    if not venue_name:
        return None
    v = venue_name.lower()
    if any(k in v for k in (
        "clay", "roland garros", "french open", "madrid", "rome", "monte carlo", "barcelona",
        "buenos aires", "rio", "munich", "stuttgart", "hamburg", "bastad", "gstaad", "kitzbuhel",
        "umag", "bucharest", "marrakech", "houston", "charleston", "strasbourg", "rabat", "geneva",
        "lyon", "estoril", "cordoba", "santiago", "palermo", "lausanne",
    )):
        return "clay"
    if any(k in v for k in (
        "grass", "wimbledon", "halle", "queen", "eastbourne", "mallorca", "hertogenbosch",
        "berlin", "bad homburg", "nottingham", "birmingham", "newport",
    )):
        return "grass"
    if any(k in v for k in (
        "hard", "australian open", "us open", "indian wells", "miami", "cincinnati", "toronto",
        "montreal", "shanghai", "beijing", "tokyo", "vienna", "basel", "paris", "dubai", "doha",
        "rotterdam", "dallas", "delray", "acapulco", "brisbane", "adelaide", "auckland", "metz",
        "stockholm", "antwerp", "wuhan", "seoul", "osaka", "ningbo", "guangzhou", "hong kong",
        "washington", "winston", "san diego", "monterrey", "merida", "abu dhabi", "linz", "cluj",
    )):
        return "hard"
    return None


def profile_team_in_regime(
    team_canonical: str,
    is_home_regime: bool,
    priors: LeaguePriors,
    matches: list[MatchRecord],
    team_tiers: dict[str, tuple[float, int]],
    shrinkage_k: float = 4.0,
    target_venue: str | None = None,
) -> TeamRegimeProfile:
    all_team_matches = [
        m for m in matches
        if (m.home_canonical == team_canonical or m.away_canonical == team_canonical)
        and m.home_score is not None and m.away_score is not None
    ]
    if priors.sport == "tennis":
        # Tennis is neutral-court: NEVER split by home/away! Filter by Surface Regime when >= 5 surface matches exist.
        surf = _infer_tennis_surface(target_venue)
        if surf:
            surf_matches = [m for m in all_team_matches if (m.venue_name or "").lower().startswith(surf)]
            regime_matches = surf_matches if len(surf_matches) >= 5 else all_team_matches
        else:
            regime_matches = all_team_matches
    else:
        regime_matches = [
            m for m in all_team_matches
            if (m.home_canonical == team_canonical if is_home_regime else m.away_canonical == team_canonical)
        ]

    gd, tier = team_tiers.get(team_canonical, (0.0, 2))
    if priors.sport == "tennis":
        prior_for = (priors.home_scored_avg + priors.away_scored_avg) / 2.0
        prior_against = prior_for
    else:
        prior_for = priors.home_scored_avg if is_home_regime else priors.away_scored_avg
        prior_against = priors.away_scored_avg if is_home_regime else priors.home_scored_avg

    # Use strictly regime-split games if >=4 exist, else blend with all_team_matches
    sample = regime_matches if len(regime_matches) >= 4 else all_team_matches
    n_reg = len(sample)

    scored_list: list[float] = []
    conceded_list: list[float] = []
    totals_list: list[float] = []
    early_conceded: list[float] = []
    late_conceded: list[float] = []
    lock_hits = 0
    lock_eligible = 0
    blanks = 0
    over15_hits = 0
    under_hits = 0
    win_or_draw_hits = 0
    win_reg_hits = 0
    led_or_won_hits = 0
    two_up_or_won_hits = 0
    p1_goals_for_sum = 0.0
    p1_p2_goals_for_sum = 0.0
    p1_goals_ag_sum = 0.0
    p1_p2_goals_ag_sum = 0.0
    corners_for: list[float] = []
    corners_against: list[float] = []
    cards_for: list[float] = []
    cards_against: list[float] = []
    cards_o15_hits = 0
    cards_o25_hits = 0
    q1_for: list[float] = []
    q1_ag: list[float] = []
    h1_for: list[float] = []
    h1_ag: list[float] = []

    std_under_line = 2.5 if priors.sport == "soccer" else (5.5 if priors.sport == "hockey" else priors.total_avg)

    for m in sample:
        as_home = (m.home_canonical == team_canonical)
        gf = float(m.home_score if as_home else m.away_score)  # type: ignore[arg-type]
        ga = float(m.away_score if as_home else m.home_score)  # type: ignore[arg-type]
        scored_list.append(gf)
        conceded_list.append(ga)
        totals_list.append(gf + ga)

        if priors.sport == "soccer":
            if gf == 0:
                blanks += 1
            if gf >= 2:
                over15_hits += 1
            if (gf + ga) < 2.5:
                under_hits += 1
            if gf >= ga:
                win_or_draw_hits += 1
            if gf > ga:
                win_reg_hits += 1
        elif priors.sport == "hockey":
            if gf <= 1:
                blanks += 1
            if gf >= 3:
                over15_hits += 1
            if (gf + ga) < 5.5:
                under_hits += 1
            if gf > ga:
                win_or_draw_hits += 1
                if not m.went_overtime:
                    win_reg_hits += 1
        elif priors.sport == "handball":
            if (gf + ga) < std_under_line:
                under_hits += 1
            if gf >= ga:
                win_or_draw_hits += 1
            if gf > ga:
                win_reg_hits += 1
        elif priors.sport == "volleyball":
            if (gf + ga) <= 3:
                under_hits += 1
            if gf >= 2:
                win_or_draw_hits += 1  # Won >= 2 sets (+1.5 sets cover!)
            if gf > ga:
                win_reg_hits += 1
                if ga <= 1:
                    over15_hits += 1   # Won 3-0 or 3-1 (-1.5 sets cover!)
            if gf == 0:
                blanks += 1
        elif priors.sport == "tennis":
            if (gf + ga) <= 2:
                under_hits += 1
            if gf >= 1:
                win_or_draw_hits += 1  # Won >= 1 set (+1.5 sets cover!)
            if gf > ga:
                win_reg_hits += 1
                if ga == 0:
                    over15_hits += 1   # Straight-sets win (-1.5 sets cover!)
            if gf == 0:
                blanks += 1
        else:  # Basketball
            if (gf + ga) < std_under_line:
                under_hits += 1
            if gf > ga:
                win_or_draw_hits += 1
                win_reg_hits += 1

        # Period-split behavioral indices (Lock Index & Late Collapse Index)
        p1_f = m.home_p1 if as_home else m.away_p1
        p1_a = m.away_p1 if as_home else m.home_p1
        p2_a = m.away_p2 if as_home else m.home_p2
        p3_a = m.away_p3 if as_home else m.home_p3

        if p1_f is not None and p1_a is not None:
            lock_eligible += 1
            early_conceded.append(float(p1_a))
            p1_goals_for_sum += float(p1_f)
            p1_p2_goals_for_sum += gf
            p1_goals_ag_sum += float(p1_a)
            p1_p2_goals_ag_sum += ga
            if priors.sport == "soccer":
                if (p1_f + p1_a) <= 1 and (gf + ga) <= 2:
                    lock_hits += 1
                max_lead_rec = (m.max_home_lead if as_home else m.max_away_lead) or 0
                if p1_f > p1_a or gf > ga or max_lead_rec >= 1:
                    led_or_won_hits += 1
                if (p1_f - p1_a) >= 2 or gf > ga or max_lead_rec >= 2:
                    two_up_or_won_hits += 1
                if p2_a is not None:
                    late_conceded.append(float(p2_a))
            elif priors.sport == "hockey":
                if (p1_f + p1_a) <= 1 and (gf + ga) <= 5:
                    lock_hits += 1
                if p3_a is not None:
                    late_conceded.append(float(p3_a))
                elif p2_a is not None:
                    late_conceded.append(float(p2_a))
            else:  # Basketball
                if (p1_f + p1_a) < (priors.total_avg * 0.485):
                    lock_hits += 1
                if p2_a is not None:
                    late_conceded.append(float(p2_a))

        cf = m.home_corners if as_home else m.away_corners
        ca = m.away_corners if as_home else m.home_corners
        if cf is not None and ca is not None:
            corners_for.append(float(cf))
            corners_against.append(float(ca))

        cdf = getattr(m, "home_cards", None) if as_home else getattr(m, "away_cards", None)
        cda = getattr(m, "away_cards", None) if as_home else getattr(m, "home_cards", None)
        if cdf is not None and cda is not None:
            cards_for.append(float(cdf))
            cards_against.append(float(cda))
            if cdf >= 2:
                cards_o15_hits += 1
            if cdf >= 3:
                cards_o25_hits += 1

        q1f = getattr(m, "home_q1", None) if as_home else getattr(m, "away_q1", None)
        q1a = getattr(m, "away_q1", None) if as_home else getattr(m, "home_q1", None)
        if q1f is not None and q1a is not None:
            q1_for.append(float(q1f))
            q1_ag.append(float(q1a))

        if p1_f is not None and p1_a is not None:
            h1_for.append(float(p1_f))
            h1_ag.append(float(p1_a))

    raw_for = statistics.mean(scored_list) if scored_list else prior_for
    raw_against = statistics.mean(conceded_list) if conceded_list else prior_against

    shrunk_for = bayes_shrink(raw_for, n_reg, prior_for, shrinkage_k)
    shrunk_against = bayes_shrink(raw_against, n_reg, prior_against, shrinkage_k)
    cv = coefficient_of_variation(totals_list) if totals_list else priors.median_team_cv

    lock_idx = (lock_hits / lock_eligible) if lock_eligible >= 3 else (under_hits / max(1, n_reg))
    if early_conceded and late_conceded and sum(early_conceded) > 0:
        # Normalize against typical league period weighting
        lci = (statistics.mean(late_conceded) + 0.15) / (statistics.mean(early_conceded) + 0.15)
    else:
        lci = 1.0

    # Unsustainable recent 2-game hot shooting outlier detector
    hot_z = 0.0
    if len(all_team_matches) >= 5:
        last2 = all_team_matches[-2:]
        recent_for = statistics.mean(
            float(m.home_score if m.home_canonical == team_canonical else m.away_score)  # type: ignore[arg-type]
            for m in last2
        )
        team_std = max(1.0, priors.total_std * 0.55)
        hot_z = (recent_for - shrunk_for) / team_std

    prior_cf = priors.home_corners_avg if is_home_regime else priors.away_corners_avg
    prior_ca = priors.away_corners_avg if is_home_regime else priors.home_corners_avg

    return TeamRegimeProfile(
        team_canonical=team_canonical,
        total_games=len(all_team_matches),
        regime_games=len(regime_matches),
        strength_diff_per_game=round(gd, 3),
        tier_rank=tier,
        scored_shrunk=shrunk_for,
        conceded_shrunk=shrunk_against,
        total_cv=cv,
        lock_index=round(lock_idx, 3),
        late_collapse_index=round(lci, 3),
        blank_rate=round(blanks / max(1, n_reg), 3),
        over15_scored_rate=round(over15_hits / max(1, n_reg), 3),
        under_regime_rate=round(under_hits / max(1, n_reg), 3),
        win_or_draw_rate=round(win_or_draw_hits / max(1, n_reg), 3),
        win_reg_rate=round(win_reg_hits / max(1, n_reg), 3),
        corners_for_shrunk=bayes_shrink(
            statistics.mean(corners_for) if corners_for else prior_cf,
            len(corners_for),
            prior_cf,
            shrinkage_k,
        ),
        corners_against_shrunk=bayes_shrink(
            statistics.mean(corners_against) if corners_against else prior_ca,
            len(corners_against),
            prior_ca,
            shrinkage_k,
        ),
        hot_shooting_z=round(hot_z, 2),
        first_half_goal_share=round(
            (p1_goals_for_sum + 1.8) / (p1_p2_goals_for_sum + 4.0), 3
        ),
        first_half_conceded_share=round(
            (p1_goals_ag_sum + 1.8) / (p1_p2_goals_ag_sum + 4.0), 3
        ),
        led_or_won_early_rate=round(
            (led_or_won_hits / lock_eligible) if lock_eligible >= 3 else (win_reg_hits / max(1, n_reg) + 0.14),
            3,
        ),
        two_up_or_won_rate=round(
            (two_up_or_won_hits / lock_eligible) if lock_eligible >= 3 else (win_reg_hits / max(1, n_reg) + 0.03),
            3,
        ),
        cards_for_shrunk=bayes_shrink(
            statistics.mean(cards_for) if cards_for else (priors.home_cards_avg if is_home_regime else priors.away_cards_avg),
            len(cards_for),
            priors.home_cards_avg if is_home_regime else priors.away_cards_avg,
            shrinkage_k,
        ),
        cards_against_shrunk=bayes_shrink(
            statistics.mean(cards_against) if cards_against else (priors.away_cards_avg if is_home_regime else priors.home_cards_avg),
            len(cards_against),
            priors.away_cards_avg if is_home_regime else priors.home_cards_avg,
            shrinkage_k,
        ),
        team_over15_cards_rate=round((cards_o15_hits / len(cards_for)) if len(cards_for) >= 4 else 0.58, 3),
        team_over25_cards_rate=round((cards_o25_hits / len(cards_for)) if len(cards_for) >= 4 else 0.34, 3),
        q1_scored_shrunk=bayes_shrink(
            statistics.mean(q1_for) if q1_for else (priors.q1_home_avg if is_home_regime else priors.q1_away_avg),
            len(q1_for),
            priors.q1_home_avg if is_home_regime else priors.q1_away_avg,
            shrinkage_k,
        ),
        q1_conceded_shrunk=bayes_shrink(
            statistics.mean(q1_ag) if q1_ag else (priors.q1_away_avg if is_home_regime else priors.q1_home_avg),
            len(q1_ag),
            priors.q1_away_avg if is_home_regime else priors.q1_home_avg,
            shrinkage_k,
        ),
        h1_scored_shrunk=bayes_shrink(
            statistics.mean(h1_for) if h1_for else (priors.h1_home_avg if is_home_regime else priors.h1_away_avg),
            len(h1_for),
            priors.h1_home_avg if is_home_regime else priors.h1_away_avg,
            shrinkage_k,
        ),
        h1_conceded_shrunk=bayes_shrink(
            statistics.mean(h1_ag) if h1_ag else (priors.h1_away_avg if is_home_regime else priors.h1_home_avg),
            len(h1_ag),
            priors.h1_away_avg if is_home_regime else priors.h1_home_avg,
            shrinkage_k,
        ),
    )
