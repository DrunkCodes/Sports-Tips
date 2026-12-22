from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import nbinom, norm, poisson

from src.engine.context_nuances import (
    KnockoutContext,
    RecentProcessProfile,
    TeamStanding,
)
from src.engine.league_intelligence import LeagueDNA, SeasonPhaseContext
from src.engine.logistics import TeamLogistics
from src.engine.regimes import LeaguePriors, TeamRegimeProfile


def _negbinom_pmf_grid(mu: float, dispersion_alpha: float, max_k: int) -> np.ndarray:
    """
    Overdispersed Negative Binomial PMF with mean `mu` and variance `mu + alpha * mu^2`.
    Falls back to Poisson as alpha -> 0.
    """
    mu = max(0.15, mu)
    ks = np.arange(0, max_k + 1)
    if dispersion_alpha <= 0.01:
        pmf = poisson.pmf(ks, mu)
    else:
        r = 1.0 / dispersion_alpha
        p = r / (r + mu)
        pmf = nbinom.pmf(ks, r, p)
    total = pmf.sum()
    return pmf / total if total > 0 else pmf


def _apply_dixon_coles_rho(matrix: np.ndarray, lam_h: float, lam_a: float, rho: float) -> np.ndarray:
    """Low-score correlation adjustment on (0,0), (1,0), (0,1), (1,1) for cagey/lock soccer matches."""
    m = matrix.copy()
    m[0, 0] *= max(0.2, 1.0 - lam_h * lam_a * rho)
    m[1, 0] *= max(0.2, 1.0 + lam_a * rho)
    m[0, 1] *= max(0.2, 1.0 + lam_h * rho)
    m[1, 1] *= max(0.2, 1.0 - rho)
    s = m.sum()
    return m / s if s > 0 else m


def simulate_early_payout_markov(
    lam_h1: float,
    lam_a1: float,
    lam_h2: float,
    lam_a2: float,
) -> dict[str, float]:
    """
    Two-Half (45m + 45m) Absorbing Discrete-Time Markov Chain for SportyBet `1UP` & `2UP`.
    Captures the exact pricing loophole where fast-starting 1st-Half teams that tire out in
    the 2nd Half cash `1UP` (or `2UP`) BEFORE their late-game defensive decay happens.
    """
    max_diff = 9
    n_states = 2 * max_diff + 1  # index d + max_diff represents goal diff d = Home - Away
    zero_idx = max_diff

    def run_absorbing(target_lead: int, for_home: bool, also_count_ft_win: bool) -> float:
        state = np.zeros(n_states, dtype=float)
        state[zero_idx] = 1.0
        absorbed_win = 0.0

        for minute in range(1, 91):
            ph = min(0.18, max(0.0005, (lam_h1 if minute <= 45 else lam_h2) / 45.0))
            pa = min(0.18, max(0.0005, (lam_a1 if minute <= 45 else lam_a2) / 45.0))
            p_none = max(0.0, 1.0 - ph - pa)

            nxt = state * p_none
            # Home goal shifts diff +1; Away goal shifts diff -1
            nxt[1:] += state[:-1] * ph
            nxt[0] += state[0] * pa
            nxt[:-1] += state[1:] * pa
            nxt[-1] += state[-1] * ph

            if for_home:
                hit_idx = zero_idx + target_lead
                absorbed_win += float(nxt[hit_idx:].sum())
                nxt[hit_idx:] = 0.0
            else:
                hit_idx = zero_idx - target_lead
                absorbed_win += float(nxt[: hit_idx + 1].sum())
                nxt[: hit_idx + 1] = 0.0

            state = nxt

        if also_count_ft_win:
            # For 2UP: any path that didn't reach +2 early STILL wins if full-time margin >= +1 (e.g. 1-0, 2-1)!
            if for_home:
                absorbed_win += float(state[zero_idx + 1 :].sum())
            else:
                absorbed_win += float(state[:zero_idx].sum())

        return min(0.98, max(0.01, absorbed_win))

    return {
        "p_home_1up": run_absorbing(target_lead=1, for_home=True, also_count_ft_win=False),
        "p_away_1up": run_absorbing(target_lead=1, for_home=False, also_count_ft_win=False),
        "p_home_2up": run_absorbing(target_lead=2, for_home=True, also_count_ft_win=True),
        "p_away_2up": run_absorbing(target_lead=2, for_home=False, also_count_ft_win=True),
    }


def simulate_soccer_probabilities(
    priors: LeaguePriors,
    home_prof: TeamRegimeProfile,
    away_prof: TeamRegimeProfile,
    home_log: TeamLogistics,
    away_log: TeamLogistics,
    home_st: TeamStanding | None = None,
    away_st: TeamStanding | None = None,
    home_proc: RecentProcessProfile | None = None,
    away_proc: RecentProcessProfile | None = None,
    ko_ctx: KnockoutContext | None = None,
    league_dna: LeagueDNA | None = None,
    season_ctx: SeasonPhaseContext | None = None,
) -> dict[str, Any]:
    base_h = max(0.3, priors.home_scored_avg)
    base_a = max(0.3, priors.away_scored_avg)

    lam_h = (home_prof.scored_shrunk * away_prof.conceded_shrunk) / base_h
    lam_a = (away_prof.scored_shrunk * home_prof.conceded_shrunk) / base_a

    # League DNA structural multipliers (home-field bias & league tempo)
    if league_dna is not None:
        h_adv = max(0.90, min(1.12, league_dna.home_advantage_mult))
        tempo = max(0.90, min(1.12, league_dna.tempo_mult))
        lam_h *= h_adv * tempo
        lam_a *= (2.0 - h_adv) * tempo

    fat_scale = season_ctx.fatigue_scale if season_ctx else (league_dna.fatigue_sensitivity_mult if league_dna else 1.0)
    urg_scale = season_ctx.urgency_scale if season_ctx else (league_dna.standings_urgency_mult if league_dna else 1.0)

    # 1. Logistics & Thin-Squad Late Collapse adjustments
    fatigue_delta = (away_log.fatigue_index - home_log.fatigue_index) * fat_scale
    if fatigue_delta > 0.10:
        collapse_mult = 1.0 + min(0.18, fatigue_delta * 0.25 + max(0.0, away_prof.late_collapse_index - 1.2) * 0.10)
        lam_h *= collapse_mult
        lam_a *= max(0.82, 1.0 - fatigue_delta * 0.20)
    elif fatigue_delta < -0.10:
        lam_a *= 1.0 + min(0.15, abs(fatigue_delta) * 0.22)
        lam_h *= max(0.85, 1.0 - abs(fatigue_delta) * 0.18)

    # 2. Underlying Shot/Territory Dominance, Opponent-Adjusted Form & Mirage Regression
    if home_proc and away_proc:
        proc_gap = home_proc.process_dominance - away_proc.process_dominance
        form_gap = home_proc.opp_adj_form - away_proc.opp_adj_form
        # Reward real shot/process dominance; penalize teams getting outshot every week
        lam_h *= max(0.80, min(1.22, 1.0 + proc_gap * 0.14 + form_gap * 0.08))
        lam_a *= max(0.80, min(1.22, 1.0 - proc_gap * 0.12 - form_gap * 0.08))

        # Penalize mirage streaks (winning/drawing while getting battered 6-18 on shots)
        if home_proc.mirage_score >= 0.30:
            lam_h *= max(0.84, 1.0 - home_proc.mirage_score * 0.15)
            lam_a *= 1.0 + home_proc.mirage_score * 0.08
        if away_proc.mirage_score >= 0.30:
            lam_a *= max(0.84, 1.0 - away_proc.mirage_score * 0.15)
            lam_h *= 1.0 + away_proc.mirage_score * 0.08

        # Last-match siege exhaustion & emotional upset letdown tax
        if home_proc.last_match_tax > 0:
            lam_h *= max(0.86, 1.0 - home_proc.last_match_tax * 0.22)
            lam_a *= 1.0 + home_proc.last_match_tax * 0.12
        if away_proc.last_match_tax > 0:
            lam_a *= max(0.86, 1.0 - away_proc.last_match_tax * 0.22)
            lam_h *= 1.0 + away_proc.last_match_tax * 0.12

    # 3. Table Psychology & Playoff/Survival Motivation Asymmetry (scaled by League DNA & Season Phase)
    if home_st and away_st:
        mot_gap = (home_st.motivation_score - away_st.motivation_score) * urg_scale
        if abs(mot_gap) >= 0.35:
            lam_h *= max(0.86, min(1.15, 1.0 + mot_gap * 0.08))
            lam_a *= max(0.86, min(1.15, 1.0 - mot_gap * 0.08))

    # 4. Mutual Lock & Knockout Caution Dampening
    joint_lock = (home_prof.lock_index + away_prof.lock_index) / 2.0
    if joint_lock >= 0.58:
        damp = max(0.86, 1.0 - (joint_lock - 0.52) * 0.28)
        lam_h *= damp
        lam_a *= damp

    if ko_ctx and ko_ctx.is_knockout and not ko_ctx.must_chase_deficit:
        lam_h *= 0.93
        lam_a *= 0.93

    lam_h = max(0.25, min(3.8, lam_h))
    lam_a = max(0.20, min(3.4, lam_a))

    pmf_h = _negbinom_pmf_grid(lam_h, dispersion_alpha=0.08, max_k=10)
    pmf_a = _negbinom_pmf_grid(lam_a, dispersion_alpha=0.08, max_k=10)
    grid = np.outer(pmf_h, pmf_a)

    rho = -0.12 if (joint_lock >= 0.52 or (ko_ctx and ko_ctx.is_knockout)) else -0.05
    grid = _apply_dixon_coles_rho(grid, lam_h, lam_a, rho)

    idx_h, idx_a = np.indices(grid.shape)
    p_home_win = float(grid[idx_h > idx_a].sum())
    p_draw = float(grid[idx_h == idx_a].sum())
    p_away_win = float(grid[idx_h < idx_a].sum())

    p_home_dnb = p_home_win / max(0.05, (1.0 - p_draw))
    p_away_dnb = p_away_win / max(0.05, (1.0 - p_draw))
    p_1x = p_home_win + p_draw
    p_home_o15 = float(grid[idx_h >= 2].sum())
    p_btts_no = float(grid[(idx_h == 0) | (idx_a == 0)].sum())
    p_zero_zero = float(grid[0, 0])

    # Split expected goals into Half 1 vs Half 2 using team front-loading & opponent early-conceding shares
    h_1h_share = max(0.28, min(0.66, 0.5 * (home_prof.first_half_goal_share + away_prof.first_half_conceded_share)))
    a_1h_share = max(0.28, min(0.66, 0.5 * (away_prof.first_half_goal_share + home_prof.first_half_conceded_share)))
    ep_probs = simulate_early_payout_markov(
        lam_h * h_1h_share,
        lam_a * a_1h_share,
        lam_h * (1.0 - h_1h_share),
        lam_a * (1.0 - a_1h_share),
    )

    def prob_total_under(line: float) -> float:
        return float(grid[(idx_h + idx_a) < line].sum())

    def prob_total_over(line: float) -> float:
        return float(grid[(idx_h + idx_a) > line].sum())

    def prob_home_spread(line: float) -> float:
        if abs(line % 0.5) == 0.25:
            p_low = prob_home_spread(line - 0.25)
            p_high = prob_home_spread(line + 0.25)
            return 0.5 * (p_low + p_high)
        adj = idx_h + line - idx_a
        wins = float(grid[adj > 0].sum())
        pushes = float(grid[adj == 0].sum())
        return wins / max(0.05, 1.0 - pushes)

    # Expected Corners (Home & Total) adjusted by shot/territory dominance
    exp_corners_home = (home_prof.corners_for_shrunk * away_prof.corners_against_shrunk) / max(2.5, priors.home_corners_avg)
    exp_corners_away = (away_prof.corners_for_shrunk * home_prof.corners_against_shrunk) / max(2.0, priors.away_corners_avg)
    if home_proc and away_proc:
        exp_corners_home *= max(0.85, min(1.18, 1.0 + home_proc.process_dominance * 0.14))
        exp_corners_away *= max(0.85, min(1.18, 1.0 + away_proc.process_dominance * 0.14))
    exp_corners_total = max(5.0, min(15.5, exp_corners_home + exp_corners_away))

    cor_tot_pmf = _negbinom_pmf_grid(exp_corners_total, dispersion_alpha=0.05, max_k=26)
    cor_idx = np.arange(len(cor_tot_pmf))

    def prob_home_corners_over(line: float) -> float:
        k_floor = int(math.floor(line))
        return float(1.0 - poisson.cdf(k_floor, max(1.5, exp_corners_home)))

    def prob_corners_total_over(line: float) -> float:
        return float(cor_tot_pmf[cor_idx > line].sum())

    def prob_corners_total_under(line: float) -> float:
        return float(cor_tot_pmf[cor_idx < line].sum())

    # Expected Bookings / Cards (Yellow=1, Red=2) adjusted by team discipline psychology, siege frustration, ref strictness & stakes
    exp_cards_h = (home_prof.cards_for_shrunk * away_prof.cards_against_shrunk) / max(1.0, priors.home_cards_avg)
    exp_cards_a = (away_prof.cards_for_shrunk * home_prof.cards_against_shrunk) / max(1.0, priors.away_cards_avg)
    if league_dna is not None:
        c_mult = max(0.88, min(1.14, league_dna.card_strictness_mult))
        exp_cards_h *= c_mult
        exp_cards_a *= c_mult
    if away_log.fatigue_index >= 0.30:
        exp_cards_a *= 1.09
    if home_log.fatigue_index >= 0.30:
        exp_cards_h *= 1.07
    if home_proc and away_proc:
        # Defensive-siege frustration: team chasing the ball all match commits tactical & frustration fouls!
        proc_diff = home_proc.process_dominance - away_proc.process_dominance
        if proc_diff >= 0.25:
            exp_cards_a *= 1.10
        elif proc_diff <= -0.25:
            exp_cards_h *= 1.09
    if home_st and away_st:
        high_z = {"TITLE_PROMO_CHASE", "PLAYOFF_BUBBLE_CHASE", "SURVIVAL_FIGHT"}
        low_z = {"DEAD_ZONE", "ELIMINATED_APATHY"}
        if home_st.urgency_zone in high_z:
            exp_cards_h *= 1.07
        if away_st.urgency_zone in high_z:
            exp_cards_a *= 1.07
        if home_st.urgency_zone in high_z and away_st.urgency_zone in high_z:
            exp_cards_h *= 1.05
            exp_cards_a *= 1.05
        elif home_st.urgency_zone in low_z and away_st.urgency_zone in low_z:
            exp_cards_h *= 0.90
            exp_cards_a *= 0.90
    if ko_ctx and ko_ctx.is_knockout:
        exp_cards_h *= 1.12
        exp_cards_a *= 1.12

    exp_cards_h = max(0.6, min(5.2, exp_cards_h))
    exp_cards_a = max(0.7, min(5.5, exp_cards_a))
    exp_cards_total = max(1.8, min(9.2, exp_cards_h + exp_cards_a))

    cards_pmf = _negbinom_pmf_grid(exp_cards_total, dispersion_alpha=0.09, max_k=18)
    cards_h_pmf = _negbinom_pmf_grid(exp_cards_h, dispersion_alpha=0.10, max_k=12)
    cards_a_pmf = _negbinom_pmf_grid(exp_cards_a, dispersion_alpha=0.10, max_k=12)
    cards_idx = np.arange(len(cards_pmf))
    team_c_idx = np.arange(len(cards_h_pmf))

    def prob_cards_over(line: float) -> float:
        return float(cards_pmf[cards_idx > line].sum())

    def prob_cards_under(line: float) -> float:
        return float(cards_pmf[cards_idx < line].sum())

    def prob_home_cards_over(line: float) -> float:
        return float(cards_h_pmf[team_c_idx > line].sum())

    def prob_away_cards_over(line: float) -> float:
        return float(cards_a_pmf[team_c_idx > line].sum())

    return {
        "lam_home": round(lam_h, 2),
        "lam_away": round(lam_a, 2),
        "exp_corners_home": round(exp_corners_home, 2),
        "exp_corners_total": round(exp_corners_total, 2),
        "exp_cards_total": round(exp_cards_total, 2),
        "p_home_1x2": p_home_win,
        "p_draw_1x2": p_draw,
        "p_away_1x2": p_away_win,
        "p_home_dnb": p_home_dnb,
        "p_away_dnb": p_away_dnb,
        "p_1x": p_1x,
        "p_home_o15": p_home_o15,
        "p_btts_no": p_btts_no,
        "p_zero_zero": p_zero_zero,
        "p_home_1up": ep_probs["p_home_1up"],
        "p_away_1up": ep_probs["p_away_1up"],
        "p_home_2up": ep_probs["p_home_2up"],
        "p_away_2up": ep_probs["p_away_2up"],
        "prob_total_under": prob_total_under,
        "prob_total_over": prob_total_over,
        "prob_home_spread": prob_home_spread,
        "prob_home_corners_over": prob_home_corners_over,
        "prob_corners_total_over": prob_corners_total_over,
        "prob_corners_total_under": prob_corners_total_under,
        "prob_cards_over": prob_cards_over,
        "prob_cards_under": prob_cards_under,
        "prob_home_cards_over": prob_home_cards_over,
        "prob_away_cards_over": prob_away_cards_over,
    }


def simulate_hockey_probabilities(
    priors: LeaguePriors,
    home_prof: TeamRegimeProfile,
    away_prof: TeamRegimeProfile,
    home_log: TeamLogistics,
    away_log: TeamLogistics,
    home_st: TeamStanding | None = None,
    away_st: TeamStanding | None = None,
    home_proc: RecentProcessProfile | None = None,
    away_proc: RecentProcessProfile | None = None,
    ko_ctx: KnockoutContext | None = None,
    league_dna: LeagueDNA | None = None,
    season_ctx: SeasonPhaseContext | None = None,
) -> dict[str, Any]:
    base_h = max(1.5, priors.home_scored_avg)
    base_a = max(1.5, priors.away_scored_avg)

    lam_h = (home_prof.scored_shrunk * away_prof.conceded_shrunk) / base_h
    lam_a = (away_prof.scored_shrunk * home_prof.conceded_shrunk) / base_a

    if league_dna is not None:
        h_adv = max(0.92, min(1.10, league_dna.home_advantage_mult))
        lam_h *= h_adv
        lam_a *= (2.0 - h_adv)

    fat_scale = season_ctx.fatigue_scale if season_ctx else (league_dna.fatigue_sensitivity_mult if league_dna else 1.0)
    urg_scale = season_ctx.urgency_scale if season_ctx else (league_dna.standings_urgency_mult if league_dna else 1.0)

    fatigue_delta = (away_log.fatigue_index - home_log.fatigue_index) * fat_scale
    if away_log.is_3_in_3_bus and not home_log.is_back_to_back:
        lam_h *= 1.16
        lam_a *= 0.87
    elif fatigue_delta > 0.12:
        lam_h *= 1.0 + min(0.14, fatigue_delta * 0.24)
        lam_a *= max(0.85, 1.0 - fatigue_delta * 0.18)

    if home_prof.tier_rank == 1 and away_prof.tier_rank == 3 and away_prof.late_collapse_index >= 1.25:
        lam_h *= 1.09

    # Opponent-adjusted process, OT/Goalie-theft mirage regression & last-game OT tax
    if home_proc and away_proc:
        proc_gap = home_proc.process_dominance - away_proc.process_dominance
        form_gap = home_proc.opp_adj_form - away_proc.opp_adj_form
        lam_h *= max(0.85, min(1.18, 1.0 + proc_gap * 0.11 + form_gap * 0.07))
        lam_a *= max(0.85, min(1.18, 1.0 - proc_gap * 0.10 - form_gap * 0.07))

        if home_proc.mirage_score >= 0.35:
            lam_h *= max(0.87, 1.0 - home_proc.mirage_score * 0.12)
        if away_proc.mirage_score >= 0.35:
            lam_a *= max(0.87, 1.0 - away_proc.mirage_score * 0.12)

        tax_gap = away_proc.last_match_tax - home_proc.last_match_tax
        if abs(tax_gap) >= 0.12:
            lam_h *= 1.0 + tax_gap * 0.14
            lam_a *= 1.0 - tax_gap * 0.14

    # Playoff / Pre-Playoff / Playdown urgency & "3rd-Period 1-Point Pact"
    bubble_pact = False
    if home_st and away_st:
        mot_gap = (home_st.motivation_score - away_st.motivation_score) * urg_scale
        if abs(mot_gap) >= 0.35:
            lam_h *= max(0.88, min(1.14, 1.0 + mot_gap * 0.07))
            lam_a *= max(0.88, min(1.14, 1.0 - mot_gap * 0.07))
        if home_st.urgency_zone == "PLAYOFF_BUBBLE_CHASE" and away_st.urgency_zone == "PLAYOFF_BUBBLE_CHASE":
            bubble_pact = True

    if bubble_pact or (ko_ctx and ko_ctx.is_knockout):
        lam_h *= 0.94
        lam_a *= 0.94

    lam_h = max(1.2, min(5.2, lam_h))
    lam_a = max(1.0, min(4.8, lam_a))

    pmf_h = _negbinom_pmf_grid(lam_h, dispersion_alpha=0.06, max_k=13)
    pmf_a = _negbinom_pmf_grid(lam_a, dispersion_alpha=0.06, max_k=13)
    grid = np.outer(pmf_h, pmf_a)

    idx_h, idx_a = np.indices(grid.shape)
    p_reg_home = float(grid[idx_h > idx_a].sum())
    p_reg_draw = float(grid[idx_h == idx_a].sum())
    p_reg_away = float(grid[idx_h < idx_a].sum())

    ot_home_share = 0.54 if fatigue_delta > 0.15 else 0.51
    p_ml_home = p_reg_home + p_reg_draw * ot_home_share
    p_ml_away = 1.0 - p_ml_home

    def prob_total_over(line: float) -> float:
        return float(grid[(idx_h + idx_a) > line].sum())

    def prob_total_under(line: float) -> float:
        return float(grid[(idx_h + idx_a) < line].sum())

    return {
        "lam_home": round(lam_h, 2),
        "lam_away": round(lam_a, 2),
        "p_home_1x2": p_reg_home,
        "p_draw_1x2": p_reg_draw,
        "p_away_1x2": p_reg_away,
        "p_home_dnb": p_ml_home,
        "p_away_dnb": p_ml_away,
        "prob_total_over": prob_total_over,
        "prob_total_under": prob_total_under,
    }


def simulate_basketball_probabilities(
    priors: LeaguePriors,
    home_prof: TeamRegimeProfile,
    away_prof: TeamRegimeProfile,
    home_log: TeamLogistics,
    away_log: TeamLogistics,
    home_st: TeamStanding | None = None,
    away_st: TeamStanding | None = None,
    home_proc: RecentProcessProfile | None = None,
    away_proc: RecentProcessProfile | None = None,
    ko_ctx: KnockoutContext | None = None,
    league_dna: LeagueDNA | None = None,
    season_ctx: SeasonPhaseContext | None = None,
) -> dict[str, Any]:
    base_mu_h = home_prof.scored_shrunk + (away_prof.conceded_shrunk - priors.home_scored_avg) * 0.55
    base_mu_a = away_prof.scored_shrunk + (home_prof.conceded_shrunk - priors.away_scored_avg) * 0.55
    if league_dna is not None:
        # League home-court intensity (e.g. ferocious EuroLeague arenas vs neutral NBA regular season)
        hc_shift = (league_dna.home_advantage_mult - 1.0) * 18.0
        base_mu_h += hc_shift * 0.5
        base_mu_a -= hc_shift * 0.5
    mu_h = base_mu_h
    mu_a = base_mu_a

    fat_scale = season_ctx.fatigue_scale if season_ctx else (league_dna.fatigue_sensitivity_mult if league_dna else 1.0)
    urg_scale = season_ctx.urgency_scale if season_ctx else (league_dna.standings_urgency_mult if league_dna else 1.0)

    if away_log.fatigue_index > 0.20:
        mu_a -= away_log.fatigue_index * 4.2 * min(1.25, fat_scale)
        mu_h += away_log.fatigue_index * 1.2 * min(1.25, fat_scale)
    if home_log.fatigue_index > 0.20:
        mu_h -= home_log.fatigue_index * 3.5 * min(1.25, fat_scale)
        mu_a += home_log.fatigue_index * 1.0 * min(1.25, fat_scale)

    if away_prof.hot_shooting_z >= 1.25:
        mu_a -= min(3.2, away_prof.hot_shooting_z * 1.35)
    if home_prof.hot_shooting_z >= 1.25:
        mu_h -= min(2.8, home_prof.hot_shooting_z * 1.15)

    # Pre-4Q process dominance, opponent-adjusted form, OT tax & Top-6/Play-In motivation
    if home_proc and away_proc:
        proc_gap = home_proc.process_dominance - away_proc.process_dominance
        form_gap = home_proc.opp_adj_form - away_proc.opp_adj_form
        shift = proc_gap * 1.8 + form_gap * 1.5
        mu_h += shift * 0.5
        mu_a -= shift * 0.5
        if home_proc.last_match_tax > 0:
            mu_h -= home_proc.last_match_tax * 3.5
        if away_proc.last_match_tax > 0:
            mu_a -= away_proc.last_match_tax * 3.5

    if home_st and away_st:
        mot_gap = (home_st.motivation_score - away_st.motivation_score) * urg_scale
        if abs(mot_gap) >= 0.35:
            mu_h += mot_gap * 1.4
            mu_a -= mot_gap * 1.0

    max_lock = max(home_prof.lock_index, away_prof.lock_index)
    if max_lock >= 0.62:
        drag = (max_lock - 0.55) * 8.5
        mu_h -= drag * 0.5
        mu_a -= drag * 0.5

    if ko_ctx and ko_ctx.is_knockout and not ko_ctx.must_chase_deficit:
        mu_h -= 1.8
        mu_a -= 1.8

    # Guardrail: prevent overlapping fatigue/process/motivation modifiers from over-stacking margin
    base_margin = base_mu_h - base_mu_a
    raw_margin_shift = (mu_h - mu_a) - base_margin
    if abs(raw_margin_shift) > 6.5:
        excess = raw_margin_shift - (6.5 if raw_margin_shift > 0 else -6.5)
        mu_h -= excess * 0.5
        mu_a += excess * 0.5

    exp_margin = mu_h - mu_a
    exp_total = mu_h + mu_a
    sig_margin = max(8.5, priors.margin_std * 0.92)
    sig_total = max(11.0, priors.total_std * 0.92)

    p_ml_home = float(1.0 - norm.cdf(0.0, loc=exp_margin, scale=sig_margin))
    p_ml_away = 1.0 - p_ml_home

    def prob_home_spread(line: float) -> float:
        return float(1.0 - norm.cdf(-line, loc=exp_margin, scale=sig_margin))

    def prob_total_under(line: float) -> float:
        return float(norm.cdf(line, loc=exp_total, scale=sig_total))

    def prob_total_over(line: float) -> float:
        return float(1.0 - norm.cdf(line, loc=exp_total, scale=sig_total))

    # 1st Quarter (Q1) & 1st Half (1H) Expectations (immune to 4th-quarter garbage time & final-minute foul parades!)
    q1_h = home_prof.q1_scored_shrunk + (away_prof.q1_conceded_shrunk - priors.q1_home_avg) * 0.50
    q1_a = away_prof.q1_scored_shrunk + (home_prof.q1_conceded_shrunk - priors.q1_away_avg) * 0.50
    h1_h = home_prof.h1_scored_shrunk + (away_prof.h1_conceded_shrunk - priors.h1_home_avg) * 0.52
    h1_a = away_prof.h1_scored_shrunk + (home_prof.h1_conceded_shrunk - priors.h1_away_avg) * 0.52

    if away_log.fatigue_index > 0.20:
        q1_a -= away_log.fatigue_index * 1.1
        h1_a -= away_log.fatigue_index * 2.5
        h1_h += away_log.fatigue_index * 0.8
    if max_lock >= 0.60:
        q1_drag = (max_lock - 0.54) * 2.4
        h1_drag = (max_lock - 0.54) * 4.6
        q1_h -= q1_drag * 0.5
        q1_a -= q1_drag * 0.5
        h1_h -= h1_drag * 0.5
        h1_a -= h1_drag * 0.5
    if away_prof.hot_shooting_z >= 1.25 or home_prof.hot_shooting_z >= 1.25:
        hot_max = max(away_prof.hot_shooting_z, home_prof.hot_shooting_z)
        q1_h -= min(1.0, hot_max * 0.35)
        q1_a -= min(1.0, hot_max * 0.35)
        h1_h -= min(1.8, hot_max * 0.65)
        h1_a -= min(1.8, hot_max * 0.65)

    exp_q1_tot, exp_q1_mar = (q1_h + q1_a), (q1_h - q1_a)
    exp_h1_tot, exp_h1_mar = (h1_h + h1_a), (h1_h - h1_a)
    sig_q1_tot = max(5.2, priors.q1_total_std * 0.94)
    sig_q1_mar = max(4.5, priors.q1_margin_std * 0.94)
    sig_h1_tot = max(7.8, priors.h1_total_std * 0.94)
    sig_h1_mar = max(6.0, priors.h1_margin_std * 0.94)

    return {
        "exp_home": round(mu_h, 1),
        "exp_away": round(mu_a, 1),
        "exp_margin": round(exp_margin, 1),
        "exp_total": round(exp_total, 1),
        "exp_q1_total": round(exp_q1_tot, 1),
        "exp_h1_total": round(exp_h1_tot, 1),
        "p_home_ml": p_ml_home,
        "p_away_ml": p_ml_away,
        "prob_home_spread": prob_home_spread,
        "prob_total_under": prob_total_under,
        "prob_total_over": prob_total_over,
        "prob_q1_total_under": lambda line: float(norm.cdf(line, loc=exp_q1_tot, scale=sig_q1_tot)),
        "prob_q1_total_over": lambda line: float(1.0 - norm.cdf(line, loc=exp_q1_tot, scale=sig_q1_tot)),
        "prob_q1_home_spread": lambda line: float(1.0 - norm.cdf(-line, loc=exp_q1_mar, scale=sig_q1_mar)),
        "prob_h1_total_under": lambda line: float(norm.cdf(line, loc=exp_h1_tot, scale=sig_h1_tot)),
        "prob_h1_total_over": lambda line: float(1.0 - norm.cdf(line, loc=exp_h1_tot, scale=sig_h1_tot)),
        "prob_h1_home_spread": lambda line: float(1.0 - norm.cdf(-line, loc=exp_h1_mar, scale=sig_h1_mar)),
    }
