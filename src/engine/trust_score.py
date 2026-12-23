from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from src.config import LeagueConfig
from src.db.models import MatchRecord, OddsSnapshot
from src.db.repository import Repository
from src.engine.context_nuances import (
    KnockoutContext,
    RecentProcessProfile,
    TeamStanding,
    analyze_recent_process,
    build_league_standings,
    detect_knockout_context,
)
from src.engine.entropy import consistency_pillar_score
from src.engine.league_intelligence import (
    LeagueDNA,
    SeasonPhaseContext,
    compute_season_phase,
    load_league_profiles,
)
from src.engine.logistics import TeamLogistics, compute_team_logistics
from src.engine.probability import (
    simulate_basketball_probabilities,
    simulate_handball_probabilities,
    simulate_hockey_probabilities,
    simulate_soccer_probabilities,
    simulate_tennis_probabilities,
    simulate_volleyball_probabilities,
)
from src.engine.regimes import (
    LeaguePriors,
    TeamRegimeProfile,
    build_league_priors,
    compute_team_tiers,
    profile_team_in_regime,
)

logger = logging.getLogger(__name__)

HIGH_URGENCY_ZONES = {"TITLE_PROMO_CHASE", "PLAYOFF_BUBBLE_CHASE", "SURVIVAL_FIGHT"}
LOW_URGENCY_ZONES = {"DEAD_ZONE", "ELIMINATED_APATHY"}
DERIVATIVE_MARKETS = {"corners_home", "corners_away", "corners_total", "cards_total", "cards_home", "cards_away"}
SINGLE_TEAM_MARKETS = {"team_total_home", "team_total_away", "corners_home", "corners_away", "cards_home", "cards_away"}
COMBINED_TOTAL_MARKETS = {"total", "corners_total", "cards_total"}


@dataclass
class CandidatePick:
    match: MatchRecord
    market_label: str
    market_code: str
    selection: str
    line: float
    odds_decimal: float
    min_playable_odds: float
    fair_prob: float
    market_prob: float
    ev_percent: float
    trust_score: int
    consistency_score: int
    catalyst_score: int
    value_score: int
    stake_units: float
    tier_label: str
    reasons: list[str]
    is_trap_flagged: bool = False
    eligible_for_double_only: bool = False
    is_sportybet_special: bool = False


def _value_pillar_points(ev_pct: float, prob_gap: float, max_pts: int = 30) -> int:
    if ev_pct < 3.0 or prob_gap <= 0.015:
        return 0
    pts = 7.0 + (ev_pct * 1.65) + (prob_gap * 45.0)
    return int(round(min(float(max_pts), max(0.0, pts))))


def _is_vetoed_by_psychology_or_process(
    archetype: str,
    home_st: TeamStanding | None,
    away_st: TeamStanding | None,
    home_proc: RecentProcessProfile,
    away_proc: RecentProcessProfile,
    ko_ctx: KnockoutContext,
) -> bool:
    """
    Hard guardrails preventing 'Colchester vs Fleetwood' style traps across all 3 sports:
      1. 2nd-Leg Aggregate Cushion Trap (leader by >=2 goals doesn't need to win/attack).
      2. Dead-Zone / Eliminated Host vs Higher-Ranked Playoff/Promotion/Survival Visitor.
      3. Mirage Host (winning while getting battered on shots/OT) vs Shot-Dominant Visitor.
      4. Fading Lower-Table Host vs Surging Higher-Table Visitor.
    """
    backing_home = archetype in ("home_attack", "home_control", "home_team_over", "corners_territory", "home_1up", "home_2up")
    backing_away = archetype in ("away_1up", "away_control", "away_team_over", "away_corners_territory")

    # 1. Knockout Two-Leg Aggregate Traps
    if backing_home and ko_ctx.second_leg_cushion_trap:
        return True
    if archetype == "lock_under" and ko_ctx.must_chase_deficit:
        return True

    if backing_away:
        if home_st and away_st:
            if (
                away_st.urgency_zone in LOW_URGENCY_ZONES
                and home_st.urgency_zone in HIGH_URGENCY_ZONES
                and home_st.rank < away_st.rank
            ):
                return True
        if away_proc.mirage_score >= 0.40 and home_proc.process_dominance > (away_proc.process_dominance + 0.15):
            return True

    if backing_home:
        # 2. Table Stakes & Playoff Hunger Veto
        if home_st and away_st:
            if (
                home_st.urgency_zone in LOW_URGENCY_ZONES
                and away_st.urgency_zone in HIGH_URGENCY_ZONES
                and away_st.rank < home_st.rank
            ):
                return True
            # Visitor higher in table + chasing playoffs/title + much hotter opponent-adjusted 5-game form
            if (
                away_st.rank < home_st.rank
                and away_st.urgency_zone in HIGH_URGENCY_ZONES
                and (away_proc.opp_adj_form - home_proc.opp_adj_form) >= 0.32
            ):
                return True

        # 3. Mirage Streak / Shot-Dominance Veto (e.g. Host outshot 6-18 & 6-15 vs Visitor +4.3 shot dominance)
        if home_proc.mirage_score >= 0.38 and away_proc.process_dominance > (home_proc.process_dominance + 0.12):
            return True
        if (away_proc.process_dominance - home_proc.process_dominance) >= 0.45:
            return True

        # 4. Severe Last-Match Siege / Upset-Letdown Tax against a superior opponent
        if home_proc.last_match_tax >= 0.30 and home_st and away_st and away_st.rank < home_st.rank:
            return True

    return False


def _catalyst_pillar_points(
    sport: str,
    archetype: str,
    home_prof: TeamRegimeProfile,
    away_prof: TeamRegimeProfile,
    home_log: TeamLogistics,
    away_log: TeamLogistics,
    home_st: TeamStanding | None,
    away_st: TeamStanding | None,
    home_proc: RecentProcessProfile,
    away_proc: RecentProcessProfile,
    ko_ctx: KnockoutContext,
    max_pts: int = 35,
) -> tuple[int, list[str]]:
    pts = 0.0
    notes: list[str] = []

    # 1. Rest, Bus Travel & Previous-Match Siege/OT Exhaustion
    rest_diff = home_log.rest_hours - away_log.rest_hours
    if away_log.is_3_in_3_bus and not home_log.is_back_to_back:
        pts += 22.0
        notes.append("Away team is playing their 3rd game in 3 days after heavy road travel")
    elif away_log.is_back_to_back and home_log.rest_hours >= 44:
        pts += 18.0
        notes.append("Well-rested home team vs tired visitors playing their 2nd game in 24 hours")
    elif rest_diff >= 36:
        pts += min(15.0, 6.0 + (rest_diff / 18.0))
        notes.append(f"Home team had {int(rest_diff // 24)}+ extra days of rest entering this match")

    if away_log.games_in_7d >= 3 and home_log.games_in_7d <= 2:
        pts += 8.0
        notes.append(f"Busy schedule: Away team is playing their {away_log.games_in_7d}th match in 7 days")

    if away_log.consecutive_away >= 3:
        pts += 5.0
        notes.append(f"Long road trip: Visitors are on their {away_log.consecutive_away}th straight away game")

    if away_proc.last_match_tax >= 0.18 and home_proc.last_match_tax == 0:
        pts += 5.5
        notes.append("Visitors are coming off an exhausting high-pressure match a few days ago")

    # 2. Archetype, Table Motivation & Opponent-Adjusted Process Dominance
    if archetype in ("home_attack", "home_control", "hockey_over"):
        # Positive Table Motivation Edge
        if home_st and away_st:
            mot_gap = home_st.motivation_score - away_st.motivation_score
            if home_st.urgency_zone in ("TITLE_PROMO_CHASE", "PLAYOFF_BUBBLE_CHASE") and mot_gap >= 0.35:
                pts += 8.5
                notes.append(
                    f"High motivation: #{home_st.rank} host is pushing hard for promotion/playoffs against #{away_st.rank}"
                )
            elif home_st.urgency_zone == "SURVIVAL_FIGHT" and away_st.urgency_zone in LOW_URGENCY_ZONES:
                pts += 7.0
                notes.append("Must-win urgency at home against a mid-table visitor with little at stake")
            elif mot_gap <= -0.40:
                pts -= 9.0  # Visitor is far hungrier in the table!

        # Opponent-Adjusted Process & Shot Dominance
        proc_gap = home_proc.process_dominance - away_proc.process_dominance
        form_gap = home_proc.opp_adj_form - away_proc.opp_adj_form
        if proc_gap >= 0.25 and form_gap >= 0.15:
            pts += 8.0
            notes.append("Home side is dominating shots and chances against strong recent opponents")
        elif proc_gap <= -0.20:
            pts -= 8.0  # Host is getting outplayed on shots!

        if away_prof.late_collapse_index >= 1.25:
            pts += 8.0
            notes.append("Visitors tend to tire out and concede heavily late in the game")
        if home_prof.win_or_draw_rate >= 0.74 and away_prof.win_reg_rate <= 0.28 and home_proc.mirage_score < 0.30:
            pts += 7.5
            notes.append(
                f"Strong home edge: Host avoids defeat in {home_prof.win_or_draw_rate:.0%} at home; visitors win just {away_prof.win_reg_rate:.0%} away"
            )
        if home_prof.tier_rank == 1 and away_prof.tier_rank == 3:
            pts += 7.5
            notes.append("Top-tier home side facing a struggling bottom-third opponent")
        elif home_prof.tier_rank < away_prof.tier_rank:
            pts += 4.5
        if sport in ("soccer", "hockey") and (home_prof.scored_shrunk - away_prof.scored_shrunk) >= 0.55:
            pts += 5.0
            notes.append(f"Home attack averages {home_prof.scored_shrunk:.1f} goals at home vs {away_prof.scored_shrunk:.1f} for visitors away")

        # Penalize host last-match letdown/siege tax
        if home_proc.last_match_tax >= 0.18:
            pts -= 6.5

    elif archetype == "lock_under":
        joint_lock = (home_prof.lock_index + away_prof.lock_index) / 2.0
        if joint_lock >= 0.52:
            pts += 14.0
            notes.append("Both teams play a tight, cautious style with very few early scores")
        if ko_ctx.is_knockout and not ko_ctx.must_chase_deficit:
            pts += 7.5
            notes.append("High-stakes knockout game where both sides play extra safe early on")
        elif (
            home_st and away_st
            and home_st.urgency_zone in HIGH_URGENCY_ZONES
            and away_st.urgency_zone in HIGH_URGENCY_ZONES
            and abs(home_st.rank - away_st.rank) <= 4
        ):
            pts += 6.5
            notes.append("Tight table clash between close rivals where neither side wants to risk losing")
        if sport == "soccer" and away_prof.blank_rate >= 0.38:
            pts += 8.0
            notes.append(f"Visitors struggle in attack, failing to score in {away_prof.blank_rate:.0%} of away games")
        if ((home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0) >= 0.62:
            pts += 6.5
            notes.append("Both sides consistently keep scores low in this home/away matchup")
        if sport == "basketball" and (home_prof.hot_shooting_z >= 1.20 or away_prof.hot_shooting_z >= 1.20):
            pts += 9.5
            notes.append("Recent unusually high scoring has pushed the line higher than normal pace")

    elif archetype == "corners_territory":
        if home_prof.corners_for_shrunk >= 5.6 and home_proc.process_dominance >= 0.08:
            pts += 15.5
            notes.append(f"Heavy home pressure: Host averages {home_prof.corners_for_shrunk:.1f} corners per home match")
        if (home_prof.corners_for_shrunk + away_prof.corners_for_shrunk) >= 10.6:
            pts += 6.5
            notes.append("Both teams attack down the wings and generate high corner counts")
    elif archetype == "away_corners_territory":
        if away_prof.corners_for_shrunk >= 4.8 and away_proc.process_dominance >= 0.06:
            pts += 15.5
            notes.append(f"Consistent attacking width: Visitors average {away_prof.corners_for_shrunk:.1f} corners per away match")
        if away_st and away_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 6.0
            notes.append("High table urgency pushes the away side to attack down the flanks")
    elif archetype == "home_team_over":
        # Isolates the Home side's own scoring delivery without gambling on opponent scoring!
        if away_prof.late_collapse_index >= 1.22:
            pts += 8.5
            notes.append("Visitors tire late and leak chances down the stretch")
        if home_prof.scored_shrunk > away_prof.scored_shrunk or home_prof.tier_rank <= away_prof.tier_rank:
            pts += 7.5
            notes.append(f"Strong home scoring habit (averaging {home_prof.scored_shrunk:.1f} at home)")
        if home_proc.process_dominance >= 0.12 or (home_proc.process_dominance - away_proc.process_dominance) >= 0.18:
            pts += 7.5
            notes.append("Home side is consistently generating strong attacking pressure")
        if home_st and home_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 6.5
            notes.append("High table motivation keeps the home attack pushing forward")
        if sport == "soccer" and home_prof.blank_rate <= 0.18:
            pts += 5.5
    elif archetype == "away_team_over":
        # Isolates the Away side's own scoring delivery (e.g. Betis O0.5, rested away NBA attack)
        if home_log.fatigue_index >= 0.18 or home_prof.late_collapse_index >= 1.22:
            pts += 8.5
            notes.append("Home defense is vulnerable to fatigue and concedes regular chances")
        if away_prof.scored_shrunk >= home_prof.scored_shrunk or away_prof.tier_rank <= home_prof.tier_rank:
            pts += 8.0
            notes.append(f"Reliable road attack averaging {away_prof.scored_shrunk:.1f} away from home")
        if away_proc.process_dominance >= 0.10 or (away_proc.process_dominance - home_proc.process_dominance) >= 0.15:
            pts += 7.5
            notes.append("Visitors have been controlling tempo and creating quality scoring chances")
        if away_st and away_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 6.5
            notes.append("Table pressure keeps the visitors attacking on the road")
        if sport == "soccer" and away_prof.blank_rate <= 0.22:
            pts += 5.5
            notes.append(f"Visitors score in {(1.0 - away_prof.blank_rate):.0%} of their away league games")
    elif archetype == "away_team_under":
        # Isolates a tired, hot-shooting, or low-scoring Away side without relying on Home staying under!
        if away_log.fatigue_index >= 0.18 or away_log.is_back_to_back or away_log.is_3_in_3_bus:
            pts += 8.5
            notes.append("Visitors enter on heavy schedule fatigue, dragging down their scoring output")
        if home_prof.lock_index >= 0.50:
            pts += 8.5
            notes.append("Disciplined home defense consistently limits visiting scorers")
        if sport == "soccer" and away_prof.blank_rate >= 0.36:
            pts += 9.5
            notes.append(f"Visitors struggle on the road, failing to score in {away_prof.blank_rate:.0%} of away games")
        if sport == "basketball" and away_prof.hot_shooting_z >= 1.15:
            pts += 9.5
            notes.append("Unsustainable recent shooting inflated the visitor's team scoring line")
        if away_prof.tier_rank >= 2 and home_prof.tier_rank == 1:
            pts += 6.5
    elif archetype == "home_team_under":
        # Isolates a tired, cold, or over-inflated Home side without relying on Away staying under!
        if home_log.fatigue_index >= 0.18 or home_log.is_back_to_back:
            pts += 9.0
            notes.append("Home side is on short turnaround fatigue, capping their offensive pace")
        if away_prof.lock_index >= 0.52:
            pts += 8.5
            notes.append("Tight visiting defense slows down home scoring chances")
        if sport == "soccer" and home_prof.blank_rate >= 0.34:
            pts += 9.0
            notes.append(f"Home attack has struggled to convert, blanking in {home_prof.blank_rate:.0%} of home matches")
        if sport == "basketball" and home_prof.hot_shooting_z >= 1.15:
            pts += 9.5
            notes.append("Recent hot shooting inflated the home team total above their normal scoring rate")
        if home_proc.last_match_tax >= 0.18:
            pts += 6.5
    elif archetype == "corners_low":
        if (home_prof.corners_for_shrunk + away_prof.corners_for_shrunk) <= 9.0:
            pts += 16.0
            notes.append("Slow midfield play from both sides keeps corner counts consistently low")
    elif archetype == "cards_high":
        if home_st and away_st and home_st.urgency_zone in HIGH_URGENCY_ZONES and away_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 12.0
            notes.append("High-tension table battle where physical tackles and late bookings spike")
        if (home_prof.cards_for_shrunk + away_prof.cards_for_shrunk) >= 4.7:
            pts += 11.0
            notes.append("Both teams pick up heavy yellow-card counts in competitive matches")
        if ko_ctx.is_knockout:
            pts += 6.0
    elif archetype == "cards_low":
        if (home_prof.cards_for_shrunk + away_prof.cards_for_shrunk) <= 3.7:
            pts += 14.0
            notes.append("Disciplined teams that commit very few bookable fouls")
        if home_st and away_st and home_st.urgency_zone in LOW_URGENCY_ZONES and away_st.urgency_zone in LOW_URGENCY_ZONES:
            pts += 8.0
            notes.append("Low-tension mid-table fixture with minimal physical edge")
    elif archetype == "home_cards_psych":
        if home_prof.cards_for_shrunk >= 2.25:
            pts += 13.0
            notes.append(f"Aggressive discipline habit: Home side averages {home_prof.cards_for_shrunk:.1f} cards per match")
        if home_st and home_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 6.5
            notes.append("High table pressure triggers physical tackles and late time-wasting bookings")
        if (away_proc.process_dominance - home_proc.process_dominance) >= 0.20:
            pts += 5.5
            notes.append("Defending against heavy visitor pressure draws extra tactical fouls")
    elif archetype == "away_cards_psych":
        if away_prof.cards_for_shrunk >= 2.30:
            pts += 13.5
            notes.append(f"Consistent booking habit: Visitors average {away_prof.cards_for_shrunk:.1f} cards per away game")
        if (home_proc.process_dominance - away_proc.process_dominance) >= 0.20:
            pts += 6.5
            notes.append("Chasing the ball under heavy home pressure forces repeated frustration fouls")
        if away_st and away_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 5.5
            notes.append("High-stakes table pressure adds extra physical intensity on the road")
    elif archetype in ("bball_period_fast", "bball_full_over", "handball_over"):
        pts += 16.5
        notes.append("Fast-paced attacks pushing quick possessions and high scoring efficiency")

    elif archetype == "away_control":
        if home_log.fatigue_index - away_log.fatigue_index >= 0.15:
            pts += 11.0
            notes.append("Fresh visiting side facing a home team on short turnaround")
        if away_prof.tier_rank < home_prof.tier_rank:
            pts += 6.5
            notes.append("Higher-ranked side holds a clear form and efficiency edge")
        if away_st and home_st and (away_st.motivation_score - home_st.motivation_score) >= 0.35:
            pts += 7.5
            notes.append("Stronger table motivation on the visiting side")
        if away_prof.win_or_draw_rate >= 0.72:
            pts += 7.0
            notes.append(f"Consistent performer covering this profile in {away_prof.win_or_draw_rate:.0%} of recent matches")

    elif archetype in ("tennis_home", "tennis_away"):
        # Neutral-court symmetric Tennis catalyst scoring (surface form, rest/3-set grind fatigue, set stability)
        fav_prof, opp_prof = (home_prof, away_prof) if archetype == "tennis_home" else (away_prof, home_prof)
        fav_log, opp_log = (home_log, away_log) if archetype == "tennis_home" else (away_log, home_log)
        fav_proc, opp_proc = (home_proc, away_proc) if archetype == "tennis_home" else (away_proc, home_proc)
        pts = 0.0
        notes = []
        if opp_proc.last_match_tax >= 0.15 and fav_proc.last_match_tax == 0:
            pts += 13.0
            notes.append("Opponent is coming off an exhausting deciding-set battle on short rest")
        elif (fav_log.rest_hours - opp_log.rest_hours) >= 24:
            pts += 9.5
            notes.append("Clear rest advantage entering today's tour match")
        if opp_log.games_in_7d >= 4 and fav_log.games_in_7d <= 2:
            pts += 7.5
            notes.append(f"Heavy court workload: opponent playing match #{opp_log.games_in_7d} in 7 days")
        if fav_prof.win_reg_rate - opp_prof.win_reg_rate >= 0.16:
            pts += 10.5
            notes.append(f"Strong tour form: {fav_prof.win_reg_rate:.0%} match win rate vs opponent's {opp_prof.win_reg_rate:.0%}")
        if fav_prof.win_or_draw_rate >= 0.78:
            pts += 8.0
            notes.append(f"Very reliable set-winner: captured at least a set in {fav_prof.win_or_draw_rate:.0%} of recent matches")
        if fav_prof.tier_rank < opp_prof.tier_rank:
            pts += 6.0
        if fav_proc.last_match_tax >= 0.15:
            pts -= 7.0

    elif archetype in ("home_1up", "home_2up"):
        # Fast-Starter / Late-Collapser Early-Payout Arbitrage!
        if home_prof.first_half_goal_share >= 0.48:
            pts += 9.5
            notes.append("Fast starters: Home team scores a high share of their goals in the 1st half")
        if away_prof.first_half_conceded_share >= 0.48:
            pts += 7.0
            notes.append("Visitors often start slowly and concede early on the road")
        # Crucial 1UP/2UP flip: if the home team tires late (LCI >= 1.20), bookies inflate their odds even though 1UP cashes early!
        if home_prof.late_collapse_index >= 1.20:
            pts += 6.5
            notes.append("Late second-half goals boosted these odds, while early lead locks in the win immediately")
        if home_st and away_st and home_st.urgency_zone in HIGH_URGENCY_ZONES:
            pts += 5.5
        if home_proc.process_dominance >= 0.12:
            pts += 5.5

    elif archetype == "away_1up":
        if away_prof.first_half_goal_share >= 0.49:
            pts += 10.0
            notes.append("Fast-starting visitors regularly strike early in the first half")
        if home_prof.first_half_conceded_share >= 0.49:
            pts += 7.5
            notes.append("Home defense tends to start nervously and concede the opening goal")
        if away_prof.late_collapse_index >= 1.22:
            pts += 6.5
            notes.append("Second-half fade inflated the price, while just a 1-goal lead settles the bet as won")
        if away_st and home_st and away_st.urgency_zone in HIGH_URGENCY_ZONES and away_st.rank <= home_st.rank:
            pts += 6.0

    if home_prof.strength_diff_per_game - away_prof.strength_diff_per_game >= 0.70 and archetype != "lock_under":
        pts += 4.5
        if not notes:
            notes.append("Home side holds a clear scoring advantage at their stadium")

    return (int(round(min(float(max_pts), max(0.0, pts)))), notes)


def _assign_staking_tier(trust_score: int, thresholds: dict[str, Any]) -> tuple[float, str]:
    tiers = (thresholds.get("staking") or {}).get("tiers") or {}
    for key in ("tier_s", "tier_a", "tier_b"):
        t = tiers.get(key) or {}
        if trust_score >= int(t.get("min_score", 70)):
            return (float(t.get("units", 1.0)), str(t.get("label", "Solid Pick")))
    return (1.0, "Solid Pick")


def evaluate_upcoming_slate(
    repo: Repository,
    leagues: list[LeagueConfig],
    thresholds: dict[str, Any],
    horizon_hours: int = 26,
    as_of_utc: datetime | None = None,
) -> tuple[
    list[CandidatePick],
    list[CandidatePick],
    tuple[CandidatePick, CandidatePick] | None,
    list[CandidatePick],
]:
    """
    Scans upcoming scheduled matches within `horizon_hours` of `as_of_utc` (defaults to now).
    Returns:
      - selected_singles (1..4 universal main picks)
      - sportybet_specials (1..2 dedicated SportyBet 1UP / 2UP early-payout picks on non-overlapping matches)
      - safety_double_pair (optional 2-leg universal combo)
      - trap_warnings
    """
    now = as_of_utc or datetime.now(timezone.utc)
    end = now + timedelta(hours=horizon_hours)
    upcoming = repo.get_upcoming_matches(now, end)
    if not upcoming:
        return ([], [], None, [])

    eng_cfg = thresholds.get("engine") or {}
    sc_cfg = thresholds.get("scoring") or {}
    dbl_cfg = thresholds.get("safety_double") or {}

    min_games = int(eng_cfg.get("min_sample_games", 6))
    shrink_k = float(eng_cfg.get("bayes_shrinkage_k", 4.0))
    min_trust = int(sc_cfg.get("min_publish_trust_score", 73))
    min_c_floor = int(sc_cfg.get("min_consistency_score", 20))
    min_s_floor = int(sc_cfg.get("min_catalyst_score", 15))
    min_v_floor = int(sc_cfg.get("min_value_score", 12))
    min_ev = float(sc_cfg.get("min_ev_percent", 4.0))
    trap_ev_cap = float(sc_cfg.get("extreme_divergence_ev_cap", 28.0))
    deriv_trap_ev_cap = float(sc_cfg.get("derivative_divergence_ev_cap", 38.0))
    min_odds = float(sc_cfg.get("min_playable_odds", 1.30))
    min_deriv_odds = float(sc_cfg.get("min_derivative_odds", 1.42))
    max_odds = float(sc_cfg.get("max_playable_odds", 2.35))

    league_map = {lg.id: lg for lg in leagues}
    league_profiles = load_league_profiles(leagues, data_dir=repo.db_path.parent)
    history_cache: dict[
        str,
        tuple[list[MatchRecord], LeaguePriors, dict[str, tuple[float, int]], dict[str, TeamStanding], LeagueDNA, SeasonPhaseContext],
    ] = {}

    single_candidates: list[CandidatePick] = []
    sportybet_candidates: list[CandidatePick] = []
    double_leg_pool: list[CandidatePick] = []
    trap_warnings: list[CandidatePick] = []

    for match in upcoming:
        lg = league_map.get(match.league_id)
        if not lg or not lg.enabled:
            continue

        odds_rows = repo.get_odds_for_match(match.match_key)
        if not odds_rows:
            continue

        if match.league_id not in history_cache:
            comp_matches = repo.get_league_completed_matches(match.league_id, now)
            priors = build_league_priors(match.sport, comp_matches)
            tiers = compute_team_tiers(comp_matches)
            standings = build_league_standings(lg, comp_matches)
            dna = league_profiles.get(match.league_id) or LeagueDNA(league_id=match.league_id, sport=match.sport)
            season_ctx = compute_season_phase(dna, comp_matches, now, base_shrinkage_k=shrink_k)
            history_cache[match.league_id] = (comp_matches, priors, tiers, standings, dna, season_ctx)

        comp_matches, priors, tiers, standings, dna, season_ctx = history_cache[match.league_id]
        eff_k = season_ctx.effective_shrinkage_k
        home_prof = profile_team_in_regime(match.home_canonical, True, priors, comp_matches, tiers, eff_k, target_venue=match.venue_name)
        away_prof = profile_team_in_regime(match.away_canonical, False, priors, comp_matches, tiers, eff_k, target_venue=match.venue_name)

        if home_prof.total_games < min_games or away_prof.total_games < min_games:
            continue

        home_log = compute_team_logistics(match.home_canonical, match.sport, match.kickoff_utc, match.venue_city, False, comp_matches)
        away_log = compute_team_logistics(match.away_canonical, match.sport, match.kickoff_utc, match.venue_city, True, comp_matches)

        home_st = standings.get(match.home_canonical)
        away_st = standings.get(match.away_canonical)
        home_proc = analyze_recent_process(match.home_canonical, True, match.sport, match.kickoff_utc, comp_matches, standings)
        away_proc = analyze_recent_process(match.away_canonical, False, match.sport, match.kickoff_utc, comp_matches, standings)
        ko_ctx = detect_knockout_context(match, comp_matches)

        match_picks = _score_match_markets(
            match, lg, priors, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
            odds_rows, thresholds,
            league_dna=dna, season_ctx=season_ctx,
        )

        best_single: CandidatePick | None = None
        best_sporty: CandidatePick | None = None
        best_double_leg: CandidatePick | None = None
        best_trap: CandidatePick | None = None

        for cand in match_picks:
            # Enforce Independent Pillar Floors ("No Catalyst = Fake Value")
            if (
                cand.consistency_score < min_c_floor
                or cand.catalyst_score < min_s_floor
                or cand.value_score < min_v_floor
            ):
                continue

            active_trap_cap = deriv_trap_ev_cap if cand.market_code in DERIVATIVE_MARKETS else trap_ev_cap
            if cand.ev_percent > active_trap_cap and cand.trust_score >= min_trust:
                cand.is_trap_flagged = True
                # Keep at most 1 held-back alert per match (highest Trust Score, tie-break closest EV to playable range)
                if (
                    not best_trap
                    or (cand.trust_score, -cand.ev_percent) > (best_trap.trust_score, -best_trap.ev_percent)
                ):
                    best_trap = cand
                continue

            # Dedicated SportyBet 1UP / 2UP Bucket
            if cand.market_code in ("1up", "2up"):
                cand.is_sportybet_special = True
                if (
                    cand.trust_score >= min_trust
                    and cand.ev_percent >= min_ev
                    and min_odds <= cand.odds_decimal <= max_odds
                ):
                    if not best_sporty or cand.trust_score > best_sporty.trust_score:
                        best_sporty = cand
                continue

            active_min_odds = min_deriv_odds if cand.market_code in DERIVATIVE_MARKETS else min_odds
            if (
                dbl_cfg.get("enabled", True)
                and cand.trust_score >= int(dbl_cfg.get("min_leg_trust_score", 76))
                and cand.fair_prob >= float(dbl_cfg.get("min_leg_fair_prob", 0.71))
                and cand.ev_percent >= float(dbl_cfg.get("min_leg_ev_percent", 3.0))
                and max(float(dbl_cfg.get("min_leg_odds", 1.30)), active_min_odds) <= cand.odds_decimal <= float(dbl_cfg.get("max_leg_odds", 1.60))
            ):
                if not best_double_leg or cand.trust_score > best_double_leg.trust_score:
                    best_double_leg = cand

            if (
                cand.trust_score >= min_trust
                and cand.ev_percent >= min_ev
                and active_min_odds <= cand.odds_decimal <= max_odds
            ):
                # Prefer focused single-team picks (+2 internal tie-break) over noisier combined two-team totals
                def _match_rank_score(c: CandidatePick) -> tuple[int, float]:
                    bonus = 2 if c.market_code in SINGLE_TEAM_MARKETS else 0
                    return (c.trust_score + bonus, c.ev_percent)

                if not best_single or _match_rank_score(cand) > _match_rank_score(best_single):
                    best_single = cand

        if best_single:
            single_candidates.append(best_single)
        if best_sporty:
            sportybet_candidates.append(best_sporty)
        if best_double_leg:
            double_leg_pool.append(best_double_leg)
        # Only raise a manual-check trap alert if this match didn't already yield a clean qualifying pick
        if best_trap and not best_single and not best_sporty:
            trap_warnings.append(best_trap)

    non_major = [c for c in single_candidates if c.match.tier == "non_major"]
    major = [c for c in single_candidates if c.match.tier == "major"]
    non_major.sort(key=lambda c: (c.trust_score, c.ev_percent), reverse=True)
    major.sort(key=lambda c: (c.trust_score, c.ev_percent), reverse=True)

    st_cfg = thresholds.get("staking") or {}
    main_ladder: list[int] = [int(x) for x in (st_cfg.get("main_progressive_thresholds") or [71, 74, 77, 80, 84, 88])]
    sb_ladder: list[int] = [int(x) for x in (st_cfg.get("sportybet_progressive_thresholds") or [72, 76, 81, 85])]
    fallback_min = int(eng_cfg.get("major_fallback_trigger_count", 2))

    # Merge Non-Major priority with Major-League high-conviction setups (Team Totals, NBA/Euro Q1-1H, Corners, Rest cliffs)
    merged_pool = list(non_major)
    for m_pick in major:
        if (
            len(merged_pool) < fallback_min
            or m_pick.trust_score >= 76
            or m_pick.market_code in (
                "q1_total", "h1_total", "h1_spread",
                "team_total_home", "team_total_away",
                "corners_home", "corners_away", "corners_total",
                "cards_home", "cards_away",
            )
        ):
            merged_pool.append(m_pick)
    merged_pool.sort(key=lambda c: (c.trust_score, c.ev_percent), reverse=True)

    # Apply Progressive Trust Ladder to Main Universal Picks (more games => strictly higher Trust Score required!)
    selected = _apply_progressive_ladder(merged_pool, main_ladder)
    used_match_keys = {c.match.match_key for c in selected}

    # Apply Independent Progressive Trust Ladder to SportyBet 1UP / 2UP Section
    sportybet_candidates.sort(key=lambda c: (c.trust_score, c.ev_percent), reverse=True)
    non_overlapping_sb = [c for c in sportybet_candidates if c.match.match_key not in used_match_keys]
    selected_sporty = _apply_progressive_ladder(non_overlapping_sb, sb_ladder)

    double_pair = _build_safety_double(double_leg_pool, dbl_cfg)
    trap_warnings.sort(key=lambda c: (c.trust_score, -c.ev_percent), reverse=True)
    return (selected, selected_sporty, double_pair, trap_warnings)


def _apply_progressive_ladder(ranked_pool: list[CandidatePick], ladder: list[int]) -> list[CandidatePick]:
    """
    Slot 1 requires >= ladder[0], Slot 2 requires >= ladder[1], Slot 3 requires >= ladder[2], etc.
    Ensures larger daily cards only happen when extra games clear progressively stricter Trust thresholds.
    """
    chosen: list[CandidatePick] = []
    for cand in ranked_pool:
        slot_idx = len(chosen)
        if slot_idx >= len(ladder):
            break
        if cand.trust_score >= ladder[slot_idx]:
            chosen.append(cand)
    return chosen


def _build_safety_double(
    pool: list[CandidatePick],
    dbl_cfg: dict[str, Any],
) -> tuple[CandidatePick, CandidatePick] | None:
    if not dbl_cfg.get("enabled", True) or len(pool) < 2:
        return None
    ranked = sorted(pool, key=lambda c: (c.trust_score, c.fair_prob), reverse=True)
    min_comb = float(dbl_cfg.get("min_combined_odds", 1.85))
    max_comb = float(dbl_cfg.get("max_combined_odds", 2.40))

    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            a, b = ranked[i], ranked[j]
            if a.match.match_key == b.match.match_key:
                continue
            comb = round(a.odds_decimal * b.odds_decimal, 2)
            if min_comb <= comb <= max_comb:
                return (a, b)
    return None


def _score_match_markets(
    match: MatchRecord,
    lg: LeagueConfig,
    priors: LeaguePriors,
    home_prof: TeamRegimeProfile,
    away_prof: TeamRegimeProfile,
    home_log: TeamLogistics,
    away_log: TeamLogistics,
    home_st: TeamStanding | None,
    away_st: TeamStanding | None,
    home_proc: RecentProcessProfile,
    away_proc: RecentProcessProfile,
    ko_ctx: KnockoutContext,
    odds_rows: list[OddsSnapshot],
    thresholds: dict[str, Any],
    league_dna: LeagueDNA | None = None,
    season_ctx: SeasonPhaseContext | None = None,
) -> list[CandidatePick]:
    out: list[CandidatePick] = []

    min_odds_floor = min(1.30, float((thresholds.get("scoring") or {}).get("min_playable_odds", 1.30)))

    def add_if_viable(
        label: str,
        mcode: str,
        sel: str,
        line: float,
        fair_p: float,
        snap: OddsSnapshot,
        regime_hit_rate: float,
        archetype: str,
    ) -> None:
        if fair_p <= 0.43 or fair_p >= 0.94 or snap.odds_decimal < min_odds_floor:
            return

        # Enforce League DNA market permissions (e.g. Big-5 derivatives-only, block blind Under locks in high-tempo leagues)
        if league_dna is not None and not league_dna.is_market_permitted(mcode, archetype):
            return

        # Hard Psychological, Table-Urgency, Mirage-Streak & Knockout Two-Leg Vetoes
        if _is_vetoed_by_psychology_or_process(archetype, home_st, away_st, home_proc, away_proc, ko_ctx):
            return

        ev_pct = ((fair_p * snap.odds_decimal) - 1.0) * 100.0
        prob_gap = fair_p - snap.implied_prob_fair
        if ev_pct < 2.8:
            return

        joint_cv = (home_prof.total_cv + away_prof.total_cv) / 2.0
        n_eff = min(max(4, home_prof.regime_games or home_prof.total_games), max(4, away_prof.regime_games or away_prof.total_games))
        c_pts, passes_gate = consistency_pillar_score(regime_hit_rate, n_eff, joint_cv, priors.median_team_cv)
        if not passes_gate:
            return

        # Downgrade Consistency if backing a team whose past results were built on shot-deficit mirage luck
        if archetype in ("home_attack", "home_control") and home_proc.mirage_score >= 0.32:
            c_pts = max(0, c_pts - int(round(home_proc.mirage_score * 10.0)))

        s_pts, cat_notes = _catalyst_pillar_points(
            match.sport, archetype, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
        )
        v_pts = _value_pillar_points(ev_pct, prob_gap)
        season_adj = season_ctx.trust_adjustment if season_ctx else 0
        trust = max(0, min(100, c_pts + s_pts + v_pts + season_adj))

        units, t_label = _assign_staking_tier(trust, thresholds)
        min_play = round(max(1.25, (1.025 / fair_p)), 2)

        reasons = [
            *cat_notes[:1],
            f"This pattern has hit in {regime_hit_rate:.0%} of their matching home/away games (estimated {fair_p:.0%} win chance).",
        ]
        if len(reasons) == 1:
            reasons.insert(0, f"Consistent home/away form gives an estimated {fair_p:.0%} chance at {snap.odds_decimal:.2f} odds.")

        out.append(
            CandidatePick(
                match=match,
                market_label=label,
                market_code=mcode,
                selection=sel,
                line=line,
                odds_decimal=snap.odds_decimal,
                min_playable_odds=min_play,
                fair_prob=round(fair_p, 4),
                market_prob=round(snap.implied_prob_fair, 4),
                ev_percent=round(ev_pct, 2),
                trust_score=trust,
                consistency_score=c_pts,
                catalyst_score=s_pts,
                value_score=v_pts,
                stake_units=units,
                tier_label=t_label,
                reasons=reasons,
            )
        )

    if match.sport == "soccer":
        sim = simulate_soccer_probabilities(
            priors, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
            league_dna=league_dna, season_ctx=season_ctx,
        )
        for snap in odds_rows:
            if lg.tier == "non_major":
                if snap.market_code == "dnb" and snap.selection == "home":
                    rate = (home_prof.win_or_draw_rate + (1.0 - away_prof.win_reg_rate)) / 2.0
                    add_if_viable(
                        f"{match.home_team} — Draw No Bet",
                        "dnb", "home", 0.0,
                        sim["p_home_dnb"], snap,
                        rate, "home_control",
                    )
                elif snap.market_code == "double_chance" and snap.selection == "1x":
                    add_if_viable(
                        f"{match.home_team} — Win or Draw (1X)",
                        "double_chance", "1x", 0.0,
                        sim["p_1x"], snap,
                        home_prof.win_or_draw_rate, "home_control",
                    )
                elif snap.market_code == "total" and snap.selection == "under" and snap.line == 2.5:
                    # Require BOTH teams to support low-scoring games before taking a combined match Under
                    if min(home_prof.under_regime_rate, away_prof.under_regime_rate) >= 0.44 or ((home_prof.lock_index + away_prof.lock_index) / 2.0) >= 0.54:
                        u_rate = (home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0
                        add_if_viable(
                            "Under 2.5 Total Goals",
                            "total", "under", 2.5,
                            sim["prob_total_under"](2.5), snap,
                            u_rate, "lock_under",
                        )
                elif snap.market_code == "btts" and snap.selection == "no":
                    b_rate = max(away_prof.blank_rate, (home_prof.blank_rate + away_prof.blank_rate + home_prof.lock_index) / 2.2)
                    add_if_viable(
                        "Both Teams To Score — No",
                        "btts", "no", 0.0,
                        sim["p_btts_no"], snap,
                        min(0.92, b_rate), "lock_under",
                    )
                elif snap.market_code == "spread" and snap.selection == "home" and snap.line in (-0.25, -0.5, -0.75):
                    add_if_viable(
                        f"{match.home_team} — Handicap ({snap.line:+g})",
                        "spread", "home", snap.line,
                        sim["prob_home_spread"](snap.line), snap,
                        max(home_prof.win_reg_rate, home_prof.over15_scored_rate), "home_attack",
                    )

            # Single-Team Goal Totals (Both Non-Major & Major Soccer — isolate the exact team likely to deliver!)
            if snap.market_code == "team_total_home" and snap.selection == "over" and snap.line in (0.5, 1.5, 2.5):
                p_ho = sim["prob_home_goals_over"](snap.line)
                h_rate = (1.0 - home_prof.blank_rate) if snap.line == 0.5 else (home_prof.over15_scored_rate if snap.line == 1.5 else p_ho)
                add_if_viable(
                    f"{match.home_team} — Over {snap.line:g} Team Goals",
                    "team_total_home", "over", snap.line,
                    p_ho, snap,
                    max(h_rate, p_ho * 0.96), "home_team_over",
                )
            elif snap.market_code == "team_total_home" and snap.selection == "under" and snap.line in (0.5, 1.5):
                p_hu = sim["prob_home_goals_under"](snap.line)
                h_urate = home_prof.blank_rate if snap.line == 0.5 else (1.0 - home_prof.over15_scored_rate)
                add_if_viable(
                    f"{match.home_team} — Under {snap.line:g} Team Goals",
                    "team_total_home", "under", snap.line,
                    p_hu, snap,
                    h_urate, "home_team_under",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "over" and snap.line in (0.5, 1.5, 2.5):
                p_ao = sim["prob_away_goals_over"](snap.line)
                a_rate = (1.0 - away_prof.blank_rate) if snap.line == 0.5 else (away_prof.over15_scored_rate if snap.line == 1.5 else p_ao)
                add_if_viable(
                    f"{match.away_team} — Over {snap.line:g} Team Goals",
                    "team_total_away", "over", snap.line,
                    p_ao, snap,
                    max(a_rate, p_ao * 0.96), "away_team_over",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "under" and snap.line in (0.5, 1.5):
                p_au = sim["prob_away_goals_under"](snap.line)
                a_urate = away_prof.blank_rate if snap.line == 0.5 else (1.0 - away_prof.over15_scored_rate)
                add_if_viable(
                    f"{match.away_team} — Under {snap.line:g} Team Goals",
                    "team_total_away", "under", snap.line,
                    p_au, snap,
                    a_urate, "away_team_under",
                )

            # SportyBet 1UP & 2UP Early Payout Markets (Dedicated SportyBet Section!)
            open_match_for_1up = (sim["lam_home"] + sim["lam_away"] >= 2.40) and (sim["p_zero_zero"] <= 0.11)
            if snap.market_code == "1up" and snap.selection == "home" and open_match_for_1up:
                add_if_viable(
                    f"{match.home_team} — 1UP (Win if 1 Goal Ahead)",
                    "1up", "home", 0.0,
                    sim["p_home_1up"], snap,
                    home_prof.led_or_won_early_rate, "home_1up",
                )
            elif snap.market_code == "1up" and snap.selection == "away" and open_match_for_1up:
                add_if_viable(
                    f"{match.away_team} — 1UP (Win if 1 Goal Ahead)",
                    "1up", "away", 0.0,
                    sim["p_away_1up"], snap,
                    away_prof.led_or_won_early_rate, "away_1up",
                )
            elif snap.market_code == "2up" and snap.selection == "home" and (sim["lam_home"] >= 1.45):
                add_if_viable(
                    f"{match.home_team} — 2UP (Win if 2 Goals Ahead or FT Win)",
                    "2up", "home", 0.0,
                    sim["p_home_2up"], snap,
                    home_prof.two_up_or_won_rate, "home_2up",
                )

            if lg.tier != "non_major":
                pass

            # Universal Corners & Bookings / Cards (Both Non-Major & Major Soccer!)
            if snap.market_code == "corners_home" and snap.selection == "over":
                c_rate = min(0.88, home_prof.corners_for_shrunk / max(3.5, snap.line + 1.2))
                add_if_viable(
                    f"{match.home_team} — Over {snap.line:g} Team Corners",
                    "corners_home", "over", snap.line,
                    sim["prob_home_corners_over"](snap.line), snap,
                    c_rate, "corners_territory",
                )
            elif snap.market_code == "corners_away" and snap.selection == "over":
                ca_rate = min(0.88, away_prof.corners_for_shrunk / max(3.2, snap.line + 1.2))
                add_if_viable(
                    f"{match.away_team} — Over {snap.line:g} Team Corners",
                    "corners_away", "over", snap.line,
                    sim["prob_away_corners_over"](snap.line), snap,
                    ca_rate, "away_corners_territory",
                )
            elif snap.market_code == "corners_total" and snap.selection == "over":
                p_co = sim["prob_corners_total_over"](snap.line)
                add_if_viable(
                    f"Over {snap.line:g} Total Corners",
                    "corners_total", "over", snap.line,
                    p_co, snap,
                    min(0.88, p_co + 0.04), "corners_territory",
                )
            elif snap.market_code == "corners_total" and snap.selection == "under":
                p_cu = sim["prob_corners_total_under"](snap.line)
                add_if_viable(
                    f"Under {snap.line:g} Total Corners",
                    "corners_total", "under", snap.line,
                    p_cu, snap,
                    min(0.88, p_cu + 0.04), "corners_low",
                )
            elif snap.market_code == "cards_total" and snap.selection == "over":
                p_bko = sim["prob_cards_over"](snap.line)
                add_if_viable(
                    f"Over {snap.line:g} Total Bookings (Cards)",
                    "cards_total", "over", snap.line,
                    p_bko, snap,
                    min(0.87, p_bko + 0.03), "cards_high",
                )
            elif snap.market_code == "cards_total" and snap.selection == "under":
                p_bku = sim["prob_cards_under"](snap.line)
                add_if_viable(
                    f"Under {snap.line:g} Total Bookings (Cards)",
                    "cards_total", "under", snap.line,
                    p_bku, snap,
                    min(0.87, p_bku + 0.03), "cards_low",
                )
            elif snap.market_code == "cards_home" and snap.selection == "over" and snap.line in (1.5, 2.5):
                p_hc = sim["prob_home_cards_over"](snap.line)
                h_c_rate = home_prof.team_over15_cards_rate if snap.line == 1.5 else home_prof.team_over25_cards_rate
                add_if_viable(
                    f"{match.home_team} — Over {snap.line:g} Team Bookings (Cards)",
                    "cards_home", "over", snap.line,
                    p_hc, snap,
                    max(h_c_rate, p_hc), "home_cards_psych",
                )
            elif snap.market_code == "cards_away" and snap.selection == "over" and snap.line in (1.5, 2.5, 3.5):
                p_ac = sim["prob_away_cards_over"](snap.line)
                a_c_rate = away_prof.team_over15_cards_rate if snap.line == 1.5 else away_prof.team_over25_cards_rate
                add_if_viable(
                    f"{match.away_team} — Over {snap.line:g} Team Bookings (Cards)",
                    "cards_away", "over", snap.line,
                    p_ac, snap,
                    max(a_c_rate, p_ac), "away_cards_psych",
                )

    elif match.sport == "hockey":
        sim = simulate_hockey_probabilities(
            priors, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
            league_dna=league_dna, season_ctx=season_ctx,
        )
        for snap in odds_rows:
            if snap.market_code == "1x2" and snap.selection == "home":
                rate = (home_prof.win_reg_rate + (1.0 - away_prof.win_or_draw_rate)) / 2.0
                add_if_viable(
                    f"{match.home_team} — Win in Regular Time",
                    "1x2", "home", 0.0,
                    sim["p_home_1x2"], snap,
                    max(home_prof.win_reg_rate, rate), "home_attack",
                )
            elif snap.market_code == "dnb" and snap.selection == "home":
                rate = (home_prof.win_or_draw_rate + (1.0 - away_prof.win_reg_rate)) / 2.0
                add_if_viable(
                    f"{match.home_team} — Win (Including OT)",
                    "dnb", "home", 0.0,
                    sim["p_home_dnb"], snap,
                    rate, "home_control",
                )
            elif snap.market_code == "total" and snap.selection == "over" and snap.line in (5.0, 5.5, 6.0) and lg.tier == "non_major" and not ko_ctx.is_knockout:
                o_rate = 1.0 - ((home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0)
                add_if_viable(
                    f"Over {snap.line:g} Total Goals",
                    "total", "over", snap.line,
                    sim["prob_total_over"](snap.line), snap,
                    o_rate, "hockey_over",
                )
            elif snap.market_code == "total" and snap.selection == "under" and snap.line in (5.5, 6.0) and lg.tier == "non_major":
                if min(home_prof.under_regime_rate, away_prof.under_regime_rate) >= 0.42:
                    u_rate = (home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0
                    add_if_viable(
                        f"Under {snap.line:g} Total Goals",
                        "total", "under", snap.line,
                        sim["prob_total_under"](snap.line), snap,
                        u_rate, "lock_under",
                    )
            elif snap.market_code == "team_total_home" and snap.selection == "over" and snap.line in (1.5, 2.5, 3.5):
                p_ho = sim["prob_home_goals_over"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Over {snap.line:g} Team Goals",
                    "team_total_home", "over", snap.line,
                    p_ho, snap,
                    max(home_prof.over15_scored_rate, p_ho * 0.96), "home_team_over",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "under" and snap.line in (1.5, 2.5, 3.5):
                p_au = sim["prob_away_goals_under"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Under {snap.line:g} Team Goals",
                    "team_total_away", "under", snap.line,
                    p_au, snap,
                    max(1.0 - away_prof.over15_scored_rate, p_au * 0.95), "away_team_under",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "over" and snap.line in (1.5, 2.5, 3.5):
                p_ao = sim["prob_away_goals_over"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Over {snap.line:g} Team Goals",
                    "team_total_away", "over", snap.line,
                    p_ao, snap,
                    max(away_prof.over15_scored_rate, p_ao * 0.95), "away_team_over",
                )
            elif snap.market_code == "team_total_home" and snap.selection == "under" and snap.line in (1.5, 2.5, 3.5):
                p_hu = sim["prob_home_goals_under"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Under {snap.line:g} Team Goals",
                    "team_total_home", "under", snap.line,
                    p_hu, snap,
                    max(1.0 - home_prof.over15_scored_rate, p_hu * 0.95), "home_team_under",
                )

    elif match.sport == "basketball":
        sim = simulate_basketball_probabilities(
            priors, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
            league_dna=league_dna, season_ctx=season_ctx,
        )
        for snap in odds_rows:
            has_rest_or_mot_edge = (
                (away_log.fatigue_index - home_log.fatigue_index) >= 0.15
                or (home_st is not None and away_st is not None and (home_st.motivation_score - away_st.motivation_score) >= 0.50)
            )
            if snap.market_code == "spread" and snap.selection == "home" and has_rest_or_mot_edge:
                add_if_viable(
                    f"{match.home_team} — Spread ({snap.line:+g})",
                    "spread", "home", snap.line,
                    sim["prob_home_spread"](snap.line), snap,
                    home_prof.win_or_draw_rate, "home_control",
                )
            elif snap.market_code == "moneyline" and snap.selection == "home" and has_rest_or_mot_edge:
                add_if_viable(
                    f"{match.home_team} — To Win",
                    "moneyline", "home", 0.0,
                    sim["p_home_ml"], snap,
                    home_prof.win_or_draw_rate, "home_control",
                )
            elif snap.market_code == "total" and snap.selection == "under":
                # Require BOTH teams to support a low-scoring total (no more single-team lock_index leaking into combined Under!)
                u_rate = (home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0
                joint_lock = (home_prof.lock_index + away_prof.lock_index) / 2.0
                if min(home_prof.under_regime_rate, away_prof.under_regime_rate) >= 0.42 or joint_lock >= 0.54:
                    add_if_viable(
                        f"Under {snap.line:g} Total Points",
                        "total", "under", snap.line,
                        sim["prob_total_under"](snap.line), snap,
                        max(u_rate, joint_lock), "lock_under",
                    )
            elif snap.market_code == "total" and snap.selection == "over":
                if max(home_prof.lock_index, away_prof.lock_index) <= 0.52 and away_log.fatigue_index <= 0.35 and not ko_ctx.is_knockout:
                    o_rate = 1.0 - ((home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0)
                    if min(1.0 - home_prof.under_regime_rate, 1.0 - away_prof.under_regime_rate) >= 0.42:
                        p_fo = sim["prob_total_over"](snap.line)
                        add_if_viable(
                            f"Over {snap.line:g} Total Points",
                            "total", "over", snap.line,
                            p_fo, snap,
                            max(o_rate, p_fo * 0.96), "bball_full_over",
                        )
            # Single-Team Total Points (isolate the specific fresh attack OR tired/hot-shooting team!)
            elif snap.market_code == "team_total_home" and snap.selection == "over":
                p_ho = sim["prob_home_points_over"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Over {snap.line:g} Team Points",
                    "team_total_home", "over", snap.line,
                    p_ho, snap,
                    min(0.88, max(p_ho, home_prof.win_or_draw_rate * 0.95)), "home_team_over",
                )
            elif snap.market_code == "team_total_home" and snap.selection == "under":
                p_hu = sim["prob_home_points_under"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Under {snap.line:g} Team Points",
                    "team_total_home", "under", snap.line,
                    p_hu, snap,
                    min(0.88, max(p_hu, away_prof.lock_index)), "home_team_under",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "over":
                p_ao = sim["prob_away_points_over"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Over {snap.line:g} Team Points",
                    "team_total_away", "over", snap.line,
                    p_ao, snap,
                    min(0.88, max(p_ao, away_prof.win_or_draw_rate * 0.95)), "away_team_over",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "under":
                p_au = sim["prob_away_points_under"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Under {snap.line:g} Team Points",
                    "team_total_away", "under", snap.line,
                    p_au, snap,
                    min(0.88, max(p_au, home_prof.lock_index)), "away_team_under",
                )
            # 1st Quarter (Q1) & 1st Half (1H) Points & Spreads (NBA & EuroLeague/EuroCup!)
            elif snap.market_code == "h1_total" and snap.selection == "under":
                p_h1u = sim["prob_h1_total_under"](snap.line)
                add_if_viable(
                    f"1st Half — Under {snap.line:g} Points",
                    "h1_total", "under", snap.line,
                    p_h1u, snap,
                    max(0.62, max(home_prof.lock_index, away_prof.lock_index, p_h1u)), "lock_under",
                )
            elif snap.market_code == "h1_total" and snap.selection == "over":
                p_h1o = sim["prob_h1_total_over"](snap.line)
                add_if_viable(
                    f"1st Half — Over {snap.line:g} Points",
                    "h1_total", "over", snap.line,
                    p_h1o, snap,
                    min(0.86, p_h1o + 0.03), "bball_period_fast",
                )
            elif snap.market_code == "q1_total" and snap.selection == "under":
                p_q1u = sim["prob_q1_total_under"](snap.line)
                add_if_viable(
                    f"1st Quarter — Under {snap.line:g} Points",
                    "q1_total", "under", snap.line,
                    p_q1u, snap,
                    max(0.62, max(home_prof.lock_index, away_prof.lock_index, p_q1u)), "lock_under",
                )
            elif snap.market_code == "q1_total" and snap.selection == "over":
                p_q1o = sim["prob_q1_total_over"](snap.line)
                add_if_viable(
                    f"1st Quarter — Over {snap.line:g} Points",
                    "q1_total", "over", snap.line,
                    p_q1o, snap,
                    min(0.86, p_q1o + 0.03), "bball_period_fast",
                )
            elif snap.market_code == "h1_spread" and snap.selection == "home" and has_rest_or_mot_edge:
                add_if_viable(
                    f"{match.home_team} — 1st Half Spread ({snap.line:+g})",
                    "h1_spread", "home", snap.line,
                    sim["prob_h1_home_spread"](snap.line), snap,
                    home_prof.win_or_draw_rate, "home_control",
                )

    elif match.sport == "handball":
        sim = simulate_handball_probabilities(
            priors, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
            league_dna=league_dna, season_ctx=season_ctx,
        )
        for snap in odds_rows:
            if snap.market_code == "dnb" and snap.selection == "home":
                rate = (home_prof.win_or_draw_rate + (1.0 - away_prof.win_reg_rate)) / 2.0
                add_if_viable(
                    f"{match.home_team} — Draw No Bet",
                    "dnb", "home", 0.0,
                    sim["p_home_dnb"], snap,
                    rate, "home_control",
                )
            elif snap.market_code == "1x2" and snap.selection == "home":
                add_if_viable(
                    f"{match.home_team} — To Win",
                    "1x2", "home", 0.0,
                    sim["p_home_1x2"], snap,
                    home_prof.win_reg_rate, "home_attack",
                )
            elif snap.market_code == "spread" and snap.selection == "home":
                p_hs = sim["prob_home_spread"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Handicap ({snap.line:+g})",
                    "spread", "home", snap.line,
                    p_hs, snap,
                    max(home_prof.win_or_draw_rate, p_hs), "home_control",
                )
            elif snap.market_code == "spread" and snap.selection == "away":
                p_as = sim["prob_away_spread"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Handicap ({snap.line:+g})",
                    "spread", "away", snap.line,
                    p_as, snap,
                    max(away_prof.win_or_draw_rate, p_as), "away_control",
                )
            elif snap.market_code == "total" and snap.selection == "under":
                u_rate = (home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0
                if min(home_prof.under_regime_rate, away_prof.under_regime_rate) >= 0.42:
                    p_hu = sim["prob_total_under"](snap.line)
                    add_if_viable(
                        f"Under {snap.line:g} Total Goals",
                        "total", "under", snap.line,
                        p_hu, snap,
                        max(u_rate, p_hu * 0.95), "lock_under",
                    )
            elif snap.market_code == "total" and snap.selection == "over":
                o_rate = 1.0 - ((home_prof.under_regime_rate + away_prof.under_regime_rate) / 2.0)
                if min(1.0 - home_prof.under_regime_rate, 1.0 - away_prof.under_regime_rate) >= 0.42:
                    p_ho = sim["prob_total_over"](snap.line)
                    add_if_viable(
                        f"Over {snap.line:g} Total Goals",
                        "total", "over", snap.line,
                        p_ho, snap,
                        max(o_rate, p_ho * 0.95), "handball_over",
                    )
            elif snap.market_code == "team_total_home" and snap.selection == "over":
                p_ho = sim["prob_home_goals_over"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Over {snap.line:g} Team Goals",
                    "team_total_home", "over", snap.line,
                    p_ho, snap,
                    min(0.88, max(p_ho, home_prof.win_or_draw_rate * 0.95)), "home_team_over",
                )
            elif snap.market_code == "team_total_home" and snap.selection == "under":
                p_hu = sim["prob_home_goals_under"](snap.line)
                add_if_viable(
                    f"{match.home_team} — Under {snap.line:g} Team Goals",
                    "team_total_home", "under", snap.line,
                    p_hu, snap,
                    min(0.88, max(p_hu, away_prof.lock_index)), "home_team_under",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "over":
                p_ao = sim["prob_away_goals_over"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Over {snap.line:g} Team Goals",
                    "team_total_away", "over", snap.line,
                    p_ao, snap,
                    min(0.88, max(p_ao, away_prof.win_or_draw_rate * 0.95)), "away_team_over",
                )
            elif snap.market_code == "team_total_away" and snap.selection == "under":
                p_au = sim["prob_away_goals_under"](snap.line)
                add_if_viable(
                    f"{match.away_team} — Under {snap.line:g} Team Goals",
                    "team_total_away", "under", snap.line,
                    p_au, snap,
                    min(0.88, max(p_au, home_prof.lock_index)), "away_team_under",
                )

    elif match.sport == "volleyball":
        sim = simulate_volleyball_probabilities(
            priors, home_prof, away_prof, home_log, away_log,
            home_st, away_st, home_proc, away_proc, ko_ctx,
            league_dna=league_dna, season_ctx=season_ctx,
        )
        for snap in odds_rows:
            if snap.market_code == "moneyline" and snap.selection == "home":
                add_if_viable(
                    f"{match.home_team} — To Win",
                    "moneyline", "home", 0.0,
                    sim["p_home_ml"], snap,
                    home_prof.win_reg_rate, "home_control",
                )
            elif snap.market_code == "moneyline" and snap.selection == "away":
                add_if_viable(
                    f"{match.away_team} — To Win",
                    "moneyline", "away", 0.0,
                    sim["p_away_ml"], snap,
                    away_prof.win_reg_rate, "away_control",
                )
            elif snap.market_code == "set_spread" and snap.selection == "home" and snap.line in (-1.5, 1.5):
                p_vs = sim["prob_home_set_spread"](snap.line)
                r_vs = home_prof.over15_scored_rate if snap.line < 0 else home_prof.win_or_draw_rate
                lbl = (
                    f"{match.home_team} — Set Handicap (-1.5)"
                    if snap.line < 0
                    else f"{match.home_team} — Set Handicap (+1.5)"
                )
                add_if_viable(lbl, "set_spread", "home", snap.line, p_vs, snap, max(r_vs, p_vs), "home_control")
            elif snap.market_code == "set_spread" and snap.selection == "away" and snap.line in (-1.5, 1.5):
                p_vs = sim["prob_away_set_spread"](snap.line)
                r_vs = away_prof.over15_scored_rate if snap.line < 0 else away_prof.win_or_draw_rate
                lbl = (
                    f"{match.away_team} — Set Handicap (-1.5)"
                    if snap.line < 0
                    else f"{match.away_team} — Set Handicap (+1.5)"
                )
                add_if_viable(lbl, "set_spread", "away", snap.line, p_vs, snap, max(r_vs, p_vs), "away_control")

    elif match.sport == "tennis":
        sim = simulate_tennis_probabilities(
            priors, home_prof, away_prof, home_log, away_log,
            home_proc, away_proc,
            league_dna=league_dna, season_ctx=season_ctx,
        )
        for snap in odds_rows:
            if snap.market_code == "moneyline" and snap.selection == "home":
                add_if_viable(
                    f"{match.home_team} — To Win",
                    "moneyline", "home", 0.0,
                    sim["p_home_ml"], snap,
                    home_prof.win_reg_rate, "tennis_home",
                )
            elif snap.market_code == "moneyline" and snap.selection == "away":
                add_if_viable(
                    f"{match.away_team} — To Win",
                    "moneyline", "away", 0.0,
                    sim["p_away_ml"], snap,
                    away_prof.win_reg_rate, "tennis_away",
                )
            elif snap.market_code == "set_spread" and snap.selection == "home" and snap.line in (-1.5, 1.5):
                p_ts = sim["prob_home_set_spread"](snap.line)
                r_ts = home_prof.over15_scored_rate if snap.line < 0 else home_prof.win_or_draw_rate
                lbl = (
                    f"{match.home_team} — Straight Sets (-1.5)"
                    if snap.line < 0
                    else f"{match.home_team} — To Win a Set (+1.5)"
                )
                add_if_viable(lbl, "set_spread", "home", snap.line, p_ts, snap, max(r_ts, p_ts), "tennis_home")
            elif snap.market_code == "set_spread" and snap.selection == "away" and snap.line in (-1.5, 1.5):
                p_ts = sim["prob_away_set_spread"](snap.line)
                r_ts = away_prof.over15_scored_rate if snap.line < 0 else away_prof.win_or_draw_rate
                lbl = (
                    f"{match.away_team} — Straight Sets (-1.5)"
                    if snap.line < 0
                    else f"{match.away_team} — To Win a Set (+1.5)"
                )
                add_if_viable(lbl, "set_spread", "away", snap.line, p_ts, snap, max(r_ts, p_ts), "tennis_away")

    return out


def persist_daily_candidates(
    repo: Repository,
    pick_date: str,
    singles: list[CandidatePick],
    sportybet_specials: list[CandidatePick],
    double_pair: tuple[CandidatePick, CandidatePick] | None,
    double_stake: float = 0.5,
) -> tuple[list[int], int | None]:
    """Save today's selected Universal Singles, SportyBet 1UP/2UP Specials, and optional 2-Leg Combo."""
    single_ids: list[int] = []
    cand_to_id: dict[str, int] = {}

    for c in [*singles, *sportybet_specials]:
        rec = repo.save_pick(
            {
                "pick_date": pick_date,
                "match_key": c.match.match_key,
                "sport": c.match.sport,
                "league_id": c.match.league_id,
                "league_name": c.match.league_name,
                "tier": c.match.tier,
                "kickoff_utc": c.match.kickoff_utc,
                "home_team": c.match.home_team,
                "away_team": c.match.away_team,
                "market_label": c.market_label,
                "market_code": c.market_code,
                "selection": c.selection,
                "line": round(c.line, 2),
                "odds_decimal": c.odds_decimal,
                "min_playable_odds": c.min_playable_odds,
                "fair_prob": c.fair_prob,
                "market_prob": c.market_prob,
                "ev_percent": c.ev_percent,
                "trust_score": c.trust_score,
                "consistency_score": c.consistency_score,
                "catalyst_score": c.catalyst_score,
                "value_score": c.value_score,
                "stake_units": c.stake_units,
                "tier_label": c.tier_label,
                "reasons_json": json.dumps(c.reasons),
                "is_double_only": False,
                "is_sportybet_special": bool(c.is_sportybet_special),
                "status": "pending_review",
            }
        )
        single_ids.append(rec.id)
        if not c.is_sportybet_special:
            cand_to_id[f"{c.match.match_key}:{c.market_code}:{c.selection}:{c.line}"] = rec.id

    double_id: int | None = None
    if double_pair:
        leg_ids: list[int] = []
        for leg in double_pair:
            k = f"{leg.match.match_key}:{leg.market_code}:{leg.selection}:{leg.line}"
            if k in cand_to_id:
                leg_ids.append(cand_to_id[k])
            else:
                rec = repo.save_pick(
                    {
                        "pick_date": pick_date,
                        "match_key": leg.match.match_key,
                        "sport": leg.match.sport,
                        "league_id": leg.match.league_id,
                        "league_name": leg.match.league_name,
                        "tier": leg.match.tier,
                        "kickoff_utc": leg.match.kickoff_utc,
                        "home_team": leg.match.home_team,
                        "away_team": leg.match.away_team,
                        "market_label": leg.market_label,
                        "market_code": leg.market_code,
                        "selection": leg.selection,
                        "line": round(leg.line, 2),
                        "odds_decimal": leg.odds_decimal,
                        "min_playable_odds": leg.min_playable_odds,
                        "fair_prob": leg.fair_prob,
                        "market_prob": leg.market_prob,
                        "ev_percent": leg.ev_percent,
                        "trust_score": leg.trust_score,
                        "consistency_score": leg.consistency_score,
                        "catalyst_score": leg.catalyst_score,
                        "value_score": leg.value_score,
                        "stake_units": 0.0,
                        "tier_label": leg.tier_label,
                        "reasons_json": json.dumps(leg.reasons),
                        "is_double_only": True,
                        "status": "pending_review",
                    }
                )
                leg_ids.append(rec.id)

        comb_odds = round(double_pair[0].odds_decimal * double_pair[1].odds_decimal, 2)
        comb_prob = round(double_pair[0].fair_prob * double_pair[1].fair_prob, 4)
        dbl = repo.save_safety_double(
            {
                "pick_date": pick_date,
                "leg1_pick_id": leg_ids[0],
                "leg2_pick_id": leg_ids[1],
                "combined_odds": comb_odds,
                "combined_fair_prob": comb_prob,
                "stake_units": double_stake,
                "status": "pending_review",
            }
        )
        double_id = dbl.id

    return (single_ids, double_id)
