from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.config import LeagueConfig
from src.db.models import MatchRecord


@dataclass
class TeamStanding:
    team_canonical: str
    rank: int
    total_teams: int
    played: int
    points: int
    goal_diff: int
    percentile: float           # 1.0 = #1 in table, 0.0 = dead last
    pts_to_promotion: int       # 0 if inside promotion zone, negative if chasing (e.g. -2 => 2 pts away)
    pts_to_playoff: int         # 0 if inside playoff zone, negative if chasing (e.g. -1 => 1 pt outside!)
    pts_above_relegation: int   # <= 0 if inside drop zone, +1..+3 if hovering right above relegation
    urgency_zone: str
    # TITLE_PROMO_CHASE | PLAYOFF_BUBBLE_CHASE | SURVIVAL_FIGHT | UPPER_COMFORT | DEAD_ZONE | ELIMINATED_APATHY | EARLY_SEASON
    motivation_score: float     # -1.0 (eliminated apathy) .. +1.0 (1 pt off playoffs/title/survival)


@dataclass
class RecentProcessProfile:
    team_canonical: str
    last5_raw_pts: int
    opp_adj_form: float         # -1.0 .. +1.0 (weighted by opponent table rank!)
    process_dominance: float    # -1.0 .. +1.0 (Shot/SOG share or Q1-Q2 pre-garbage-time dominance)
    avg_shot_share: float       # 0.50 neutral; >0.56 territory boss; <0.44 getting outplayed
    mirage_score: float         # 0.0 .. 1.0 (high = winning/drawing while getting battered on shots or OT luck!)
    unlucky_bounce_score: float # 0.0 .. 1.0 (high = dominating shots/play despite recent unlucky draws/losses)
    last_match_tax: float       # 0.0 .. 0.45 (siege exhaustion, OT grind, or emotional upset letdown spot)
    summary_note: str | None = None


@dataclass
class KnockoutContext:
    is_knockout: bool
    is_second_leg: bool
    leg1_home_aggregate_lead: int   # >0 means today's Home Team already leads aggregate from Leg 1!
    second_leg_cushion_trap: bool   # True if today's Home Team already leads by >=2 goals (no need to win!)
    must_chase_deficit: bool        # True if today's Home Team trails from Leg 1 (forced open game)


def build_league_standings(
    lg: LeagueConfig,
    completed_matches: list[MatchRecord],
) -> dict[str, TeamStanding]:
    """
    Reconstruct exact live league standings and psychological urgency zones
    strictly from regular-season completed matches before target kickoff.
    """
    if lg.sport == "tennis":
        return {}

    reg_matches = [
        m for m in completed_matches
        if getattr(m, "competition_phase", "regular_season") == "regular_season"
        and m.home_score is not None and m.away_score is not None
    ]
    if not reg_matches:
        return {}

    stats: dict[str, dict[str, int]] = {}
    is_euro_hockey = lg.sport == "hockey" and lg.country not in ("North America", "USA")

    for m in reg_matches:
        hs, as_ = int(m.home_score or 0), int(m.away_score or 0)
        ot = bool(m.went_overtime)

        h_st = stats.setdefault(m.home_canonical, {"P": 0, "Pts": 0, "GD": 0, "GF": 0, "RW": 0})
        a_st = stats.setdefault(m.away_canonical, {"P": 0, "Pts": 0, "GD": 0, "GF": 0, "RW": 0})
        h_st["P"] += 1
        a_st["P"] += 1
        h_st["GF"] += hs
        a_st["GF"] += as_
        h_st["GD"] += (hs - as_)
        a_st["GD"] += (as_ - hs)

        if lg.sport == "soccer":
            if hs > as_:
                h_st["Pts"] += 3
                h_st["RW"] += 1
            elif hs < as_:
                a_st["Pts"] += 3
                a_st["RW"] += 1
            else:
                h_st["Pts"] += 1
                a_st["Pts"] += 1
        elif lg.sport == "hockey":
            if hs > as_:
                if ot:
                    h_st["Pts"] += 2
                    a_st["Pts"] += 1
                else:
                    h_st["Pts"] += (3 if is_euro_hockey else 2)
                    h_st["RW"] += 1
            elif as_ > hs:
                if ot:
                    a_st["Pts"] += 2
                    h_st["Pts"] += 1
                else:
                    a_st["Pts"] += (3 if is_euro_hockey else 2)
                    a_st["RW"] += 1
        elif lg.sport == "handball":
            if hs > as_:
                h_st["Pts"] += 2
                h_st["RW"] += 1
            elif as_ > hs:
                a_st["Pts"] += 2
                a_st["RW"] += 1
            else:
                h_st["Pts"] += 1
                a_st["Pts"] += 1
        elif lg.sport == "volleyball":
            # FIVB / PlusLiga 3-2-1-0 points system (3-0/3-1 = 3pts; 3-2 = 2pts winner / 1pt loser)
            if hs > as_:
                if as_ <= 1:
                    h_st["Pts"] += 3
                    h_st["RW"] += 1
                else:
                    h_st["Pts"] += 2
                    a_st["Pts"] += 1
            elif as_ > hs:
                if hs <= 1:
                    a_st["Pts"] += 3
                    a_st["RW"] += 1
                else:
                    a_st["Pts"] += 2
                    h_st["Pts"] += 1
        else:  # Basketball
            if hs > as_:
                h_st["Pts"] += 2
                if not ot:
                    h_st["RW"] += 1
            elif as_ > hs:
                a_st["Pts"] += 2
                if not ot:
                    a_st["RW"] += 1

    if len(stats) < 4:
        return {}

    def sort_key(team_c: str) -> tuple[float, int, int, int]:
        st = stats[team_c]
        if lg.sport == "basketball":
            win_pct = st["Pts"] / max(1, st["P"] * 2)
            return (win_pct, st["Pts"], st["GD"], st["GF"])
        return (float(st["Pts"]), st["GD"], st["RW"], st["GF"])

    ranked = sorted(stats.keys(), key=sort_key, reverse=True)
    n_teams = len(ranked)
    median_played = statistics.median(s["P"] for s in stats.values())

    promo_idx = min(n_teams - 1, max(0, lg.promotion_spots - 1))
    playoff_idx = min(n_teams - 1, max(promo_idx, lg.playoff_cutoff - 1))
    promo_line_pts = stats[ranked[promo_idx]]["Pts"]
    playoff_line_pts = stats[ranked[playoff_idx]]["Pts"]

    rel_safe_idx = max(0, n_teams - lg.relegation_spots - 1) if (lg.has_relegation and lg.relegation_spots > 0) else (n_teams - 1)
    rel_safe_pts = stats[ranked[rel_safe_idx]]["Pts"]

    # Scale point thresholds by sport point system (3 pts/win in Soccer/EuroHockey/Volleyball vs 2 pts/win in NA Hockey/Basketball/Handball)
    one_win_pts = 3 if (lg.sport in ("soccer", "volleyball") or is_euro_hockey) else 2

    out: dict[str, TeamStanding] = {}
    for idx, team_c in enumerate(ranked):
        rank = idx + 1
        st = stats[team_c]
        pts = st["Pts"]
        pct = 1.0 - (idx / max(1, n_teams - 1))

        pts_to_promo = min(0, pts - promo_line_pts)
        pts_to_po = min(0, pts - playoff_line_pts)
        pts_above_rel = pts - stats[ranked[min(n_teams - 1, rel_safe_idx + 1)]]["Pts"] if (lg.has_relegation and lg.relegation_spots > 0 and rel_safe_idx + 1 < n_teams) else 99

        is_long_closed_league = lg.id in ("nba", "nhl")
        if median_played < (25 if is_long_closed_league else 8):
            zone = "EARLY_SEASON"
            mot = 0.20
        else:
            # 1. Title / Automatic Promotion Battle (inside top spots or within ~1.3 wins)
            if rank <= lg.promotion_spots or abs(pts_to_promo) <= int(round(one_win_pts * 1.35)):
                zone = "TITLE_PROMO_CHASE"
                mot = 0.85
            # 2. Playoff / Play-In Bubble Battle (sitting on the bubble or within ~1.5 wins of cutoff!)
            elif (pts - playoff_line_pts) >= -(one_win_pts * 1.5) and (pts - playoff_line_pts) <= one_win_pts:
                zone = "PLAYOFF_BUBBLE_CHASE"
                mot = 0.92
            # 3. Relegation / Playdown Survival Fight (in drop zone or within ~1.3 wins above drop)
            elif lg.has_relegation and lg.relegation_spots > 0 and pts_above_rel <= int(round(one_win_pts * 1.35)):
                zone = "SURVIVAL_FIGHT"
                mot = 0.82
            # 4. Comfortably inside Playoffs
            elif rank <= lg.playoff_cutoff:
                zone = "UPPER_COMFORT"
                mot = 0.40
            # 5. Closed-League Eliminated Apathy (far out of playoffs in non-relegation league after 14+ games)
            elif (not lg.has_relegation) and median_played >= 14 and abs(pts_to_po) >= (one_win_pts * 4):
                zone = "ELIMINATED_APATHY"
                mot = -0.80
            # 6. Mid-Table Dead Zone ("No-Man's-Land": >= 2 wins off playoffs AND >= 2 wins clear of relegation)
            elif median_played >= 10 and abs(pts_to_po) >= (one_win_pts * 2) and pts_above_rel >= (one_win_pts * 2):
                zone = "DEAD_ZONE"
                mot = -0.50
            else:
                zone = "MID_COMPETITIVE"
                mot = 0.15

        out[team_c] = TeamStanding(
            team_canonical=team_c,
            rank=rank,
            total_teams=n_teams,
            played=st["P"],
            points=pts,
            goal_diff=st["GD"],
            percentile=round(pct, 3),
            pts_to_promotion=pts_to_promo,
            pts_to_playoff=pts_to_po,
            pts_above_relegation=pts_above_rel,
            urgency_zone=zone,
            motivation_score=mot,
        )

    return out


def analyze_recent_process(
    team_canonical: str,
    is_home_today: bool,
    sport: str,
    target_kickoff: datetime,
    completed_matches: list[MatchRecord],
    standings: dict[str, TeamStanding],
) -> RecentProcessProfile:
    """
    Evaluates:
      1. Opponent-Adjusted Last-5 Form (weighting results by opponent's live table percentile)
      2. Underlying Shot / Territory / Pre-4Q Process Dominance
      3. Mirage Streak Detector (e.g. winning/drawing while getting outshot 6-18 and 6-15, or OT luck)
      4. Last-Match Physical Siege / OT / Emotional Upset Letdown Tax
    """
    team_games = [
        m for m in completed_matches
        if (m.home_canonical == team_canonical or m.away_canonical == team_canonical)
        and m.home_score is not None and m.away_score is not None
        and m.kickoff_utc < target_kickoff
    ]
    team_games.sort(key=lambda m: m.kickoff_utc)

    if not team_games:
        return RecentProcessProfile(team_canonical, 0, 0.0, 0.0, 0.50, 0.0, 0.0, 0.0, None)

    # Season + recent Shot/SOG/Half dominance
    shot_shares: list[float] = []
    recent_shot_shares: list[float] = []
    half_margins: list[float] = []

    for idx, m in enumerate(team_games):
        as_h = (m.home_canonical == team_canonical)
        sf = m.home_shots if as_h else m.away_shots
        sa = m.away_shots if as_h else m.home_shots
        if sf is None or sa is None:
            # Fallback to SoT / NHL SOG when total shots absent
            sf = m.home_sot if as_h else m.away_sot
            sa = m.away_sot if as_h else m.home_sot

        if sf is not None and sa is not None and (sf + sa) > 0:
            sh = float(sf) / float(sf + sa)
            shot_shares.append(sh)
            if idx >= max(0, len(team_games) - 5):
                recent_shot_shares.append(sh)

        hp1 = m.home_p1 if as_h else m.away_p1
        ap1 = m.away_p1 if as_h else m.home_p1
        if hp1 is not None and ap1 is not None:
            half_margins.append(float(hp1 - ap1))

    avg_sh = statistics.mean(shot_shares) if shot_shares else 0.50
    rec_sh = statistics.mean(recent_shot_shares) if recent_shot_shares else avg_sh
    blended_sh = 0.55 * rec_sh + 0.45 * avg_sh

    # Process dominance in [-1, +1]
    if shot_shares:
        proc_dom = max(-1.0, min(1.0, (blended_sh - 0.50) * 5.0))
    elif half_margins:
        scale = 8.0 if sport == "basketball" else 1.2
        proc_dom = max(-1.0, min(1.0, statistics.mean(half_margins[-6:]) / scale))
    else:
        proc_dom = 0.0

    # Last 5 games: Opponent-Adjusted Form & Mirage / Coiled-Spring Detection
    last5 = team_games[-5:]
    raw_pts = 0
    adj_scores: list[float] = []
    mirage_events = 0.0
    unlucky_events = 0.0
    ot_wins_last5 = 0
    reg_wins_last5 = 0

    for m in last5:
        as_h = (m.home_canonical == team_canonical)
        opp_c = m.away_canonical if as_h else m.home_canonical
        opp_st = standings.get(opp_c)
        opp_pct = opp_st.percentile if opp_st else 0.50

        gf = int(m.home_score if as_h else m.away_score)  # type: ignore[arg-type]
        ga = int(m.away_score if as_h else m.home_score)  # type: ignore[arg-type]

        sf = (m.home_shots if as_h else m.away_shots)
        sa = (m.away_shots if as_h else m.home_shots)
        if sf is None or sa is None:
            sf = (m.home_sot if as_h else m.away_sot)
            sa = (m.away_sot if as_h else m.home_sot)
        game_sh = (float(sf) / float(sf + sa)) if (sf is not None and sa is not None and (sf + sa) > 0) else None

        if gf > ga:
            raw_pts += 3 if sport == "soccer" else 2
            # Beating a top opponent (+0.95) vs beating bottom opponent (+0.32)
            val = 0.28 + 0.72 * opp_pct
            if m.went_overtime and sport in ("hockey", "basketball"):
                ot_wins_last5 += 1
                val *= 0.65  # Discount OT coin-flip wins
            else:
                reg_wins_last5 += 1
            adj_scores.append(val)

            # Check if this win was a MIRAGE ESCAPE (battered on shots!)
            if game_sh is not None and game_sh <= 0.39:
                mirage_events += 1.25
            elif game_sh is not None and game_sh <= 0.44:
                mirage_events += 0.60
        elif gf == ga:
            raw_pts += 1
            # Drawing vs #1 is positive (+0.35); drawing vs #23 is negative (-0.25)
            adj_scores.append((opp_pct - 0.45) * 0.75)
            if game_sh is not None and game_sh <= 0.37:
                mirage_events += 0.75
            elif game_sh is not None and game_sh >= 0.62:
                unlucky_events += 0.80
        else:
            # Losing away to #1 (-0.22) vs losing to #22 (-0.95)
            venue_forgiveness = 0.15 if not as_h else 0.0
            adj_scores.append(-max(0.18, (1.05 - opp_pct * 0.78) - venue_forgiveness))
            if game_sh is not None and game_sh >= 0.59:
                unlucky_events += 1.0
            elif m.went_overtime and sport in ("hockey", "basketball"):
                unlucky_events += 0.45

    # Also check last 3 venue-specific matches for venue mirage (catches Colchester's last 2 home games: 6-18 & 6-15!)
    venue_games = [
        m for m in team_games
        if (m.home_canonical == team_canonical if is_home_today else m.away_canonical == team_canonical)
    ][-3:]
    for vm in venue_games:
        as_h = (vm.home_canonical == team_canonical)
        gf = int(vm.home_score if as_h else vm.away_score)  # type: ignore[arg-type]
        ga = int(vm.away_score if as_h else vm.home_score)  # type: ignore[arg-type]
        sf = vm.home_shots if as_h else vm.away_shots
        sa = vm.away_shots if as_h else vm.home_shots
        if sf is not None and sa is not None and (sf + sa) > 0:
            v_sh = float(sf) / float(sf + sa)
            if gf >= ga and v_sh <= 0.38:
                mirage_events += 0.90

    if sport == "hockey" and ot_wins_last5 >= 2 and reg_wins_last5 == 0:
        mirage_events += 1.0

    opp_adj = statistics.mean(adj_scores) if adj_scores else 0.0
    mirage = min(1.0, mirage_events / 2.4)
    unlucky = min(1.0, unlucky_events / 2.0)

    # Last-Match Physical Siege / Overtime / Emotional Upset Letdown Tax
    last_m = team_games[-1]
    days_since = (target_kickoff - last_m.kickoff_utc).total_seconds() / 86400.0
    tax = 0.0
    if days_since <= 6.5:
        as_h = (last_m.home_canonical == team_canonical)
        gf = int(last_m.home_score if as_h else last_m.away_score)  # type: ignore[arg-type]
        ga = int(last_m.away_score if as_h else last_m.home_score)  # type: ignore[arg-type]
        sf = last_m.home_shots if as_h else last_m.away_shots
        sa = last_m.away_shots if as_h else last_m.home_shots
        if sf is not None and sa is not None and (sf + sa) > 0:
            last_sh = float(sf) / float(sf + sa)
            if last_sh <= 0.35:
                tax += 0.18  # Exhausting 90-minute defensive siege in previous game!

        if last_m.went_overtime and days_since <= (2.3 if sport == "tennis" else 3.5):
            tax += 0.18 if sport == "tennis" else 0.16

        # Emotional Upset Letdown: Bottom-half team just beat a Top-30% opponent by 1 goal/tight margin
        my_st = standings.get(team_canonical)
        opp_c = last_m.away_canonical if as_h else last_m.home_canonical
        opp_st = standings.get(opp_c)
        if my_st and opp_st and my_st.percentile <= 0.45 and opp_st.percentile >= 0.70 and gf > ga:
            tax += 0.20

    note: str | None = None
    if mirage >= 0.45:
        note = "Recent results flattered by lucky escapes despite getting outplayed on shots"
    elif proc_dom >= 0.25 and opp_adj >= 0.25:
        note = "Controlling recent games against quality opponents with strong shot pressure"

    return RecentProcessProfile(
        team_canonical=team_canonical,
        last5_raw_pts=raw_pts,
        opp_adj_form=round(opp_adj, 3),
        process_dominance=round(proc_dom, 3),
        avg_shot_share=round(blended_sh, 3),
        mirage_score=round(mirage, 3),
        unlucky_bounce_score=round(unlucky, 3),
        last_match_tax=round(min(0.45, tax), 3),
        summary_note=note,
    )


def detect_knockout_context(
    match: MatchRecord,
    completed_matches: list[MatchRecord],
) -> KnockoutContext:
    """
    Detects Playoff / Knockout games AND Two-Leg Tie 2nd-leg aggregate cushions
    (e.g. if today's Home Team already won Leg 1 away by >=2 goals within the last 12 days).
    """
    is_ko = getattr(match, "competition_phase", "regular_season") != "regular_season"
    win_start = match.kickoff_utc - timedelta(days=12)

    recent_h2h = [
        m for m in completed_matches
        if m.kickoff_utc >= win_start and m.kickoff_utc < match.kickoff_utc
        and {m.home_canonical, m.away_canonical} == {match.home_canonical, match.away_canonical}
        and m.home_score is not None and m.away_score is not None
    ]

    if not recent_h2h:
        return KnockoutContext(
            is_knockout=is_ko,
            is_second_leg=False,
            leg1_home_aggregate_lead=0,
            second_leg_cushion_trap=False,
            must_chase_deficit=False,
        )

    leg1 = recent_h2h[-1]
    # In Leg 1, if today's Home Team was Away, their aggregate lead entering today is (leg1.away_score - leg1.home_score)
    if leg1.away_canonical == match.home_canonical:
        lead = int(leg1.away_score or 0) - int(leg1.home_score or 0)
        is_second_leg = (match.sport in ("soccer", "basketball"))
    else:
        lead = int(leg1.home_score or 0) - int(leg1.away_score or 0)
        is_second_leg = is_ko

    cushion_threshold = 2 if match.sport == "soccer" else (8 if match.sport == "basketball" else 99)
    cushion_trap = is_second_leg and (lead >= cushion_threshold)
    must_chase = is_second_leg and (lead <= -1 if match.sport == "soccer" else lead <= -4)

    return KnockoutContext(
        is_knockout=is_ko or is_second_leg,
        is_second_leg=is_second_leg,
        leg1_home_aggregate_lead=lead,
        second_leg_cushion_trap=cushion_trap,
        must_chase_deficit=must_chase,
    )
