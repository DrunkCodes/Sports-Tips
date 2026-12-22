from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.db.models import MatchRecord, PublishedPick
from src.db.repository import Repository


def grade_pick_against_match(pick: PublishedPick, match: MatchRecord) -> tuple[str, float] | None:
    """
    Grade a published pick once its match is completed.
    Returns (result_str, profit_units) or None if score/stats required are missing.
    """
    if match.status != "completed" or match.home_score is None or match.away_score is None:
        return None

    hs = int(match.home_score)
    as_ = int(match.away_score)
    odds = float(pick.odds_decimal)
    stake = float(pick.stake_units)
    mcode = pick.market_code
    sel = pick.selection
    line = float(pick.line)

    # For Hockey 1X2 (Regulation Win) or Totals (Regular Time), reconstruct regulation score if OT occurred
    reg_hs, reg_as = hs, as_
    if match.sport == "hockey" and match.went_overtime:
        if match.home_p1 is not None and match.home_p2 is not None and match.home_p3 is not None:
            reg_hs = int(match.home_p1 + match.home_p2 + match.home_p3)
            reg_as = int((match.away_p1 or 0) + (match.away_p2 or 0) + (match.away_p3 or 0))
        else:
            # Standard OT/SO adds 1 goal to the final winner; regulation ended tied at min(hs, as_)
            tied = min(hs, as_)
            reg_hs, reg_as = tied, tied

    def win() -> tuple[str, float]:
        return ("WIN", stake * (odds - 1.0))

    def loss() -> tuple[str, float]:
        return ("LOSS", -stake)

    def push() -> tuple[str, float]:
        return ("PUSH", 0.0)

    if mcode == "1x2":
        gh, ga = (reg_hs, reg_as) if match.sport == "hockey" else (hs, as_)
        if sel == "home":
            return win() if gh > ga else loss()
        if sel == "draw":
            return win() if gh == ga else loss()
        if sel == "away":
            return win() if ga > gh else loss()

    elif mcode == "moneyline":
        if hs == as_:
            return push()
        if sel == "home":
            return win() if hs > as_ else loss()
        return win() if as_ > hs else loss()

    elif mcode == "dnb":
        # Soccer DNB pushes on draw; Hockey DNB/ML includes OT winner
        if hs == as_:
            return push()
        if sel == "home":
            return win() if hs > as_ else loss()
        return win() if as_ > hs else loss()

    elif mcode == "double_chance":
        if sel == "1x":
            return win() if hs >= as_ else loss()
        if sel == "x2":
            return win() if as_ >= hs else loss()

    elif mcode == "team_total_home":
        if hs > line:
            return win() if sel == "over" else loss()
        if hs < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode == "team_total_away":
        if as_ > line:
            return win() if sel == "over" else loss()
        if as_ < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode == "btts":
        both_scored = (hs > 0 and as_ > 0)
        if sel == "yes":
            return win() if both_scored else loss()
        return win() if not both_scored else loss()

    elif mcode == "total":
        if match.sport == "tennis":
            # Tennis Total Games is stored in home_p1/away_p1 (home_score/away_score store sets)
            if match.home_p1 is None or match.away_p1 is None:
                return None
            tot = float(match.home_p1 + match.away_p1)
        else:
            tot = float(hs + as_)
        if tot > line:
            return win() if sel == "over" else loss()
        if tot < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode in ("corners_home", "corners_away"):
        side_cor = match.home_corners if mcode == "corners_home" else match.away_corners
        if side_cor is None:
            return None
        sc_f = float(side_cor)
        if sc_f > line:
            return win() if sel == "over" else loss()
        if sc_f < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode == "corners_total":
        if match.home_corners is None or match.away_corners is None:
            return None
        tc = float(match.home_corners + match.away_corners)
        if tc > line:
            return win() if sel == "over" else loss()
        if tc < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode == "cards_total":
        h_cd = getattr(match, "home_cards", None)
        a_cd = getattr(match, "away_cards", None)
        if h_cd is None or a_cd is None:
            return None
        t_cd = float(h_cd + a_cd)
        if t_cd > line:
            return win() if sel == "over" else loss()
        if t_cd < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode in ("cards_home", "cards_away"):
        side_cd = getattr(match, "home_cards" if mcode == "cards_home" else "away_cards", None)
        if side_cd is None:
            return None
        sc = float(side_cd)
        if sc > line:
            return win() if sel == "over" else loss()
        if sc < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode == "q1_total":
        hq1 = getattr(match, "home_q1", None)
        aq1 = getattr(match, "away_q1", None)
        if hq1 is None or aq1 is None:
            return None
        tq1 = float(hq1 + aq1)
        if tq1 > line:
            return win() if sel == "over" else loss()
        if tq1 < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode == "h1_total":
        if match.home_p1 is None or match.away_p1 is None:
            return None
        th1 = float(match.home_p1 + match.away_p1)
        if th1 > line:
            return win() if sel == "over" else loss()
        if th1 < line:
            return win() if sel == "under" else loss()
        return push()

    elif mcode in ("h1_spread", "q1_spread"):
        if mcode == "h1_spread":
            if match.home_p1 is None or match.away_p1 is None:
                return None
            p_diff = float(match.home_p1 - match.away_p1) if sel == "home" else float(match.away_p1 - match.home_p1)
        else:
            hq1 = getattr(match, "home_q1", None)
            aq1 = getattr(match, "away_q1", None)
            if hq1 is None or aq1 is None:
                return None
            p_diff = float(hq1 - aq1) if sel == "home" else float(aq1 - hq1)
        adj = p_diff + line
        return win() if adj > 0 else (loss() if adj < 0 else push())

    elif mcode in ("1up", "2up"):
        target_lead = 1 if mcode == "1up" else 2
        for_home = (sel == "home")
        my_ft = hs if for_home else as_
        opp_ft = as_ if for_home else hs
        exact_max_lead = match.max_home_lead if for_home else match.max_away_lead

        # 1. For 2UP, ANY full-time win also settles as WON (even 1-0 or 2-1)!
        if mcode == "2up" and my_ft > opp_ft:
            return win()
        # 2. For 1UP, ANY full-time win guarantees the team held at least a +1 lead!
        if mcode == "1up" and my_ft > opp_ft:
            return win()

        # 3. Exact goal-by-goal timeline lead when recorded (e.g. OpenLigaDB goals[])
        if exact_max_lead is not None:
            return win() if exact_max_lead >= target_lead else loss()

        # 4. Deterministic bounds from Half-Time + Full-Time splits
        if my_ft < target_lead:
            return loss()

        my_ht = match.home_p1 if for_home else match.away_p1
        opp_ht = match.away_p1 if for_home else match.home_p1
        if my_ht is not None and opp_ht is not None:
            ht_lead = int(my_ht) - int(opp_ht)
            if ht_lead >= target_lead:
                return win()
            # Check maximum mathematically possible lead in 2nd Half if all our 2H goals came before opponent's 2H goals
            my_2h = max(0, my_ft - int(my_ht))
            max_possible_2h_lead = ht_lead + my_2h
            if max_possible_2h_lead < target_lead:
                return loss()

        return None

    elif mcode == "set_spread":
        diff = float(hs - as_) if sel == "home" else float(as_ - hs)
        adj = diff + line
        if adj > 0:
            return win()
        if adj < 0:
            return loss()
        return push()

    elif mcode == "spread":
        diff = float(hs - as_) if sel == "home" else float(as_ - hs)
        # Handle Asian quarter-lines (-0.25, +0.25, -0.75, +0.75)
        if abs(line % 0.5) == 0.25:
            l1 = line - 0.25
            l2 = line + 0.25
            p1 = (stake / 2.0) * (odds - 1.0) if (diff + l1) > 0 else (0.0 if (diff + l1) == 0 else -(stake / 2.0))
            p2 = (stake / 2.0) * (odds - 1.0) if (diff + l2) > 0 else (0.0 if (diff + l2) == 0 else -(stake / 2.0))
            net = p1 + p2
            res = "WIN" if net > 0 else ("LOSS" if net < 0 else "PUSH")
            return (res, net)

        adj = diff + line
        if adj > 0:
            return win()
        if adj < 0:
            return loss()
        return push()

    return None


def settle_pending_picks(repo: Repository) -> dict[str, Any]:
    open_picks = repo.get_unsettled_published_picks()
    settled_items: list[dict[str, Any]] = []

    for pick in open_picks:
        match = repo.get_match_by_key(pick.match_key)
        if not match:
            continue
        graded = grade_pick_against_match(pick, match)
        if not graded:
            continue
        res_str, prof = graded
        ot_tag = " (OT)" if (match.went_overtime and match.sport in ("hockey", "basketball")) else ""
        score_str = f"{match.home_score}-{match.away_score}{ot_tag}"
        repo.update_pick_settlement(pick.id, res_str, prof, score_str)
        if not pick.is_double_only:
            settled_items.append(
                {
                    "id": pick.id,
                    "home": pick.home_team,
                    "away": pick.away_team,
                    "league": pick.league_name,
                    "market": pick.market_label,
                    "odds": pick.odds_decimal,
                    "stake": pick.stake_units,
                    "result": res_str,
                    "profit": round(prof, 2),
                    "score": score_str,
                    "is_sportybet_special": bool(getattr(pick, "is_sportybet_special", False)),
                }
            )

    settled_doubles = repo.settle_open_doubles()
    repo.set_state("last_settle_utc", datetime.now(timezone.utc).isoformat())
    return {
        "settled_singles": settled_items,
        "settled_doubles_count": len(settled_doubles),
    }
