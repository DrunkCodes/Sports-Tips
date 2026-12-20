from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.bot.formatter import format_weekly_bankroll_report
from src.config import LeagueConfig
from src.db.models import MatchRecord, PublishedPick
from src.db.repository import Repository
from src.engine.context_nuances import (
    analyze_recent_process,
    build_league_standings,
    detect_knockout_context,
)
from src.engine.trust_score import (
    CandidatePick,
    _apply_progressive_ladder,
    _is_vetoed_by_psychology_or_process,
)
from src.engine.entropy import binary_shannon_entropy, consistency_pillar_score
from src.engine.logistics import TeamLogistics
from src.engine.probability import (
    simulate_basketball_probabilities,
    simulate_early_payout_markov,
    simulate_hockey_probabilities,
    simulate_soccer_probabilities,
)
from src.engine.regimes import LeaguePriors, TeamRegimeProfile
from src.engine.settlement import grade_pick_against_match
from src.ingest.odds_math import derive_dnb_from_1x2, devig_three_way, devig_two_way
from src.utils.team_matching import canonical_team_name, match_fixture_pair


def test_team_matching_aliases_and_fuzzy() -> None:
    assert canonical_team_name("1. FC Kaiserslautern") == canonical_team_name("Kaiserslautern")
    assert canonical_team_name("Sheff Wed") == canonical_team_name("Sheffield Wednesday FC")
    ok, score = match_fixture_pair("Hershey Bears", "Cleveland Monsters", "Hershey", "Cleveland")
    assert ok and score > 0.85


def test_odds_devig_and_dnb() -> None:
    pa, pb = devig_two_way(1.91, 1.91)
    assert abs(pa - 0.5) < 1e-4 and abs(pb - 0.5) < 1e-4

    ph, pd, pa3 = devig_three_way(2.0, 3.4, 3.8)
    assert abs((ph + pd + pa3) - 1.0) < 1e-4

    dh, da, pdh, pda = derive_dnb_from_1x2(2.0, 3.4, 3.8)
    assert dh < 2.0 and da > 2.2
    assert abs((pdh + pda) - 1.0) < 1e-4


def test_entropy_and_consistency_gate() -> None:
    assert abs(binary_shannon_entropy(0.5) - 1.0) < 1e-4
    assert binary_shannon_entropy(0.85) < 0.65

    pts_good, ok_good = consistency_pillar_score(0.82, 12, team_cv=0.42, league_median_cv=0.55)
    assert ok_good and pts_good >= 22

    _, ok_chaotic = consistency_pillar_score(0.55, 10, team_cv=0.95, league_median_cv=0.50)
    assert not ok_chaotic


def test_probability_simulators() -> None:
    s_priors = LeaguePriors("soccer", 200, 1.45, 1.12, 2.57, 1.6, 1.7, 0.58, 5.4, 4.3)
    h_prof = TeamRegimeProfile("metz", 16, 8, 0.9, 1, 1.85, 0.85, 0.45, 0.55, 0.95, 0.15, 0.65, 0.50, 0.85, 0.62, 6.2, 3.8, 0.1)
    a_prof = TeamRegimeProfile("bastia", 16, 8, -0.7, 3, 0.85, 1.75, 0.50, 0.48, 1.55, 0.52, 0.20, 0.55, 0.35, 0.15, 3.9, 5.9, -0.2)
    fresh = TeamLogistics(140.0, 1, 1, 1, 0, 0.0, False, False, 0.0)
    tired = TeamLogistics(64.0, 2, 2, 3, 2, 720.0, False, False, 0.68)

    sim_s = simulate_soccer_probabilities(s_priors, h_prof, a_prof, fresh, tired)
    assert 0.999 <= (sim_s["p_home_1x2"] + sim_s["p_draw_1x2"] + sim_s["p_away_1x2"]) <= 1.001
    assert sim_s["p_home_o15"] > 0.50
    assert sim_s["p_home_dnb"] > 0.68

    hk_priors = LeaguePriors("hockey", 200, 3.2, 2.8, 6.0, 2.3, 2.5, 0.40, 0.0, 0.0)
    hk_h = TeamRegimeProfile("hershey", 20, 10, 0.9, 1, 3.65, 2.35, 0.35, 0.45, 0.95, 0.10, 0.70, 0.45, 0.75, 0.60, 0.0, 0.0, 0.1)
    hk_a = TeamRegimeProfile("utica", 20, 10, -0.8, 3, 2.45, 3.70, 0.38, 0.40, 1.48, 0.25, 0.35, 0.40, 0.35, 0.22, 0.0, 0.0, -0.1)
    bus_3in3 = TeamLogistics(21.0, 3, 3, 4, 3, 850.0, True, True, 0.95)
    sim_hk = simulate_hockey_probabilities(hk_priors, hk_h, hk_a, fresh, bus_3in3)
    assert sim_hk["p_home_dnb"] > sim_hk["p_home_1x2"] > 0.55

    bb_priors = LeaguePriors("basketball", 200, 76.0, 72.0, 148.0, 15.0, 11.5, 0.11, 0.0, 0.0)
    bb_h = TeamRegimeProfile("akron", 14, 7, 6.5, 1, 78.0, 68.0, 0.09, 0.66, 0.98, 0.0, 0.0, 0.65, 0.85, 0.85, 0.0, 0.0, 0.2)
    bb_a = TeamRegimeProfile("ohio", 14, 7, -4.0, 3, 70.0, 77.0, 0.10, 0.64, 1.35, 0.0, 0.0, 0.60, 0.30, 0.30, 0.0, 0.0, 1.5)
    sim_bb = simulate_basketball_probabilities(bb_priors, bb_h, bb_a, fresh, tired)
    assert sim_bb["prob_home_spread"](-4.5) > 0.55
    assert sim_bb["prob_total_under"](152.5) > 0.55


def test_settlement_grading_including_quarter_lines_and_hockey_ot() -> None:
    now = datetime.now(timezone.utc)
    # 1. Soccer Asian Handicap -0.25 on a 1-1 draw -> half push, half loss (-0.5 * stake)
    m_draw = MatchRecord(
        match_key="t1", sport="soccer", league_id="eng_champ", league_name="Champ",
        kickoff_utc=now, status="completed", home_team="A", away_team="B",
        home_canonical="a", away_canonical="b", home_score=1, away_score=1, went_overtime=False,
    )
    p_ah = PublishedPick(
        pick_date="2026-12-20", match_key="t1", sport="soccer", league_id="eng_champ",
        league_name="Champ", tier="non_major", kickoff_utc=now, home_team="A", away_team="B",
        market_label="A -0.25", market_code="spread", selection="home", line=-0.25,
        odds_decimal=1.90, min_playable_odds=1.80, fair_prob=0.58, market_prob=0.52,
        ev_percent=10.2, trust_score=78, consistency_score=28, catalyst_score=28, value_score=22,
        stake_units=1.0, tier_label="Tier A",
    )
    res, prof = grade_pick_against_match(p_ah, m_draw)  # type: ignore[misc]
    assert res == "LOSS" and abs(prof - (-0.5)) < 1e-4

    # 2. Hockey Regulation Win (1x2) loses if home wins in Overtime (4-3 OT -> 3-3 Reg)
    m_ot = MatchRecord(
        match_key="t2", sport="hockey", league_id="ahl", league_name="AHL",
        kickoff_utc=now, status="completed", home_team="Hershey", away_team=" Utica",
        home_canonical="hershey", away_canonical="utica", home_score=4, away_score=3, went_overtime=True,
    )
    p_reg = PublishedPick(
        pick_date="2026-12-20", match_key="t2", sport="hockey", league_id="ahl",
        league_name="AHL", tier="non_major", kickoff_utc=now, home_team="Hershey", away_team="Utica",
        market_label="Hershey Reg Win", market_code="1x2", selection="home", line=0.0,
        odds_decimal=1.85, min_playable_odds=1.75, fair_prob=0.58, market_prob=0.53,
        ev_percent=7.3, trust_score=80, consistency_score=29, catalyst_score=30, value_score=21,
        stake_units=1.5, tier_label="Tier A",
    )
    res_reg, _ = grade_pick_against_match(p_reg, m_ot)  # type: ignore[misc]
    assert res_reg == "LOSS"

    # Whereas Hockey DNB / Moneyline wins on 4-3 OT!
    p_reg.market_code = "dnb"
    res_ml, prof_ml = grade_pick_against_match(p_reg, m_ot)  # type: ignore[misc]
    assert res_ml == "WIN" and abs(prof_ml - (1.5 * 0.85)) < 1e-4


def test_weekly_1000_bankroll_simulation_and_clean_template(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "sim_test.db")
    now = datetime.now(timezone.utc)

    # Day 1 (Monday): 2 picks -> 20% of 1,000 = 200 total (100 each). Both WIN @ 1.69 and 1.55 -> 800 + 169 + 155 = 1,124.00
    for idx, (mkey, odds) in enumerate([("m1", 1.69), ("m2", 1.55)]):
        p = repo.save_pick(
            {
                "pick_date": "2026-12-14",
                "match_key": mkey,
                "sport": "soccer",
                "league_id": "ger_bundesliga2",
                "league_name": "Germany 2. Bundesliga",
                "tier": "non_major",
                "kickoff_utc": now,
                "home_team": f"Home{idx}",
                "away_team": f"Away{idx}",
                "market_label": f"Home{idx} — Draw No Bet",
                "market_code": "dnb",
                "selection": "home",
                "line": 0.0,
                "odds_decimal": odds,
                "min_playable_odds": 1.45,
                "fair_prob": 0.72,
                "market_prob": 0.60,
                "ev_percent": 15.0,
                "trust_score": 79,
                "consistency_score": 28,
                "catalyst_score": 28,
                "value_score": 23,
                "stake_units": 1.5,
                "tier_label": "High Confidence",
                "reasons_json": '["Strong home record", "Visitors tired"]',
                "is_double_only": False,
                "status": "published",
            }
        )
        repo.update_pick_settlement(p.id, "WIN", 1.0, "2-0")

    # Day 2 (Tuesday): 2 picks -> 20% of 1,124 = 224.80 (112.40 each). One WIN @ 1.80, one PUSH -> 899.20 + 202.32 + 112.40 = 1,213.92
    p3 = repo.save_pick(
        {
            "pick_date": "2026-12-15",
            "match_key": "m3",
            "sport": "hockey",
            "league_id": "ahl",
            "league_name": "AHL",
            "tier": "non_major",
            "kickoff_utc": now,
            "home_team": "Hershey",
            "away_team": "Utica",
            "market_label": "Hershey — Win in Regular Time",
            "market_code": "1x2",
            "selection": "home",
            "line": 0.0,
            "odds_decimal": 1.80,
            "min_playable_odds": 1.65,
            "fair_prob": 0.65,
            "market_prob": 0.55,
            "ev_percent": 12.0,
            "trust_score": 81,
            "consistency_score": 29,
            "catalyst_score": 30,
            "value_score": 22,
            "stake_units": 1.5,
            "tier_label": "High Confidence",
            "reasons_json": "[]",
            "is_double_only": False,
            "status": "published",
        }
    )
    repo.update_pick_settlement(p3.id, "WIN", 1.2, "4-1")

    p4 = repo.save_pick(
        {
            "pick_date": "2026-12-15",
            "match_key": "m4",
            "sport": "soccer",
            "league_id": "eng_champ",
            "league_name": "England Championship",
            "tier": "non_major",
            "kickoff_utc": now,
            "home_team": "Leeds",
            "away_team": "Derby",
            "market_label": "Leeds — Draw No Bet",
            "market_code": "dnb",
            "selection": "home",
            "line": 0.0,
            "odds_decimal": 1.60,
            "min_playable_odds": 1.50,
            "fair_prob": 0.70,
            "market_prob": 0.62,
            "ev_percent": 10.0,
            "trust_score": 75,
            "consistency_score": 26,
            "catalyst_score": 27,
            "value_score": 22,
            "stake_units": 1.0,
            "tier_label": "Solid Pick",
            "reasons_json": "[]",
            "is_double_only": False,
            "status": "published",
        }
    )
    repo.update_pick_settlement(p4.id, "PUSH", 0.0, "1-1")

    sim = repo.simulate_weekly_bankroll("2026-12-14", "2026-12-20", 1000.0, 0.20, 0.08, 0.14)
    assert sim["wins"] == 3 and sim["losses"] == 0 and sim["pushes"] == 1
    assert sim["win_rate"] == 100.0
    # Day 1 (2 games => 14% = 70 each): 860 + 70*1.69 + 70*1.55 = 1,086.80
    # Day 2 (2 games => 14% = 76.076 each): 934.648 + 76.076*1.80 + 76.076 = 1,147.66
    assert abs(sim["ending_bankroll"] - 1147.66) < 0.05

    # Also add 1 settled SportyBet 1UP pick (1 game => 8% = 80 @ 1.73 -> 920 + 138.40 = 1,058.40)
    psb = repo.save_pick(
        {
            "pick_date": "2026-12-14",
            "match_key": "msb1",
            "sport": "soccer",
            "league_id": "tur_super",
            "league_name": "Turkey Super Lig",
            "tier": "non_major",
            "kickoff_utc": now,
            "home_team": "Trabzonspor",
            "away_team": "Kocaelispor",
            "market_label": "Trabzonspor — 2UP",
            "market_code": "2up",
            "selection": "home",
            "line": 0.0,
            "odds_decimal": 1.73,
            "min_playable_odds": 1.55,
            "fair_prob": 0.72,
            "market_prob": 0.56,
            "ev_percent": 24.0,
            "trust_score": 88,
            "consistency_score": 33,
            "catalyst_score": 25,
            "value_score": 30,
            "stake_units": 2.0,
            "tier_label": "Top Pick",
            "reasons_json": "[]",
            "is_double_only": False,
            "is_sportybet_special": True,
            "status": "published",
        }
    )
    repo.update_pick_settlement(psb.id, "WIN", 1.46, "2-0")

    sim2 = repo.simulate_weekly_bankroll("2026-12-14", "2026-12-20", 1000.0, 0.20, 0.08, 0.14)
    assert abs(sim2["sportybet_sim"]["ending_bankroll"] - 1058.40) < 0.05

    html_report = format_weekly_bankroll_report(sim2, is_final_weekly_post=True)
    assert "1,147.66" in html_report
    assert "1,058.40" in html_report
    assert "Max 8% per game" in html_report


def test_colchester_vs_fleetwood_mirage_and_playoff_hunger_veto() -> None:
    lg = LeagueConfig(
        id="eng_league2", name="England League Two", country="England",
        sport="soccer", tier="non_major", promotion_spots=3, playoff_cutoff=7, relegation_spots=2,
    )
    base_dt = datetime(2026, 10, 1, tzinfo=timezone.utc)
    matches: list[MatchRecord] = []

    # Create a 16-team synthetic table with >=10 games played so urgency zones activate
    teams = [f"team_{i}" for i in range(1, 15)] + ["fleetwood", "colchester"]
    mid_idx = 0
    for round_no in range(6):
        for i in range(0, len(teams), 2):
            h, a = teams[i], teams[i + 1]
            mid_idx += 1
            matches.append(
                MatchRecord(
                    match_key=f"g_{mid_idx}", sport="soccer", league_id="eng_league2",
                    league_name="League Two", kickoff_utc=base_dt + timedelta(days=round_no * 4),
                    status="completed", home_team=h, away_team=a, home_canonical=h, away_canonical=a,
                    home_score=2 if i < 8 else 1, away_score=0 if i < 8 else 1,
                    home_shots=14, away_shots=10,
                )
            )

    # Colchester last 2 home games: lucky 2-1 wins while getting crushed 6-18 and 6-15 on shots!
    for k, (opp, opp_sh) in enumerate([("team_3", 18), ("team_4", 15)], start=1):
        matches.append(
            MatchRecord(
                match_key=f"col_mirage_{k}", sport="soccer", league_id="eng_league2",
                league_name="League Two", kickoff_utc=base_dt + timedelta(days=30 + k * 4),
                status="completed", home_team="Colchester", away_team=opp,
                home_canonical="colchester", away_canonical=opp,
                home_score=2, away_score=1, home_shots=6, away_shots=opp_sh,
            )
        )

    # Fleetwood last 2 games: dominating shots 17-8 and 16-9
    for k, opp in enumerate(["team_9", "team_10"], start=1):
        matches.append(
            MatchRecord(
                match_key=f"fw_dom_{k}", sport="soccer", league_id="eng_league2",
                league_name="League Two", kickoff_utc=base_dt + timedelta(days=30 + k * 4),
                status="completed", home_team="Fleetwood", away_team=opp,
                home_canonical="fleetwood", away_canonical=opp,
                home_score=2, away_score=0, home_shots=17, away_shots=8,
            )
        )

    target_ko = base_dt + timedelta(days=42)
    standings = build_league_standings(lg, matches)
    col_proc = analyze_recent_process("colchester", True, "soccer", target_ko, matches, standings)
    fw_proc = analyze_recent_process("fleetwood", False, "soccer", target_ko, matches, standings)

    assert col_proc.mirage_score >= 0.45
    assert fw_proc.process_dominance > col_proc.process_dominance + 0.25

    today_match = MatchRecord(
        match_key="today_col_fw", sport="soccer", league_id="eng_league2",
        league_name="League Two", kickoff_utc=target_ko, status="scheduled",
        home_team="Colchester", away_team="Fleetwood",
        home_canonical="colchester", away_canonical="fleetwood",
    )
    ko_ctx = detect_knockout_context(today_match, matches)
    assert _is_vetoed_by_psychology_or_process(
        "home_control", standings.get("colchester"), standings.get("fleetwood"), col_proc, fw_proc, ko_ctx
    )


def test_two_leg_knockout_aggregate_cushion_veto() -> None:
    leg1_dt = datetime(2026, 12, 13, tzinfo=timezone.utc)
    leg2_dt = datetime(2026, 12, 20, tzinfo=timezone.utc)

    # Leg 1: Metz won 2-0 AWAY at Bastia 7 days ago
    leg1 = MatchRecord(
        match_key="ko_leg1", sport="soccer", league_id="fra_ligue2", league_name="Ligue 2",
        kickoff_utc=leg1_dt, status="completed", competition_phase="playoff_knockout",
        home_team="Bastia", away_team="Metz", home_canonical="bastia", away_canonical="metz",
        home_score=0, away_score=2,
    )
    # Leg 2 today: Metz at home holding a +2 goal cushion -> no need to win!
    leg2 = MatchRecord(
        match_key="ko_leg2", sport="soccer", league_id="fra_ligue2", league_name="Ligue 2",
        kickoff_utc=leg2_dt, status="scheduled", competition_phase="playoff_knockout",
        home_team="Metz", away_team="Bastia", home_canonical="metz", away_canonical="bastia",
    )
    ko_ctx = detect_knockout_context(leg2, [leg1])
    assert ko_ctx.is_second_leg and ko_ctx.leg1_home_aggregate_lead == 2 and ko_ctx.second_leg_cushion_trap

    dummy_proc = analyze_recent_process("metz", True, "soccer", leg2_dt, [leg1], {})
    assert _is_vetoed_by_psychology_or_process("home_control", None, None, dummy_proc, dummy_proc, ko_ctx)


def test_sportybet_1up_2up_markov_loophole_and_settlement() -> None:
    # 1. Verify Fast-Starter / Late-Collapser 1UP pricing loophole:
    # Both teams have IDENTICAL 90-min expected goals (1.35 vs 1.35),
    # but Home scores early in 1H (0.95) & fades in 2H (0.40), while Away wakes up in 2H (0.30 in 1H, 1.05 in 2H).
    fast_starter = simulate_early_payout_markov(lam_h1=0.95, lam_a1=0.30, lam_h2=0.40, lam_a2=1.05)
    flat_clock = simulate_early_payout_markov(lam_h1=0.675, lam_a1=0.675, lam_h2=0.675, lam_a2=0.675)

    assert fast_starter["p_home_1up"] > flat_clock["p_home_1up"] + 0.08
    assert fast_starter["p_home_1up"] > fast_starter["p_home_2up"]

    # 2. Verify 1UP & 2UP settlement rules:
    now = datetime.now(timezone.utc)
    # Match A: Home led 1-0 at Half-Time, collapsed to lose 1-2 at Full-Time -> Home 1UP STILL WINS!
    m_blown_1up = MatchRecord(
        match_key="ep1", sport="soccer", league_id="ger_bundesliga2", league_name="2. BL",
        kickoff_utc=now, status="completed", home_team="Kaiserslautern", away_team="Karlsruhe",
        home_canonical="kaiserslautern", away_canonical="karlsruhe",
        home_p1=1, away_p1=0, home_score=1, away_score=2,
    )
    p_1up = PublishedPick(
        pick_date="2026-12-20", match_key="ep1", sport="soccer", league_id="ger_bundesliga2",
        league_name="2. BL", tier="non_major", kickoff_utc=now, home_team="Kaiserslautern", away_team="Karlsruhe",
        market_label="Kaiserslautern — 1UP", market_code="1up", selection="home", line=0.0,
        odds_decimal=1.72, min_playable_odds=1.55, fair_prob=0.68, market_prob=0.55,
        ev_percent=16.9, trust_score=78, consistency_score=26, catalyst_score=28, value_score=24,
        stake_units=1.5, tier_label="High Confidence",
    )
    res1, _ = grade_pick_against_match(p_1up, m_blown_1up)  # type: ignore[misc]
    assert res1 == "WIN"

    # Match B: Home trailed 0-1 at HT and equalized 1-1 at FT -> Home never led -> Home 1UP LOSES!
    m_never_led = MatchRecord(
        match_key="ep2", sport="soccer", league_id="ger_bundesliga2", league_name="2. BL",
        kickoff_utc=now, status="completed", home_team="Kaiserslautern", away_team="Karlsruhe",
        home_canonical="kaiserslautern", away_canonical="karlsruhe",
        home_p1=0, away_p1=1, home_score=1, away_score=1,
    )
    res2, _ = grade_pick_against_match(p_1up, m_never_led)  # type: ignore[misc]
    assert res2 == "LOSS"

    # Match C: Home led 2-0 at HT and blew it 2-2 at FT -> Home 2UP STILL WINS!
    m_blown_2up = MatchRecord(
        match_key="ep3", sport="soccer", league_id="ger_bundesliga2", league_name="2. BL",
        kickoff_utc=now, status="completed", home_team="Kaiserslautern", away_team="Karlsruhe",
        home_canonical="kaiserslautern", away_canonical="karlsruhe",
        home_p1=2, away_p1=0, home_score=2, away_score=2,
    )
    p_1up.market_code = "2up"
    res3, _ = grade_pick_against_match(p_1up, m_blown_2up)  # type: ignore[misc]
    assert res3 == "WIN"


def test_progressive_ladders_and_corners_cards_q1_h1_grading() -> None:
    now = datetime.now(timezone.utc)
    dummy_match = MatchRecord(
        match_key="dm", sport="soccer", league_id="eng_champ", league_name="Champ",
        kickoff_utc=now, status="completed", home_team="A", away_team="B",
        home_canonical="a", away_canonical="b",
        home_score=2, away_score=1, home_corners=7, away_corners=5, home_cards=3, away_cards=2,
        home_q1=28, away_q1=24, home_p1=55, away_p1=48,
    )

    def mk_cand(ts: int) -> CandidatePick:
        return CandidatePick(
            match=dummy_match, market_label="X", market_code="dnb", selection="home",
            line=0.0, odds_decimal=1.75, min_playable_odds=1.60, fair_prob=0.65,
            market_prob=0.55, ev_percent=12.0, trust_score=ts, consistency_score=25,
            catalyst_score=25, value_score=ts - 50, stake_units=1.0, tier_label="Solid Pick", reasons=[],
        )

    # Scores [81, 75, 73, 72] against ladder [71, 74, 77, 80]:
    # #1 (81 >= 71) OK, #2 (75 >= 74) OK, #3 (73 < 77) REJECTED!
    pool = [mk_cand(81), mk_cand(75), mk_cand(73), mk_cand(72)]
    chosen = _apply_progressive_ladder(pool, [71, 74, 77, 80, 84, 88])
    assert [c.trust_score for c in chosen] == [81, 75]

    # Verify corners_total (7+5=12 > 10.5), cards_total (3+2=5 > 4.5), q1_total (28+24=52 < 54.5), h1_total (55+48=103 < 108.5)
    for mcode, sel, line in [
        ("corners_total", "over", 10.5),
        ("cards_total", "over", 4.5),
        ("cards_home", "over", 2.5),
        ("cards_away", "over", 1.5),
        ("q1_total", "under", 54.5),
        ("h1_total", "under", 108.5),
    ]:
        pk = PublishedPick(
            pick_date="2026-12-20", match_key="dm", sport="soccer", league_id="eng_champ",
            league_name="Champ", tier="non_major", kickoff_utc=now, home_team="A", away_team="B",
            market_label=mcode, market_code=mcode, selection=sel, line=line,
            odds_decimal=1.85, min_playable_odds=1.70, fair_prob=0.60, market_prob=0.52,
            ev_percent=11.0, trust_score=76, consistency_score=25, catalyst_score=26, value_score=25,
            stake_units=1.0, tier_label="Solid Pick",
        )
        res, _ = grade_pick_against_match(pk, dummy_match)  # type: ignore[misc]
        assert res == "WIN"
