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


def test_kambi_nba_betoffers_do_not_overwrite_moneyline_and_filter_youth_women(tmp_path: Path) -> None:
    from src.ingest.kambi_odds import _match_kambi_league, _parse_kambi_bet_offers

    repo = Repository(tmp_path / "kambi_test.db")
    bet_offers = [
        {
            "criterion": {"englishLabel": "Moneyline - Including Overtime"},
            "betOfferType": {"englishName": "Match"},
            "outcomes": [
                {"type": "OT_ONE", "status": "OPEN", "odds": 1220},
                {"type": "OT_TWO", "status": "OPEN", "odds": 4200},
            ],
        },
        {
            "criterion": {"englishLabel": "Point Spread - Including Overtime"},
            "betOfferType": {"englishName": "Handicap"},
            "outcomes": [
                {"type": "OT_ONE", "status": "OPEN", "line": -10500, "odds": 2600},
                {"type": "OT_TWO", "status": "OPEN", "line": 10500, "odds": 1470},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Points - Including Overtime"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 214500, "odds": 1900},
                {"type": "OT_UNDER", "status": "OPEN", "line": 214500, "odds": 1910},
            ],
        },
    ]
    saved = _parse_kambi_bet_offers(repo, "nba_magic_kings", "basketball", bet_offers)
    assert saved == 6
    odds = {(o.market_code, o.selection, o.line): o.odds_decimal for o in repo.get_odds_for_match("nba_magic_kings")}
    assert odds[("moneyline", "home", 0.0)] == 1.22
    assert odds[("moneyline", "away", 0.0)] == 4.20
    assert odds[("spread", "home", -10.5)] == 2.60
    assert odds[("spread", "away", 10.5)] == 1.47
    assert odds[("total", "over", 214.5)] == 1.90
    assert odds[("total", "under", 214.5)] == 1.91

    # Verify extreme Kambi-only corner alt lines (12.5 @ 3.00 / 1.32) are filtered while universal lines (11.5 @ 2.40 / 1.51) stay
    corner_offers = [
        {
            "criterion": {"englishLabel": "Total Corners"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 11500, "odds": 2400},
                {"type": "OT_UNDER", "status": "OPEN", "line": 11500, "odds": 1510},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Corners"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 12500, "odds": 3000},
                {"type": "OT_UNDER", "status": "OPEN", "line": 12500, "odds": 1320},
            ],
        },
    ]
    c_saved = _parse_kambi_bet_offers(repo, "rio_benfica", "soccer", corner_offers)
    assert c_saved == 2
    c_odds = {(o.market_code, o.selection, o.line): o.odds_decimal for o in repo.get_odds_for_match("rio_benfica")}
    assert ("corners_total", "under", 11.5) in c_odds
    assert ("corners_total", "under", 12.5) not in c_odds

    epl = LeagueConfig(
        id="eng_epl", name="England Premier League", country="England",
        sport="soccer", tier="major", kambi_terms=["Premier League"],
    )
    assert _match_kambi_league(
        {"group": "Premier League", "path": [{"englishName": "England"}], "homeName": "Everton U21", "awayName": "West Brom U21"},
        "soccer",
        [epl],
    ) is None
    assert _match_kambi_league(
        {"group": "Premier League", "path": [{"englishName": "England"}], "homeName": "Chelsea (W)", "awayName": "Arsenal (W)"},
        "soccer",
        [epl],
    ) is None
    assert _match_kambi_league(
        {"group": "Premier League", "path": [{"englishName": "England"}], "homeName": "Chelsea", "awayName": "Aston Villa"},
        "soccer",
        [epl],
    ) is epl


def test_trap_preview_deduplicates_matches() -> None:
    from src.bot.formatter import format_candidate_preview

    now = datetime.now(timezone.utc)
    m1 = MatchRecord(
        match_key="m_rio", sport="soccer", league_id="por_primeira", league_name="Liga Portugal",
        kickoff_utc=now, status="scheduled", home_team="Rio Ave", away_team="Benfica",
        home_canonical="rio ave", away_canonical="benfica",
    )
    m2 = MatchRecord(
        match_key="m_che", sport="soccer", league_id="eng_epl", league_name="EPL",
        kickoff_utc=now, status="scheduled", home_team="Chelsea", away_team="Aston Villa",
        home_canonical="chelsea", away_canonical="aston villa",
    )
    traps = [
        CandidatePick(m1, "Under 10.5 Total Corners", "corners_total", "under", 10.5, 1.80, 1.40, 0.73, 0.51, 31.7, 81, 26, 25, 30, 1.5, "High Confidence", [], True),
        CandidatePick(m1, "Under 9.5 Total Corners", "corners_total", "under", 9.5, 2.25, 1.60, 0.64, 0.41, 43.4, 75, 20, 25, 30, 1.0, "Solid Pick", [], True),
        CandidatePick(m2, "Aston Villa — Over 2.5 Team Bookings (Cards)", "cards_away", "over", 2.5, 1.73, 1.37, 0.75, 0.55, 29.5, 71, 22, 19, 30, 1.0, "Solid Pick", [], True),
    ]
    preview = format_candidate_preview([], [], None, traps, "Africa/Lagos")
    assert preview.count("Rio Ave vs Benfica") == 1
    assert "Under 10.5 Total Corners" in preview
    assert "Chelsea vs Aston Villa" in preview


def test_league_dna_season_phase_and_clv_tracking(tmp_path: Path) -> None:
    from src.config import load_leagues_config
    from src.engine.clv import compute_clv_percent
    from src.engine.league_intelligence import compute_season_phase, load_league_profiles

    leagues = load_leagues_config()
    by_id = {lg.id: lg for lg in leagues}
    # Dead ESPN-blocked leagues disabled; high-data FDUK leagues enabled
    assert by_id["ned_eredivisie"].enabled and by_id["ned_eredivisie"].fduk_code == "N1"
    assert by_id["sco_prem"].enabled and by_id["sco_prem"].fduk_code == "SC0"
    assert by_id["gre_super"].enabled and by_id["gre_super"].fduk_code == "G1"
    assert by_id["fin_liiga"].enabled and by_id["swe_shl"].enabled and by_id["swe_allsvenskan"].enabled
    assert not by_id["ncaab_mid_major"].enabled

    profiles = load_league_profiles(leagues)
    # EPL restricts to derivatives/1UP; Eredivisie blocks blind Under locks; EuroLeague has stronger home court than NBA
    assert profiles["eng_epl"].is_market_permitted("cards_away", "away_cards_psych")
    assert not profiles["eng_epl"].is_market_permitted("dnb", "home_control")
    assert not profiles["ned_eredivisie"].is_market_permitted("total", "lock_under")
    assert profiles["ned_eredivisie"].is_market_permitted("dnb", "home_control")
    assert profiles["euroleague_domestic"].home_advantage_mult > profiles["nba"].home_advantage_mult

    # Season-phase detection: Early season vs Winter Congestion vs Post-Break Rust
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    early_ctx = compute_season_phase(profiles["eng_champ"], [], now, base_shrinkage_k=4.0)
    assert early_ctx.phase == "EARLY_SEASON"
    assert early_ctx.effective_shrinkage_k > 5.0
    assert early_ctx.trust_adjustment < 0

    # Simulate 20 completed matches per team in Championship right before Dec 21 -> WINTER_CONGESTION
    comp_champ = [
        MatchRecord(
            match_key=f"c_{i}", sport="soccer", league_id="eng_champ", league_name="Champ",
            kickoff_utc=now - timedelta(days=2 + (i % 10)), status="completed",
            home_team="A", away_team="B", home_canonical="a", away_canonical="b",
            home_score=1, away_score=1,
        )
        for i in range(20)
    ]
    winter_ctx = compute_season_phase(profiles["eng_champ"], comp_champ, now, base_shrinkage_k=4.0)
    assert winter_ctx.phase == "WINTER_CONGESTION"
    assert winter_ctx.fatigue_scale > 1.2

    # CLV math & DB persistence
    clv_pos = compute_clv_percent(taken_odds=1.80, closing_implied_prob=0.60)
    assert abs(clv_pos - 8.0) < 1e-4

    repo = Repository(tmp_path / "clv_test.db")
    ko_soon = now + timedelta(minutes=20)
    p = repo.save_pick(
        {
            "pick_date": "2026-12-21", "match_key": "m_clv", "sport": "soccer",
            "league_id": "por_primeira", "league_name": "Liga Portugal", "tier": "non_major",
            "kickoff_utc": ko_soon, "home_team": "Rio Ave", "away_team": "Benfica",
            "market_label": "Under 11.5 Total Corners", "market_code": "corners_total",
            "selection": "under", "line": 11.5, "odds_decimal": 1.51, "min_playable_odds": 1.42,
            "fair_prob": 0.80, "market_prob": 0.614, "ev_percent": 22.1,
            "trust_score": 85, "consistency_score": 30, "catalyst_score": 25, "value_score": 30,
            "stake_units": 1.5, "tier_label": "High Confidence", "status": "published",
        }
    )
    due = repo.get_picks_needing_closing_line(now, min_minutes=5, max_minutes=35)
    assert len(due) == 1 and due[0].id == p.id

    repo.update_pick_closing_line(p.id, closing_odds=1.42, closing_implied_prob=0.68, clv_percent=compute_clv_percent(1.51, 0.68))
    assert repo.get_picks_needing_closing_line(now, min_minutes=5, max_minutes=35) == []
    repo.update_pick_settlement(p.id, "WIN", 0.765, "2-5")
    stats = repo.compute_stats_summary()
    assert stats["clv_tracked"] == 1
    assert stats["avg_clv_percent"] > 0
    assert stats["beat_closing_rate"] == 100.0


def test_phase2_knowledge_store_and_agent_tools(tmp_path: Path) -> None:
    from src.agent.knowledge_store import KnowledgeStore
    from src.agent.news_guard import _extract_json_object
    from src.agent.sports_agent import SportsAdminAgent
    from src.config import Settings, load_leagues_config, load_thresholds_config

    # 1. KnowledgeStore plain-Markdown persistence
    ks = KnowledgeStore(tmp_path / "knowledge")
    ks.append_league_note("por_primeira", "Benfica rotates heavily after Champions League away trips.", source="admin")
    assert "Benfica rotates heavily" in ks.read_league_notes("por_primeira")
    ks.append_lesson("Lowered corners floor", "Kept 1.42 floor for corners/cards to avoid Kambi-only lines.")
    assert "Lowered corners floor" in ks.read_lessons()

    # 2. News guard JSON extraction from fenced/grounded LLM output
    parsed = _extract_json_object('Here is the check:\n```json\n{"verdict": "STEP_DOWN", "note": "Star striker doubtful", "safer_suggestion": "Villa Over 1.5 Cards"}\n```')
    assert parsed is not None and parsed["verdict"] == "STEP_DOWN"

    # 3. SportsAdminAgent tools (inspect + manage_league_note + stage_pick_for_channel with DB & custom odds)
    repo = Repository(tmp_path / "agent_test.db")
    now = datetime.now(timezone.utc)
    m = repo.upsert_match(
        {
            "sport": "soccer", "league_id": "eng_epl", "league_name": "England Premier League",
            "tier": "major", "kickoff_utc": now + timedelta(hours=6), "status": "scheduled",
            "home_team": "Chelsea", "away_team": "Aston Villa", "source": "test",
        }
    )
    repo.upsert_odds(m.match_key, "sportybet_universal", "cards_away", "over", 2.5, 1.73, 0.546)

    settings = Settings(
        telegram_bot_token="123:test",
        telegram_channel_id=-100123,
        telegram_admin_id=999,
        gemini_api_key="",
        database_path=str(tmp_path / "agent_test.db"),
    )
    agent = SportsAdminAgent(repo, settings, load_leagues_config(), load_thresholds_config(), knowledge=ks)

    insp = agent._tool_inspect_match_options({"team_query": "Aston Villa"})
    assert insp["match"] == "Chelsea vs Aston Villa"
    assert insp["league_id"] == "eng_epl"
    assert len(insp["available_raw_odds_sample"]) == 1

    # Stage custom stepped-down pick (e.g. Aston Villa Over 1.5 Bookings @ 1.35 not in DB)
    staged_ids: list[int] = []
    res = agent._tool_stage_pick_for_channel(
        {
            "team_query": "Aston Villa",
            "market_code": "cards_away",
            "selection": "over",
            "line": 1.5,
            "market_label": "Aston Villa — Over 1.5 Team Bookings (Cards)",
            "custom_odds": 1.35,
            "reason_1": "Villa averages 2.5 away cards under heavy possession pressure.",
            "reason_2": "Stepped down from Over 2.5 for higher safety.",
        },
        staged_ids,
    )
    assert res["staged"] is True
    assert len(staged_ids) == 1
    saved_pick = repo.get_pick_by_id(staged_ids[0])
    assert saved_pick is not None and saved_pick.odds_decimal == 1.35 and saved_pick.status == "pending_review"


def test_phase3_harness_walk_forward_probe_overrides_and_rollback(tmp_path: Path) -> None:
    from src.agent.overrides import LearnedOverridesStore
    from src.agent.weekly_learner import (
        apply_stored_learning_proposal,
        generate_verified_learning_proposals,
    )
    from src.config import Settings, load_leagues_config, load_thresholds_config
    from src.engine.league_intelligence import load_league_profiles

    repo = Repository(tmp_path / "learn_test.db")
    base_dt = datetime(2026, 11, 1, 15, 0, tzinfo=timezone.utc)

    # 1. Small sample guardrail (<20 settled picks) -> MUST return 0 proposals (anti-overfitting!)
    for i in range(6):
        p = repo.save_pick(
            {
                "pick_date": f"2026-11-0{i+1}", "match_key": f"small_{i}", "sport": "soccer",
                "league_id": "eng_epl", "league_name": "EPL", "tier": "major",
                "kickoff_utc": base_dt + timedelta(days=i), "home_team": "A", "away_team": "B",
                "market_label": "Corners", "market_code": "corners_total", "selection": "over",
                "line": 9.5, "odds_decimal": 1.85, "min_playable_odds": 1.42, "fair_prob": 0.60,
                "market_prob": 0.52, "ev_percent": 11.0, "trust_score": 74, "consistency_score": 24,
                "catalyst_score": 25, "value_score": 25, "stake_units": 1.0, "tier_label": "Solid Pick",
                "status": "published",
            }
        )
        repo.update_pick_closing_line(p.id, 1.95, 0.49, -9.35)
        repo.update_pick_settlement(p.id, "LOSS", -1.0, "1-1")

    base_thresholds = load_thresholds_config(data_dir=tmp_path)
    perf_small, props_small = generate_verified_learning_proposals(repo, base_thresholds)
    assert perf_small["total_settled"] == 6 and props_small == []

    # 2. Build realistic 45-pick history: 25 winning por_primeira cards + 14 more losing eng_epl corners_total (20 total weak)
    for i in range(14):
        p = repo.save_pick(
            {
                "pick_date": f"2026-11-{10 + (i % 18):02d}", "match_key": f"bad_{i}", "sport": "soccer",
                "league_id": "eng_epl", "league_name": "EPL", "tier": "major",
                "kickoff_utc": base_dt + timedelta(days=8 + i * 2), "home_team": "A", "away_team": "B",
                "market_label": "Corners", "market_code": "corners_total", "selection": "over",
                "line": 9.5, "odds_decimal": 1.85, "min_playable_odds": 1.42, "fair_prob": 0.60,
                "market_prob": 0.52, "ev_percent": 11.0, "trust_score": 74, "consistency_score": 24,
                "catalyst_score": 25, "value_score": 25, "stake_units": 1.0, "tier_label": "Solid Pick",
                "status": "published",
            }
        )
        repo.update_pick_closing_line(p.id, 1.96, 0.48, -11.2)
        res = "WIN" if (i % 5 == 0) else "LOSS"
        repo.update_pick_settlement(p.id, res, 0.85 if res == "WIN" else -1.0, "1-1")

    for i in range(25):
        p = repo.save_pick(
            {
                "pick_date": f"2026-11-{1 + (i % 27):02d}", "match_key": f"good_{i}", "sport": "soccer",
                "league_id": "por_primeira", "league_name": "Liga Portugal", "tier": "non_major",
                "kickoff_utc": base_dt + timedelta(days=1 + i * 1.5), "home_team": "C", "away_team": "D",
                "market_label": "Cards", "market_code": "cards_away", "selection": "over",
                "line": 2.5, "odds_decimal": 1.80, "min_playable_odds": 1.42, "fair_prob": 0.68,
                "market_prob": 0.53, "ev_percent": 22.0, "trust_score": 81, "consistency_score": 26,
                "catalyst_score": 25, "value_score": 30, "stake_units": 1.0, "tier_label": "High Confidence",
                "status": "published",
            }
        )
        repo.update_pick_closing_line(p.id, 1.65, 0.59, 6.2)
        res = "WIN" if (i % 4 != 0) else "LOSS"
        repo.update_pick_settlement(p.id, res, 0.80 if res == "WIN" else -1.0, "2-1")

    perf, props = generate_verified_learning_proposals(repo, base_thresholds)
    assert perf["total_settled"] == 45
    assert len(props) >= 1
    block_prop = next(p for p in props if p.mutation["target_type"] == "block_league_market")
    assert block_prop.mutation["league_id"] == "eng_epl"
    assert block_prop.mutation["market_code"] == "corners_total"
    assert block_prop.probe.passed and block_prop.probe.oos_roi_after > block_prop.probe.oos_roi_before

    # 3. Apply stored proposal -> verify persistent override merges into LeagueDNA -> verify 1-tap rollback!
    import json
    repo.set_state(
        f"learning_proposal:{block_prop.proposal_id}",
        json.dumps({
            "proposal_id": block_prop.proposal_id,
            "title": block_prop.title,
            "summary": block_prop.summary,
            "mutation": block_prop.mutation,
            "lesson_note": block_prop.lesson_note,
            "probe_reason": block_prop.probe.reason,
        }),
    )
    settings = Settings(
        telegram_bot_token="123:test",
        telegram_channel_id=-100123,
        telegram_admin_id=999,
        database_path=str(tmp_path / "learn_test.db"),
    )
    ok, _msg = apply_stored_learning_proposal(repo, settings, base_thresholds, block_prop.proposal_id)
    assert ok

    leagues = load_leagues_config()
    updated_profiles = load_league_profiles(leagues, data_dir=tmp_path)
    assert not updated_profiles["eng_epl"].is_market_permitted("corners_total", "corners_territory")

    # Bounded threshold step check: requesting +10 jump must clamp to +2 max per cycle!
    ov_store = LearnedOverridesStore(tmp_path)
    ok_b, _ = ov_store.apply_mutation(
        {"target_type": "threshold", "key": "scoring.min_publish_trust_score", "new_value": 81},
        current_thresholds=base_thresholds,
    )
    assert ok_b
    merged_t = load_thresholds_config(data_dir=tmp_path)
    assert merged_t["scoring"]["min_publish_trust_score"] == base_thresholds["scoring"]["min_publish_trust_score"] + 2

    # Rollback reverts threshold mutation cleanly
    ok_rb, _ = ov_store.rollback_last()
    assert ok_rb
    reverted_t = load_thresholds_config(data_dir=tmp_path)
    assert reverted_t["scoring"]["min_publish_trust_score"] == base_thresholds["scoring"]["min_publish_trust_score"]


def test_tier1_expansion_tennis_handball_volleyball(tmp_path: Path) -> None:
    from src.config import load_leagues_config
    from src.engine.logistics import TeamLogistics
    from src.engine.probability import (
        simulate_handball_probabilities,
        simulate_tennis_probabilities,
        simulate_volleyball_probabilities,
    )
    from src.engine.regimes import TeamRegimeProfile, build_league_priors
    from src.ingest.kambi_odds import _match_kambi_league, _parse_kambi_bet_offers
    from src.ingest.tier1_sports_feeds import _infer_polish_season_dt
    from src.utils.team_matching import canonical_team_name

    # 1. All 4 Tier-1 expansion leagues load cleanly
    leagues = load_leagues_config()
    by_id = {lg.id: lg for lg in leagues}
    for lid in ("atp_tour", "wta_tour", "den_herreligaen", "pol_plusliga"):
        assert lid in by_id and by_id[lid].enabled

    # 2. Cross-provider Tennis player canonicalization (tennis-data.co.uk vs Kambi)
    assert canonical_team_name("De Minaur A.", sport="tennis") == "de minaur a"
    assert canonical_team_name("De Minaur, Alex", sport="tennis") == "de minaur a"
    assert canonical_team_name("Alex de Minaur", sport="tennis") == "de minaur a"
    assert canonical_team_name("Tiafoe F.", sport="tennis") == canonical_team_name("Frances Tiafoe", sport="tennis")
    assert canonical_team_name("Struff J.-L.", sport="tennis") == canonical_team_name("Jan-Lennard Struff", sport="tennis")

    # 3. Kambi Tennis matching allows WTA, skips doubles & ITF/Challenger; parses Set Handicap & Total Games
    tennis_lgs = [by_id["atp_tour"], by_id["wta_tour"]]
    assert _match_kambi_league(
        {"group": "WTA Madrid", "path": [{"englishName": "Tennis"}, {"englishName": "WTA"}], "homeName": "Swiatek, Iga", "awayName": "Sabalenka, Aryna"},
        "tennis",
        tennis_lgs,
    ) is by_id["wta_tour"]
    assert _match_kambi_league(
        {"group": "ATP Doubles", "path": [{"englishName": "Tennis"}, {"englishName": "ATP"}], "homeName": "Alcaraz/Nadal", "awayName": "Sinner/Berrettini"},
        "tennis",
        tennis_lgs,
    ) is None
    assert _match_kambi_league(
        {"group": "ITF M15 Antalya", "path": [{"englishName": "Tennis"}, {"englishName": "ITF Men"}], "homeName": "Smith, John", "awayName": "Doe, Jane"},
        "tennis",
        tennis_lgs,
    ) is None

    repo = Repository(tmp_path / "tier1_test.db")
    t_offers = [
        {
            "criterion": {"englishLabel": "Match Odds"},
            "betOfferType": {"englishName": "Match"},
            "outcomes": [
                {"type": "OT_ONE", "status": "OPEN", "odds": 1550},
                {"type": "OT_TWO", "status": "OPEN", "odds": 2550},
            ],
        },
        {
            "criterion": {"englishLabel": "Set Handicap"},
            "betOfferType": {"englishName": "Handicap"},
            "outcomes": [
                {"type": "OT_ONE", "status": "OPEN", "line": -1500, "odds": 2300},
                {"type": "OT_TWO", "status": "OPEN", "line": 1500, "odds": 1620},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Games"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 22500, "odds": 1880},
                {"type": "OT_UNDER", "status": "OPEN", "line": 22500, "odds": 1920},
            ],
        },
    ]
    assert _parse_kambi_bet_offers(repo, "atp_m1", "tennis", t_offers) == 6
    t_odds = {(o.market_code, o.selection, o.line): o.odds_decimal for o in repo.get_odds_for_match("atp_m1")}
    assert t_odds[("set_spread", "home", -1.5)] == 2.30
    assert t_odds[("set_spread", "away", 1.5)] == 1.62
    assert t_odds[("total", "over", 22.5)] == 1.88

    # 4. Neutral-court Tennis swapped-order settlement merge in Repository.upsert_match
    ko = datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)
    sched = repo.upsert_match({
        "sport": "tennis", "league_id": "atp_tour", "league_name": "ATP Tour Tennis",
        "tier": "non_major", "kickoff_utc": ko, "status": "scheduled",
        "home_team": "Sinner, Jannik", "away_team": "Tiafoe, Frances", "source": "kambi_schedule",
    })
    # tennis-data.co.uk later arrives with swapped home/away order (Tiafoe lost 0-2, games 7-12)
    merged = repo.upsert_match({
        "sport": "tennis", "league_id": "atp_tour", "league_name": "ATP Tour Tennis",
        "tier": "non_major", "kickoff_utc": ko, "status": "completed",
        "home_team": "Tiafoe F.", "away_team": "Sinner J.",
        "home_score": 0, "away_score": 2, "home_p1": 7, "away_p1": 12, "source": "tennis_data_uk",
    })
    assert merged.match_key == sched.match_key
    assert merged.home_score == 2 and merged.away_score == 0
    assert merged.home_p1 == 12 and merged.away_p1 == 7

    # 5. Grade Tennis set_spread (-1.5) & total games (Under 21.5 -> 12+7=19 WIN)
    p_set = PublishedPick(
        pick_date="2026-12-22", match_key=merged.match_key, sport="tennis", league_id="atp_tour",
        league_name="ATP Tour Tennis", tier="non_major", kickoff_utc=ko, home_team="Sinner, Jannik", away_team="Tiafoe, Frances",
        market_label="Sinner -1.5 Sets", market_code="set_spread", selection="home", line=-1.5,
        odds_decimal=2.10, min_playable_odds=1.80, fair_prob=0.55, market_prob=0.45,
        ev_percent=15.5, trust_score=78, consistency_score=26, catalyst_score=26, value_score=26,
        stake_units=1.0, tier_label="High Confidence",
    )
    assert grade_pick_against_match(p_set, merged)[0] == "WIN"  # type: ignore[index]
    p_set.market_code, p_set.selection, p_set.line = "total", "under", 21.5
    assert grade_pick_against_match(p_set, merged)[0] == "WIN"  # type: ignore[index]

    # 6. Polish PlusLiga date inference & all 3 probability models produce valid calibrated probabilities
    dt_pl = _infer_polish_season_dt("niedziela, 13 gru, 15:00", datetime(2026, 12, 22, tzinfo=timezone.utc))
    assert dt_pl is not None and dt_pl.year == 2026 and dt_pl.month == 12 and dt_pl.day == 13

    log_fresh = TeamLogistics(rest_hours=96.0, games_in_3d=1, games_in_4d=1, games_in_7d=1, consecutive_away=0, travel_km_7d=0.0, is_back_to_back=False, is_3_in_3_bus=False, fatigue_index=0.0)
    log_tired = TeamLogistics(rest_hours=20.0, games_in_3d=2, games_in_4d=3, games_in_7d=4, consecutive_away=2, travel_km_7d=400.0, is_back_to_back=True, is_3_in_3_bus=False, fatigue_index=0.45)

    def _prof(sc: float, con: float, h1s: float = 12.0, h1c: float = 10.0) -> TeamRegimeProfile:
        return TeamRegimeProfile(
            team_canonical="x", total_games=14, regime_games=10, strength_diff_per_game=sc - con, tier_rank=1,
            scored_shrunk=sc, conceded_shrunk=con, total_cv=0.14, lock_index=0.4, late_collapse_index=1.0,
            blank_rate=0.1, over15_scored_rate=0.65, under_regime_rate=0.45, win_or_draw_rate=0.80, win_reg_rate=0.72,
            corners_for_shrunk=0.0, corners_against_shrunk=0.0, hot_shooting_z=0.0, h1_scored_shrunk=h1s, h1_conceded_shrunk=h1c,
        )

    hb = simulate_handball_probabilities(build_league_priors("handball", []), _prof(32.0, 26.5), _prof(26.0, 30.5), log_fresh, log_tired)
    assert 0.65 < hb["p_home_dnb"] < 0.99 and abs((hb["p_home_1x2"] + hb["p_draw_1x2"] + hb["p_away_1x2"]) - 1.0) < 1e-4

    vb = simulate_volleyball_probabilities(build_league_priors("volleyball", []), _prof(2.5, 1.1), _prof(1.2, 2.3), log_fresh, log_tired)
    assert vb["p_home_ml"] > 0.70 and vb["p_home_plus15"] > vb["p_home_ml"] > vb["p_home_minus15"]

    tn = simulate_tennis_probabilities(build_league_priors("tennis", []), _prof(1.7, 0.6, 13.0, 8.5), _prof(0.9, 1.4, 9.5, 12.0), log_fresh, log_tired)
    assert tn["p_home_ml"] > 0.65 and tn["p_home_plus15"] > tn["p_home_ml"] > tn["p_home_minus15"]


def test_clv_vig_free_math_and_kambi_single_team_markets(tmp_path: Path) -> None:
    from src.engine.clv import compute_clv_percent
    from src.engine.logistics import TeamLogistics
    from src.engine.probability import (
        simulate_basketball_probabilities,
        simulate_handball_probabilities,
        simulate_hockey_probabilities,
        simulate_soccer_probabilities,
    )
    from src.engine.regimes import TeamRegimeProfile, build_league_priors
    from src.ingest.kambi_odds import _parse_kambi_bet_offers

    # 1. Vig-free CLV math: line steam 1.52 -> 1.47 MUST be positive; flat 1.85 -> 1.85 MUST be 0.0%
    assert compute_clv_percent(1.52, 0.626, closing_odds=1.47, opening_implied_prob=0.605) > 3.0
    assert compute_clv_percent(1.85, 0.50, closing_odds=1.85, opening_implied_prob=0.50) == 0.0
    assert compute_clv_percent(1.80, 0.49, closing_odds=1.95, opening_implied_prob=0.53) < -7.0

    # 2. Kambi actual-team-name parsing across Soccer, NBA Basketball, and Ice Hockey
    repo = Repository(tmp_path / "team_totals.db")
    soccer_offers = [
        {
            "criterion": {"englishLabel": "Total Goals by Aston Villa"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 1500, "odds": 1720},
                {"type": "OT_UNDER", "status": "OPEN", "line": 1500, "odds": 2100},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Goals by Leeds United"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 500, "odds": 1450},
                {"type": "OT_UNDER", "status": "OPEN", "line": 500, "odds": 2700},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Goals by Aston Villa - 1st Half"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 500, "odds": 1800},
                {"type": "OT_UNDER", "status": "OPEN", "line": 500, "odds": 1950},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Corners by Leeds United"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 3500, "odds": 1650},
                {"type": "OT_UNDER", "status": "OPEN", "line": 3500, "odds": 2150},
            ],
        },
    ]
    assert _parse_kambi_bet_offers(repo, "epl_av_lu", "soccer", soccer_offers, home_team="Aston Villa", away_team="Leeds United") == 6
    s_odds = {(o.market_code, o.selection, o.line): o.odds_decimal for o in repo.get_odds_for_match("epl_av_lu")}
    assert s_odds[("team_total_home", "over", 1.5)] == 1.72
    assert s_odds[("team_total_away", "over", 0.5)] == 1.45
    assert s_odds[("corners_away", "over", 3.5)] == 1.65
    assert ("team_total_home", "over", 0.5) not in s_odds  # 1st half properly excluded!

    nba_offers = [
        {
            "criterion": {"englishLabel": "Total Points by Atlanta Hawks - Including Overtime"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 115500, "odds": 1880},
                {"type": "OT_UNDER", "status": "OPEN", "line": 115500, "odds": 1920},
            ],
        },
        {
            "criterion": {"englishLabel": "Total Points by Detroit Pistons - Including Overtime"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 109500, "odds": 1900},
                {"type": "OT_UNDER", "status": "OPEN", "line": 109500, "odds": 1900},
            ],
        },
        {
            "criterion": {"englishLabel": "10+ Points Scored By The Player - Including Overtime"},
            "betOfferType": {"englishName": "Over/Under"},
            "outcomes": [
                {"type": "OT_OVER", "status": "OPEN", "line": 9500, "odds": 1500},
                {"type": "OT_UNDER", "status": "OPEN", "line": 9500, "odds": 2500},
            ],
        },
    ]
    assert _parse_kambi_bet_offers(repo, "nba_atl_det", "basketball", nba_offers, home_team="Atlanta Hawks", away_team="Detroit Pistons") == 4
    b_odds = {(o.market_code, o.selection, o.line): o.odds_decimal for o in repo.get_odds_for_match("nba_atl_det")}
    assert b_odds[("team_total_home", "over", 115.5)] == 1.88
    assert b_odds[("team_total_away", "under", 109.5)] == 1.90

    # 3. Single-team marginal probability functions work consistently across all 4 team sports
    log_ok = TeamLogistics(rest_hours=72.0, games_in_3d=1, games_in_4d=1, games_in_7d=2, consecutive_away=0, travel_km_7d=0.0, is_back_to_back=False, is_3_in_3_bus=False, fatigue_index=0.0)
    log_fat = TeamLogistics(rest_hours=22.0, games_in_3d=2, games_in_4d=3, games_in_7d=4, consecutive_away=3, travel_km_7d=600.0, is_back_to_back=True, is_3_in_3_bus=False, fatigue_index=0.45)

    def _p(sc: float, con: float) -> TeamRegimeProfile:
        return TeamRegimeProfile(
            team_canonical="t", total_games=14, regime_games=10, strength_diff_per_game=sc - con, tier_rank=1,
            scored_shrunk=sc, conceded_shrunk=con, total_cv=0.18, lock_index=0.45, late_collapse_index=1.0,
            blank_rate=0.15, over15_scored_rate=0.60, under_regime_rate=0.48, win_or_draw_rate=0.75, win_reg_rate=0.65,
            corners_for_shrunk=5.8, corners_against_shrunk=4.4, hot_shooting_z=0.0,
        )

    soc = simulate_soccer_probabilities(build_league_priors("soccer", []), _p(1.9, 0.9), _p(1.1, 1.6), log_ok, log_fat)
    assert soc["prob_home_goals_over"](0.5) > soc["prob_home_goals_over"](1.5) > 0.45
    assert soc["prob_away_goals_under"](1.5) > 0.50

    nba_priors = build_league_priors("basketball", [])
    nba_priors.home_scored_avg = 113.0
    nba_priors.away_scored_avg = 110.0
    bball = simulate_basketball_probabilities(nba_priors, _p(116.0, 108.0), _p(106.0, 114.0), log_ok, log_fat)
    assert bball["prob_home_points_over"](110.5) > 0.60
    assert bball["prob_away_points_under"](110.5) > 0.60

    hock = simulate_hockey_probabilities(build_league_priors("hockey", []), _p(3.6, 2.5), _p(2.4, 3.3), log_ok, log_fat)
    assert hock["prob_home_goals_over"](2.5) > 0.60
    assert hock["prob_away_goals_under"](2.5) > 0.50

    hball = simulate_handball_probabilities(build_league_priors("handball", []), _p(32.0, 26.0), _p(26.0, 31.0), log_ok, log_fat)
    assert hball["prob_home_goals_over"](30.5) > 0.60
    assert hball["prob_away_goals_under"](27.5) > 0.60
