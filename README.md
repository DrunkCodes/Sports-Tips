# Sports-Tips: Quantitative Behavioral & Psychological Sports Prediction Telegram Bot

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Telegram Bot - aiogram 3](https://img.shields.io/badge/Telegram-aiogram%203.x-26A5E4?logo=telegram&logoColor=white)](https://docs.aiogram.dev/)
[![Docker Ready](https://img.shields.io/badge/Deploy-Docker%20%2F%20VPS-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Zero Paid APIs](https://img.shields.io/badge/Data%20Feeds-%240%20Zero--Key%20Stack-2EA043)](#zero-key-free-data--odds-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Sports-Tips** is an open-source, self-hosted, headless **Telegram sports prediction bot** covering **Soccer (Football), Basketball (NBA, EuroLeague, EuroCup), Ice Hockey (AHL, DEL, DEL2, Liiga, SHL, HockeyAllsvenskan, NHL), Tennis (ATP & WTA Tour), European Handball (Denmark Herreligaen), and Volleyball (Poland PlusLiga)**.

Unlike generic sports prediction scripts that blindly average a team's last 5 match scores—falling for lucky streaks and recreating the bookmaker's own automated line—**Sports-Tips** models **context-split behavioral regimes, table cutoff psychology, opponent-adjusted shot/quarter dominance, card-discipline habits, biological travel/rest fatigue, and Two-Half Absorbing Markov Chains for `1UP` / `2UP` early payouts**.

It requires **no web dashboard** (your private Telegram DM acts as the full admin terminal) and runs 24/7 in Docker on **$0/month public JSON/CSV feeds**.

---

## Table of Contents
1. [Why Standard Sports Prediction Algorithms Fail](#1-why-standard-sports-prediction-algorithms-fail)
2. [How Sports-Tips Works (Core Mathematical & Psychological Engine)](#2-how-sports-tips-works-core-mathematical--psychological-engine)
3. [Supported Sports & Target Markets](#3-supported-sports--target-markets)
4. [System Architecture & Daily Automated Pipeline](#4-system-architecture--daily-automated-pipeline)
5. [Progressive Trust Ladders & 8%/20% Bankroll Protection](#5-progressive-trust-ladders--820-bankroll-protection)
6. [Zero-Key Free Data & Odds Architecture](#6-zero-key-free-data--odds-architecture)
7. [Quickstart: Local Setup & 1-Command Docker VPS Deployment](#7-quickstart-local-setup--1-command-docker-vps-deployment)
8. [Headless Telegram Admin Commands (No Web UI Needed)](#8-headless-telegram-admin-commands-no-web-ui-needed)
9. [Customizing Leagues & Thresholds](#9-customizing-leagues--thresholds)
10. [Contributing Intelligence & Roadmap](#10-contributing-intelligence--roadmap)

---

## 1. Why Standard Sports Prediction Algorithms Fail

Most open-source betting models and AI prediction bots fail in real life for three reasons:
1. **Past Final Scores Are Noisy:** A soccer match averages ~2.6 goals. A team can get battered `6 shots to 18` twice in a row at home, steal two miracle `2–1` wins, and fool a rolling-average or XGBoost score model into rating them an "89% unbeaten home fortress"—right before they get crushed by a hungry playoff contender.
2. **Blending Contexts Destroys Signal:** Averaging a Tier-2 club's rested home matches with their mid-week overnight-bus away games turns two super-consistent behaviors into meaningless "average" noise.
3. **Bookmaker Laziness Lives in Secondary Leagues & Derivative Markets:** Major main lines (EPL/NBA match winners) are priced by billion-dollar syndicates. By contrast, **Tier-2 & secondary pro leagues** (*Championship, League One/Two, 2. Bundesliga, 3. Liga, Serie B, LaLiga 2, Ligue 2, AHL, DEL, DEL2, EuroCup*) and **structural derivative markets** (*Corners, Team Bookings, 1st-Quarter / 1st-Half Basketball Totals, and `1UP`/`2UP` Early Payouts*) are priced mechanically by flat bookmaker templates that ignore human psychology, squad thinness, and half-to-half decay.

---

## 2. How Sports-Tips Works (Core Mathematical & Psychological Engine)

All heavy statistical modeling runs under the hood in [`src/engine/`](src/engine/), while final Telegram posts are translated into **clean, jargon-free everyday sports English** readable in 3 seconds:

### A. 80 / 20 Hybrid League Strategy
* **80% Primary Engine — Curated Tier-2 & Secondary Pro Leagues:** Thin 12–14 player squads, rigid coaching tactics, overnight bus trips (`AHL` `3-games-in-3-days`), and mid-week continental-to-domestic hangovers.
* **20% Secondary Engine — Major-League Structural Angles:** Activates on quiet weekday slates or high-conviction derivative markets (**NBA / EuroLeague `1st Quarter` & `1st Half` Points**, **Soccer Corners & Team Bookings**, and **NHL Back-to-Back Fatigue**).

### B. Table Cutoff Psychology & Season-Phase Urgency ([`context_nuances.py`](src/engine/context_nuances.py))
Before every scan, the engine reconstructs live league standings and measures exact point distances to real league cutlines configured in [`config/leagues.yaml`](config/leagues.yaml):
* **High-Urgency Zones:** Title / Auto-Promotion chase, **Playoff Bubble Chase** (sitting `1–4 points` outside the playoff cutoff), and **Relegation / Playdown Survival**.
* **Low-Urgency Zones:** **Mid-Table Dead Zone** (`6+ points` from both playoffs and relegation after 10+ rounds) and **Closed-League Eliminated Apathy** (out-of-contention teams in non-relegation leagues like `AHL`/`EuroCup` rotating bench veterans).
* **Hard Psychological Veto:** Never backs a "Dead-Zone" lower-table host against a higher-ranked "Playoff-Chase" or "Survival" visitor.

### C. Opponent-Adjusted Form & "Mirage Streak" Detection ([`context_nuances.py`](src/engine/context_nuances.py))
* Weights every recent result by the **opponent's live table percentile** (beating `#3` counts heavily; beating `#22` is discounted; losing away at `#1` is forgiven).
* **Mirage Detector:** Exposes "fake streaks" across all three sports—Soccer teams winning while getting outshot `<39%` (`6–18` shot share), Hockey teams surviving on Overtime coin-flips or goalie theft (`<42% SOG`), and Basketball final scores distorted by 4th-quarter garbage time.
* **Last-Match Physical & Emotional Tax:** Penalizes teams coming off an exhausting 90-minute defensive siege, Overtime grind, or emotional upset win ("letdown spot") within the past 6 days.

### D. Knockout & Two-Leg Aggregate Trap Protection
* Filters cross-division domestic cups (`FA Cup`, `Copa del Rey`, `DFB-Pokal`) out of league table models.
* **2nd-Leg Cushion Veto:** Automatically detects when two teams played Leg 1 within the past 12 days; if today's home favorite already leads by `2+` goals (`8+` pts in Basketball), it blocks backing them to win/attack since a `0–0` draw or `0–1` loss still qualifies them.

### E. Behavioral Entropy Gate & Period-Split Indices ([`regimes.py`](src/engine/regimes.py), [`entropy.py`](src/engine/entropy.py))
* Uses **Empirical Bayes Shrinkage** toward league priors to prevent early-season small-sample flukes.
* Measures **Lock Index** (`1–0` / low-event early-half specialists), **Thin-Squad Late Collapse Index** (2nd-half / 3rd-period concession spikes on short rest), **Shannon Entropy**, and **Coefficient of Variation**—discarding chaotic coin-flip teams before odds are even checked.

### F. Team Card-Discipline Psychology & Two-Half Markov `1UP / 2UP` ([`probability.py`](src/engine/probability.py))
* **Bookings Psychology:** Models both **Total Match Bookings** and **Single-Team Bookings (`Over 1.5 / 2.5 Team Cards`)**—capturing aggressive clubs with chronic booking habits, defensive-siege frustration fouls when pinned back, tired defender legs, and high-tension table battles.
* **Two-Half Absorbing Markov Chain (`1UP` & `2UP`):** SportyBet prices `1X2 – 1UP` and `1X2 – 2UP` from Full-Time `1X2` odds assuming a flat 90-minute scoring clock. Our 90-step Two-Half Absorbing Markov Chain spots **fast-starting 1st-Half teams that tire out in the 2nd Half**—teams whose late-game collapses inflate their odds even though `1UP` pays out as an instant win the moment they go 1 goal ahead!

### G. League DNA & Season-Phase Intelligence ([`league_profiles.yaml`](config/league_profiles.yaml), [`league_intelligence.py`](src/engine/league_intelligence.py))
* Models each league's real structural physics independently: **home-court/stadium bias** (e.g. fierce EuroLeague arenas & Turkey/Greece/Segunda vs. neutral NBA regular season), **referee card strictness**, **tempo**, **fatigue sensitivity**, **top-heavy talent cliffs**, and **market permissions** (restricting ultra-sharp Big-5 leagues to derivatives & `1UP/2UP`, blocking blind Under 2.5 locks in high-tempo Eredivisie/Bundesliga).
* **Dynamic Season-Phase Detection:** Automatically adapts Empirical Bayes shrinkage, table urgency, and fatigue sensitivity across `EARLY_SEASON`, `MID_SEASON`, `WINTER_CONGESTION`, `POST_BREAK_RUST`, and `RUN_IN`.

### H. Pre-Kickoff CLV Tracking, Lightweight Telegram DM Agent & Harness²-Lite Weekly Learning ([`src/agent/`](src/agent/), [`clv.py`](src/engine/clv.py))
* **Closing Line Value (CLV):** Captures pre-kickoff closing odds (`5–35` minutes before kickoff) for active picks to measure true market edge ($\text{CLV\%}$) 10× faster than raw W/L variance.
* **Pre-Match News & Goalie Guard ([`news_guard.py`](src/agent/news_guard.py)):** Uses Gemini Google Search grounding strictly on daily finalist picks & held-back traps to check injuries, suspensions, UEFA midweek rotation, referee tendencies, and **confirmed starting vs. backup Ice Hockey goalies** — returning `CONFIRM`, `STEP_DOWN`, or `VETO`.
* **Interactive Telegram DM Strategist Agent ([`sports_agent.py`](src/agent/sports_agent.py)):** Chat freely in Admin DM to inspect any upcoming or held-back match, evaluate safer stepped-down lines, save persistent plain-Markdown league notes (`data/knowledge/`), or **stage any pick with a 1-tap `[✅ Post This Pick to Channel]` button** (automatically graded & CLV-tracked).
* **Harness²-Lite Recursive Self-Learning Loop ([`weekly_learner.py`](src/agent/weekly_learner.py), [`backtest_probe.py`](src/agent/backtest_probe.py)):** Every Sunday (or via `/learn`), analyzes settled picks + CLV (`>= 20` sample anti-overfitting gate), verifies bounded parameter proposals via **60/40 chronological walk-forward Out-of-Sample probing**, and sends 1-tap `[✅ Apply & Log Lesson]` approvals saved persistently in `data/learned_overrides.yaml` with instant `/rollback`.

---

## 3. Supported Sports & Target Markets

| Bucket & Sport | Evaluated Markets (Max 1 Best Option Selected Per Match) | Distribution / Math Model |
| :--- | :--- | :--- |
| **Main — Soccer** *(Tier-2/3 & Major)* | `Draw No Bet`, `Win or Draw (1X)`, `Home Over 1.5 Team Goals`, `Handicap (-0.25/-0.5/-0.75)`, `Under 2.5 Goals`, `BTTS - No`, `Total Corners O/U`, `Home Team Corners Over`, `Total Bookings O/U`, `Home/Away Team Bookings Over` | Overdispersed Negative Binomial + Dixon-Coles ($\rho$) Low-Score Adjustment |
| **Main — Ice Hockey** *(AHL, DEL2, DEL, Liiga, SHL, NHL)* | `Home Win in Regular Time (1X2)`, `Home Win Including OT (DNB/ML)`, `Over / Under 5.0–6.0 Total Goals` | Bivariate Negative Binomial + `3-in-3` Overnight Bus & Rest-Cliff Modifiers |
| **Main — Basketball** *(NBA, EuroLeague, EuroCup)* | `1st Quarter Total Points O/U`, `1st Half Total Points O/U`, `1st Half Spread`, `Full-Game Total Points O/U`, `Full-Game Spread & Moneyline` | Gaussian Tempo $\times$ Efficiency Decomposition (Quarter/Half splits avoid 4Q garbage time & late foul parades) |
| **Main — Tennis** *(ATP & WTA Tour)* | `Match Odds (Moneyline)`, `To Win a Set (+1.5 Sets)`, `Straight Sets (-1.5 Sets)` | Neutral-Court Surface- & Fatigue-Aware Best-of-3 Set Binomial/Markov Model (Zero artificial home bias) |
| **Main — Handball** *(Denmark Herreligaen)* | `Draw No Bet`, `Match Winner (1X2)`, `Goal Handicap (Spread)`, `Total Goals O/U` | Low-Variance (~57 goals/game) Continuity-Corrected Gaussian Margin & Total Model |
| **Main — Volleyball** *(Poland PlusLiga)* | `Match Odds (Moneyline)`, `Set Handicap (-1.5 / +1.5 Sets)` | Exact Best-of-5 Set Binomial/Markov Distribution (`3-0` .. `0-3`) + FIVB 3-2-1-0 Table Urgency |
| **Dedicated Section — SportyBet Early Payout** *(Soccer)* | `Home 1UP (Win if 1 Goal Ahead)`, `Away 1UP (Win if 1 Goal Ahead)`, `Home 2UP (Win if 2 Goals Ahead or FT Win)` | 90-Step Two-Half (`1'–45'` vs `46'–90'`) Absorbing Markov Chain + Anti-`0–0` Tempo Filter |

---

## 4. System Architecture & Daily Automated Pipeline

```mermaid
flowchart TD
    subgraph Feeds["$0 Zero-Key Public Data & Odds Feeds"]
        F1["Football-Data.co.uk CSVs<br/>(22+ Soccer Tiers: HT/FT, Shots, Corners, Cards, Odds)"]
        F2["OpenLigaDB + AHL HockeyTech + NHL API<br/>(DEL, DEL2, 2.BL, 3.Liga, AHL 1,152 Games, NHL SOG)"]
        F3["EuroLeague/EuroCup InCrowd + ActionNet NBA<br/>(Exact Q1-Q4 & 1H Splits + Period Odds)"]
        F4["Kambi Public CDN + SportyBet NG Live API<br/>(DNB, Team O1.5, Corners, Bookings, Q1/1H, 1UP/2UP)"]
    end

    Feeds --> DB[("SQLite 3 (WAL Mode)<br/>Matches, Period Splits & Odds")]
    DB --> Engine["Behavioral & Psychological Engine v2<br/>Standings Urgency • Mirage Filter • Markov 1UP/2UP"]
    Engine --> Scorer["100-Pt Trust Scorer + Pillar Floors<br/>Independent Progressive Trust Ladders"]
    Scorer --> Writer["Optional Gemini Writer<br/>(Simple Plain-English Bullets in Fixed Template)"]
    Writer --> Morning["Unified 09:00 Morning Pipeline"]
    Morning --> Step1["1. Grade & Post Yesterday's Results"]
    Step1 --> Step2["2. Mondays: Post Dual 1,000 Weekly Bankroll Report"]
    Step2 --> Step3["3. Post Today's Main Picks + SportyBet Section"]
```

### Sample Telegram Channel Output (Simple, Jargon-Free Format)

```text
🎯 TODAY'S PICKS — Sat, 20 Dec 2026

1️⃣ Germany 2. Bundesliga • ⏰ 13:30
⚽ Darmstadt 98 vs Preussen Munster
👉 Pick: Darmstadt 98 — Draw No Bet (Refund if Draw)
💰 Odds: 1.54  |  🛡 Trust: 82/100 (High Confidence)
• Darmstadt sits 2 points off automatic promotion and dominates home shot share (61%).
• Preussen Munster plays on short rest after an away mid-week trip and concedes heavily after the 60th minute.

2️⃣ NBA • ⏰ 01:30
🏀 Cleveland Cavaliers vs Milwaukee Bucks
👉 Pick: 1st Half Over 113.5 Points
💰 Odds: 1.87  |  🛡 Trust: 76/100 (Solid Pick)
• Both starters open at top-5 first-half pace before second-half bench rotations slow the game down.
• Avoids fourth-quarter blowout bench rotations and late intentional-foul variance.

──────────────────────
⚡ SPORTYBET 1UP / 2UP SECTION

⚽ Italy Serie B • ⏰ 15:00
Catanzaro vs Spezia
👉 Pick: Catanzaro — Win if 1 Goal Ahead (SportyBet 1UP)
💰 SportyBet Odds: 1.62  |  🛡 Trust: 79/100 (High Confidence)
• Catanzaro scores first in 71% of home games, and 1UP settles as an instant win even if they concede late.
• Full-time odds overestimate Spezia's late equalizers while underpricing Catanzaro's fast first-half starts.

💡 Daily Staking Guide (on 1,000 bankroll):
• Main Picks Only: Stake 70 per game (140 total today)
• Playing Both Sections: Stake 67 across all 3 games (200 total today)
```

### Project Structure

```text
Sports-Tips/
├── config/
│   ├── leagues.yaml            # 80/20 league registry, promotion/playoff/relegation cutlines
│   ├── league_profiles.yaml    # Per-league structural DNA (tempo, cards, home bias, market gates)
│   └── thresholds.yaml         # Pillar floors, progressive trust ladders, 1.30/1.42 odds floors, EV caps
├── src/
│   ├── main.py                 # Headless async entrypoint (aiogram 3, '/' command menu & 3 APScheduler jobs)
│   ├── config.py               # Environment, YAML & persistent learned_overrides.yaml loader
│   ├── agent/
│   │   ├── sports_agent.py     # Lightweight tool-calling Admin DM agent (inspect, news, 1-tap stage)
│   │   ├── news_guard.py       # Pre-Match News, UEFA rotation & Ice Hockey starting-goalie guard
│   │   ├── knowledge_store.py  # Persistent plain-Markdown league intelligence & lessons store
│   │   ├── overrides.py        # Bounded persistent config mutations + snapshot rollback manager
│   │   ├── backtest_probe.py   # Deterministic 60/40 chronological walk-forward OOS probe
│   │   └── weekly_learner.py   # Harness²-Lite Sunday recursive Propose -> Probe -> Approve loop
│   ├── db/
│   │   ├── models.py           # SQLite WAL ORM tables (Matches, OddsSnapshots, PublishedPicks + CLV)
│   │   └── repository.py       # Queries, migrations, CLV metrics, Dual 1,000 weekly bankroll simulator
│   ├── ingest/
│   │   ├── football_data_uk.py # 22+ European soccer CSV feeds (incl. Eredivisie, Scottish Prem, Greece)
│   │   ├── open_feeds.py       # OpenLigaDB, AHL, Finland Liiga, Sweden SHL & Allsvenskan, EuroLeague, NBA, NHL
│   │   ├── kambi_odds.py       # Zero-key pre-match odds (1X2, DNB, O/U, Corners, Cards, Q1/1H, Spreads)
│   │   ├── sportybet_ng.py     # Live SportyBet 1UP (60200), 2UP (60100), Team Cards & Corners
│   │   └── the_odds_api.py     # Optional budget-capped cross-check & open-pick score settler
│   ├── engine/
│   │   ├── league_intelligence.py # League DNA profiles & dynamic Season-Phase context engine
│   │   ├── clv.py              # 15-minute pre-kickoff Closing Line Value (CLV) capture engine
│   │   ├── context_nuances.py  # Table cutoff urgency, opponent-adjusted form, mirage & 2nd-leg vetoes
│   │   ├── logistics.py        # Rest-hour deltas, 3-in-3 bus flags, Haversine travel km
│   │   ├── regimes.py          # Empirical Bayes period splits, Lock/Collapse indices, Card habits
│   │   ├── entropy.py          # Shannon entropy & Coefficient of Variation consistency gate
│   │   ├── probability.py      # NegBinom, Dixon-Coles, Gaussian Q1/1H/Full, Two-Half Markov 1UP/2UP
│   │   ├── trust_score.py      # 100-pt scorer, pillar floors, derivative EV caps, progressive ladders
│   │   └── settlement.py       # Deterministic grading across all markets (incl. 1UP/2UP, Cards, Team Totals)
│   └── bot/
│       ├── formatter.py        # Clean, jargon-free HTML Telegram post, preview & recap templates
│       ├── gemini_writer.py    # Optional plain-English 2-bullet polisher with jargon guardrails
│       ├── publisher.py        # Unified 09:00 morning pipeline + Pre-Match News Guard + 1-tap single post
│       └── admin_handlers.py   # Headless DM terminal + free-text Agent chat (/scan, /ask, /learn, /rollback)
├── scripts/
│   └── dryrun_scan.py          # Local terminal preview & diagnostics runner
├── tests/
│   └── test_engine.py          # Unit tests for math models, Markov 1UP/2UP, progressive ladders & grading
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## 5. Progressive Trust Ladders & 8%/20% Bankroll Protection

### Independent Pillar Floors ("No Catalyst = Fake Value")
Every candidate pick is scored from `0–100` (`Consistency 0–35` + `Catalyst 0–35` + `Value 0–30`). To prevent generous bookmaker trap odds from sneaking weak matchups onto the card, **every pillar must clear its own floor independently**:
* `Consistency >= 20 / 35`
* `Catalyst >= 15 / 35`
* `Value >= 12 / 30`

### Progressive Trust Ladders (More Games = Higher Bar)
Instead of forcing a fixed number of daily picks, each extra pick added on the same day must clear a progressively stricter Trust Score ([`config/thresholds.yaml`](config/thresholds.yaml)):
* **Main Universal Picks Ladder:** Game #1 `>= 71` → Game #2 `>= 74` → Game #3 `>= 77` → Game #4 `>= 80` → Game #5 `>= 84` → Game #6 `>= 88`
* **SportyBet `1UP / 2UP` Section Ladder:** Game #1 `>= 72` → Game #2 `>= 76` → Game #3 `>= 81` → Game #4 `>= 85` *(evaluated strictly on matches not already in Main Picks so subscribers never double-bet the same match).*

### `8%` Max Per Game • `20%` Max Per Day Staking & Dual `1,000` Weekly Simulation
To prevent a 1-game day from over-risking 20% on a single red card while keeping busy Saturdays capped safely:
* **1 game today:** `8%` total (`80` on a `1,000` bankroll)
* **2 games today:** `7%` each (`70` per game = `140` total)
* **3+ games today:** `20%` total cap divided equally (`67` each for 3, `50` each for 4, `40` each for 5)

Every Monday morning—right after settling Sunday's results and before posting Monday's new picks—the bot automatically grades and posts **two independent `1,000` starting-bankroll trackers** (one for **Main Universal Picks** and one for the **SportyBet `1UP / 2UP` Section**) so anyone can verify real compounding performance week by week.

---

## 6. Zero-Key Free Data & Odds Architecture

Out of the box, **zero paid sports API subscriptions are required**:

| Source | Auth Needed | Coverage & Purpose |
| :--- | :--- | :--- |
| **`Football-Data.co.uk`** | None | Current-season CSVs + `fixtures.csv` across 22+ European Tier-1/2/3/4 soccer divisions (incl. Eredivisie, Scottish Premiership, Greece Super League: `HT/FT`, shots, corners, yellow/red cards, pre-match odds). |
| **`OpenLigaDB` + `Liiga v2` + `SHL Sports v2`** | None | Full-season schedules, scores, period splits & GPS arena coords for Germany `DEL`/`DEL2`/`2.BL`/`3.Liga`, Finland `Liiga` (544 games), Sweden `SHL` (364 games) & `HockeyAllsvenskan` (364 games). |
| **`HockeyTech AHL`** (`lscluster.hockeytech.com`) | None | Official 1,152-game AHL regular-season schedule & scores for `3-in-3` overnight bus fatigue detection. |
| **`InCrowd EuroLeague / EuroCup`** | None | Full-season European basketball fixtures and exact `Q1–Q4` quarter splits. |
| **`ActionNetwork NBA` & `NHL Web API`** | None | Cloud-VPS-compatible `NBA` `Q1` / `1H` / Full-Game scores & period odds + `NHL` scores & Shots on Goal (`SOG`). |
| **`Kambi Public CDN`** (`kambicdn.com`) | None | Live pre-match `1X2`, `DNB`, `Team Over 1.5`, `BTTS`, `Corners`, `Bookings`, `Spreads`, and Basketball `Q1` / `1H` Totals. |
| **`SportyBet Nigeria Live Feed`** | None | Live pre-match `1X2 – 1UP` (`60200`), `1X2 – 2UP` (`60100`), `Bookings O/U` (`139`), `Team Bookings` (`900304/900305`), and `Corners` (`166/900300`). |
| **`The Odds API`** *(Optional)* | Free tier key (`500/mo`) | Optional backup cross-check & targeted open-pick score settler (strictly budget-guarded in SQLite to `<= 10` credits/day). |

---

## 7. Quickstart: Local Setup & 1-Command Docker VPS Deployment

### Prerequisites
1. Create a Telegram bot via [`@BotFather`](https://t.me/BotFather) to get `TELEGRAM_BOT_TOKEN`.
2. Add your bot as an **Administrator** (with *Post Messages* permission) to your public or private Telegram channel.
3. Get your personal numeric Telegram ID (e.g. via `@userinfobot`) for `TELEGRAM_ADMIN_ID`.

### Option A: Deploy on Any Linux VPS (Docker Compose — Recommended)

```bash
git clone https://github.com/DrunkCodes/Sports-Tips.git
cd Sports-Tips
cp .env.example .env
nano .env   # Fill in TELEGRAM_BOT_TOKEN, TELEGRAM_CHANNEL_ID, TELEGRAM_ADMIN_ID, BOT_TIMEZONE

# Build and run headless 24/7 (exposes zero public ports; safe alongside Coolify / Traefik / Nginx)
docker compose up -d --build

# Follow startup bootstrap logs
docker logs -f --tail 50 my-sports-tips-bot
```

> **Tip: Resolving Your Numeric `TELEGRAM_CHANNEL_ID`**  
> For a public channel like `@your_channel`, run:
> ```bash
> curl "https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getChat?chat_id=@your_channel"
> ```
> Copy the negative numeric `"id"` (e.g. `-1001234567890`) into `TELEGRAM_CHANNEL_ID` in `.env`.

### Option B: Run Locally with `uv` (Python 3.12+)

```bash
uv sync

# Run unit tests
uv run pytest -v

# Run a live dry-run scan & preview in your terminal without posting to Telegram
uv run python scripts/dryrun_scan.py

# Start the live polling daemon & scheduler
uv run python -m src.main
```

---

## 8. Headless Telegram Admin Commands (No Web UI Needed)

Open a private chat with your bot from your `TELEGRAM_ADMIN_ID` account and type **`/`** — Telegram pops up the full private admin command menu automatically (non-admin users only see `/start` and `/help`).

| Command | Description |
| :--- | :--- |
| `/scan` | Runs an immediate multi-sport data & odds sync + Pre-Match News Guard + previews qualifying picks & held-back matches with 1-tap approval. |
| `/ask` | Chat with the Sports Strategist Agent *(or just send any normal DM message without `/ask`!)* to inspect matches, check team news/goalies, or stage any held-back/custom pick with 1-tap posting. |
| `/status` | Displays container uptime, SQLite WAL match count, DB size, API budget health, and last sync/scan timestamps. |
| `/settle` | Syncs latest final scores and grades any open published picks on demand. |
| `/weekly` | Displays this week's live **Dual `1,000` Bankroll Simulation** (`/weekly last` shows last week's completed scorecard). |
| `/stats` | Displays `7-Day`, `30-Day`, and `All-Time` win rates, **Closing Line Value (CLV%)**, and sport-by-sport breakdowns. |
| `/learn` | Runs the Harness²-Lite performance & 60/40 walk-forward backtest probe on demand and sends 1-tap verified proposals. |
| `/rollback` | Reverts the last applied learned override back to the previous snapshot cleanly. |
| `/mode` | One-tap toggle between `AUTO`, `REVIEW`, and `PAUSED`. |
| `/leagues` | Lists all configured Non-Major (`80%`) and Major (`20%`) leagues or toggles any league live (`/leagues <league_id>`). |
| `/backup` | Creates a live WAL-safe compressed `.db.gz` database snapshot and sends it directly into your Telegram DM. |
| `/clear` | Resets the Admin DM agent's conversation history. |
| `/help` | Shows active timezone schedule, publish mode, and command reference. |

---

## 9. Customizing Leagues & Thresholds

* **[`config/leagues.yaml`](config/leagues.yaml):** Enable/disable leagues or adjust promotion, playoff, and relegation table cutoffs (`promotion_spots`, `playoff_cutoff`, `relegation_spots`, `has_relegation`).
* **[`config/thresholds.yaml`](config/thresholds.yaml):** Tune minimum pillar floors (`min_consistency_score`, `min_catalyst_score`, `min_value_score`), Progressive Trust Ladders (`main_progressive_thresholds`, `sportybet_progressive_thresholds`), odds bands, and `8% / 20%` bankroll simulation fractions.
* **[`SYSTEM_BLUEPRINT.md`](SYSTEM_BLUEPRINT.md):** Deep-dive reference covering the mathematical architecture.

---

## 10. Contributing Intelligence & Roadmap

We built **Sports-Tips** in the open so sports analysts, Python engineers, and sharp match-watchers can collaborate and keep sharpening the math. See **[`CONTRIBUTING.md`](CONTRIBUTING.md)** for guidelines and open research ideas (referee card-strictness profiles, weather/turf shock modifiers, new regional Tier-2 adapters, and Brier-score walk-forward calibration).

---

### Search Keywords & Topics
`telegram-sports-bot` • `sports-prediction-engine` • `quantitative-sports-analytics` • `soccer-predictions` • `basketball-1st-quarter-1st-half` • `ice-hockey-analytics` • `sportybet-1up-2up-markov` • `dixon-coles` • `negative-binomial` • `behavioral-sports-modeling` • `aiogram-bot` • `python-sports-analytics`

> **Disclaimer:** This software is provided for educational, statistical research, and sports analytics automation purposes under the [MIT License](LICENSE). Past statistical edges do not guarantee future outcomes; always practice strict bankroll discipline.
