# System Blueprint: Headless Telegram Sports Behavioral Edge Bot

## 1. Executive Summary & Core Philosophy

This system is a **headless, server-deployed Telegram prediction bot** covering **Soccer, Ice Hockey, and Basketball**. It has **no web interface**; all public predictions are published to a Telegram Channel, and all system monitoring, manual triggers, and ROI diagnostics are controlled privately via **Telegram Admin Commands** locked to the owner's Telegram ID.

### Strategic Pillars
1. **80 / 20 Hybrid League Focus:**
   - **80% Primary Engine — Curated Tier-2 & Secondary Pro Leagues:** Targets leagues where bookmakers rely on generic season-average Elo/Poisson templates, while teams have thin squads (12–14 core players), rigid coaching systems, and severe travel/schedule friction (overnight bus trips, artificial turf/altitude shocks, 3-games-in-3-days schedules, continental-to-domestic hangovers).
   - **20% Secondary Engine — Major Leagues (Weekday Gap Filler):** Activates *only* when minor-league slates are thin (e.g., quiet Mondays/Tuesdays) and an extreme rest/schedule or structural volume mismatch appears in top-tier Basketball, Hockey, or Soccer.
2. **Behavioral Regimes Over Raw Historical Averages:**
   - Standard ML and pattern-recognition models average a team's last 5–10 games regardless of context, recreating the bookmaker's own automated line.
   - Our engine **never averages across contexts**. It splits team data into strict **Behavioral Regimes** (Home/Rested/Venue vs. Away/Fatigued/Travel), measures **Period-to-Period State Reactions** (1–0 Lock vs. Late Thin-Squad Collapse), and filters out unpredictable teams using a **Behavioral Entropy Gate**.
3. **Pre-Match Morning Execution (No 30-Minute Lineup Scraping):**
   - Operates 6–12 hours before match start using team-level structural fundamentals, fixture rest/distance math, and period-split profiles. Subscribers have hours to place bets calmly.
4. **Singles-First Bankroll Math + Conditional 2-Leg Safety Double:**
   - Every qualifying pick is posted and tracked primarily as a **Single**.
   - **No 3-leg combos** and **no forced filler picks**. A `0.5u` **2-Leg Safety Double** is generated *only* on days when two independent, high-floor (`>= 72%` fair probability, `76+` Trust Score) positive-EV legs naturally qualify together.

---

## 2. Recommended Headless Tech Stack

Designed to run 24/7 on a lightweight Linux VPS (even 1 vCPU / 1–2 GB RAM) with minimal maintenance, deterministic math, and single-command deployment.

| Layer | Technology | Rationale |
| :--- | :--- | :--- |
| **OS / Deployment** | **Linux VPS (Ubuntu 22.04/24.04 LTS) + Docker Compose** | Single container with bind-mounted `./data` and `./logs` volumes (`restart: unless-stopped`). Portable to any VPS in 60 seconds. |
| **Language & Tooling** | **Python 3.12 + `uv`** | Best-in-class statistical ecosystem; `uv` ensures instant, reproducible dependency lockfiles. |
| **Bot & Scheduler** | **`aiogram 3.x` + `APScheduler`** | Single async Python process runs both the scheduled daily pipeline and private Admin Telegram commands/buttons without needing a web UI or Celery/Redis bloat. |
| **Database** | **SQLite 3 (WAL Mode) + `SQLAlchemy 2.0`** | Zero RAM overhead, ACID-compliant, fast analytical reads for <500k match rows, and trivial daily single-file `.db` backups sent directly to Admin Telegram DM. |
| **Math & Analytics** | **`numpy`, `scipy.stats`, `polars`** | Vectorized regime filtering, Negative Binomial / Bivariate Poisson / Normal distributions, Empirical Bayes shrinkage, Shannon/CV entropy, and Haversine travel math. |
| **HTTP & Resilience** | **`httpx` + `tenacity`** | Async API polling with exponential backoff, rate-limit throttling, and response caching so API quotas are never wasted. |
| **Config & Secrets** | **`pydantic-settings` + `.env`** | Strict startup validation for API keys, Telegram tokens, channel IDs, and scoring thresholds. |

### Primary Data Sources (100% Zero-Key, Zero-Signup Public Stack — Verified Live)
No sports API signups, credit cards, or monthly request quotas are required. Every source below was verified live via direct HTTP JSON/CSV endpoints and works cleanly from Linux VPS servers without `"odds"`-domain ISP blocks:

* **Universal Pre-Match Odds & Secondary Markets (All 3 Sports):** **Kambi Public Offering CDN (`eu-offering-api.kambicdn.com`)** + **ESPN Core Odds (`sports.core.api.espn.com`)** — zero auth, no credit limit, returns live pre-match odds (`1X2`, `Draw No Bet`, `Team Over 1.5`, `BTTS`, `Over/Under`, `Spreads`, `Team Corners`) across Tier-2/3 Soccer, Minor/Euro Hockey (`AHL`, `DEL2`, `DEL`, `Liiga`, `Czech/Slovak`), and Minor/Euro/Mid-Major Basketball (`Liga ACB`, `LEB Oro`, `Lega A`, `BSL`, `NCAAB`, `NBA`).
* **Soccer Historical, Rolling Period Stats & Odds (Tier-1/2/3/4):** **`Football-Data.co.uk` CSV Engine** (`22+` European divisions + Extra Global Leagues with `HT/FT` scores, shots, corners, cards, and multi-book odds) + **OpenLigaDB (`api.openligadb.de`)** (`2. Bundesliga`, `3. Liga`).
* **Minor & Major Ice Hockey Schedules, Venues & Period Splits:** **Official AHL HockeyTech JSON (`lscluster.hockeytech.com`)** (all 1,152 AHL season fixtures for `3-in-3` overnight bus detection) + **OpenLigaDB (`DEL2` & `DEL`)** + **ESPN / `api-web.nhle.com`** (`NHL` & `NCAA Hockey` period splits + `SOG`).
* **Mid-Major, Continental & Major Basketball Schedules & Quarter Splits:** **ESPN Public JSON (`site.api.espn.com`, `groups=50`)** (all 360+ NCAA D1 Mid-Major/Low-Major bus-conference teams + `NBA` quarter `linescores`, never blocks VPS IPs unlike `nba_api`) + **EuroLeague / EuroCup Open API (`live.euroleague.net/api`)** for European continental travel-hangover tracking.

---

## 3. Curated League Universe

Avoids chaotic Tier-4/amateur leagues (poor data, match-fixing risk, missing bookie coverage) while focusing on high-pattern-consistency secondary leagues listed on all major sportsbooks.

### A. Primary Engine (80% Volume — Non-Major / Tier-2 & Secondary Pro)
* **Soccer:**
  * *European Tier-2:* England Championship & League One, Italy Serie B, France Ligue 2, Spain Segunda División, Germany 2. Bundesliga, Netherlands Eerste Divisie, Portugal Liga Portugal 2.
  * *High-Logistics / Turf / Travel Leagues:* Brazil Série B, Argentina Primera Nacional, Norway OBOS-ligaen & Eliteserien, Sweden Superettan & Allsvenskan, Poland I Liga, Turkey 1. Lig.
* **Ice Hockey:**
  * *North American Bus Leagues:* **AHL** (via official HockeyTech JSON — heavy Friday–Saturday–Sunday `3-in-3` overnight bus schedules).
  * *European Secondary & Uncapped Leagues:* **Germany DEL2 & DEL** (via OpenLigaDB + Kambi CDN), expandable to Finland Liiga / Czech Extraliga.
* **Basketball:**
  * *Mid-Major & Secondary Leagues:* **NCAA D1 Mid-Major & Low-Major Conferences** (MAC, Horizon, MAAC, Sun Belt, Big Sky — thin 7-man benches, long bus trips, extreme slow/fast tempo coaches via ESPN `groups=50`) + **EuroLeague / EuroCup** travel-fatigue tracking paired with Kambi domestic basketball odds (`Liga ACB`, `LEB Oro`, `Lega A`, `BSL`).

### B. Secondary Engine (20% Volume — Weekday Major-League Gap Filler)
* **NBA & NHL:** Strictly hard schedule asymmetries (Road Back-to-Back + `3-in-4` or `4-in-6` nights vs. Rested Home Team).
* **Top-5 European Soccer + UEFA Competitions:** Strictly structural territory mismatches (`Single-Team Corners Over` / `Team Shots on Target`) when quiet weekday minor slates produce `< 2` picks.

---

## 4. The Mathematical & Behavioral Engine

Because minor leagues lack reliable play-by-play xG or player-tracking data, the engine extracts deep behavioral signals from **universally available period scores, timestamps, standings, and venue coordinates**.

### Step 1: Sample Gate & Empirical Bayes Shrinkage
* No team is evaluated until a league has completed **>= 6 rounds** (or carries decayed prior-season weights for returning squads).
* Raw regime rates are shrunk toward the league-regime prior to prevent small-sample flukes:
  $$\hat{\theta}_{\text{team}} = \frac{n \cdot \bar{x}_{\text{team}} + k \cdot \mu_{\text{league}}}{n + k}$$
  *(where $n$ is regime sample size and $k = 4$ is the stabilization constant).*

### Step 2: Context / Regime Splitting
Every historical match is tagged and bucketed rather than blended together:
* **Location & Surface:** Home vs. Away; Grass vs. Artificial Turf; Altitude (`>= 1,500m`).
* **Opponent Tier:** Top-Third (`1` to `N/3`), Mid-Third, Bottom-Third (by goal/point differential, not raw table points).
* **Rest & Travel State:** Normal Rest (`>= 96h`) vs. Compressed Rest (`< 72h` Soccer/Basketball; `< 30h` or `3-in-4` Hockey/Basketball) + Haversine venue-to-venue travel distance (`> 350 km` bus zone).

### Step 3: Period-Split Behavioral Profiling (State-Reaction Proxies)
Using universal `1H / 2H` (Soccer), `Q1–Q2 / Q3–Q4` (Basketball), and `P1 / P2 / P3` (Hockey) scores, the engine computes three non-standard behavioral indices for every team:
1. **Cagey / Lock Index (`LI`):**
   - Soccer: Frequency of `1H Under 0.5/1.5` combined with `<= 1` goal conceded after leading or tied at HT. Identifies rigid low-block teams and `1–0` lock specialists.
   - Basketball/Hockey: Frequency of keeping games below league-median pace across both halves/first two periods.
2. **Thin-Squad Late Collapse Index (`LCI`):**
   - Ratio of goals/points conceded in the **final period/half** relative to the opening period/half when on short rest or away travel:
     $$\text{LCI} = \frac{\text{Conceded Rate}_{\text{Late Period (Away / Short Rest)}}}{\text{Conceded Rate}_{\text{Early Period (Baseline)}}}$$
   - High `LCI` (`>= 1.45`) mathematically exposes 12-man soccer squads, 8-man basketball rotations, and exhausted 3-pair minor-hockey defenses.
3. **One-Way Blank Rate (`BR`):**
   - Away fail-to-score rate against Top/Mid-tier defensive hosts (crucial for `BTTS - No` and `Home DNB`).

### Step 4: Behavioral Entropy Gate (Consistency Filter)
Before any price comparison, teams are scored on predictability inside the active regime:
* For binary/state scripts (e.g., `Home Over 1.5`, `Under 2.5`, `1H Under`), calculate **Regime Script Hit Rate ($p$)** and **Dispersion / Coefficient of Variation ($\text{CV} = \sigma / \mu$)** on underlying period scoring.
* **Hard Entropy Gate:** Chaotic teams with high score variance ($\text{CV}$ in worst quartile of league) and no dominant regime script are **immediately rejected**, even if raw averages suggest value.

### Step 5: Logistics & Biological Fatigue Delta ($\Delta F$)
Computed purely from fixture timestamps and stadium `(lat, lon)` coordinates via the Haversine formula:
* `RestDeltaHours = Home_Rest_Hours - Away_Rest_Hours`
* `TravelKm_7d` = Cumulative road kilometers traveled by each squad in the past 7 days.
* `CupHangoverFlag` = Mid-week domestic cup or continental away fixture played within the last `60–84 hours`.
* `3in3_BusFlag` (Minor Hockey) / `B2B_RoadFlag` (Basketball & Hockey).

### Step 6: Regime-Parameterized Probability & De-Vigged Edge
1. Parameterize the appropriate distribution using **regime-shrunk expected rates** (not full-season flat rates):
   - **Soccer:** Negative Binomial (handles overdispersion better than simple Poisson) & Dixon-Coles low-score correlation adjustment for `0–0`, `1–0`, `0–1`, `1–1`.
   - **Hockey:** Bivariate Poisson / Negative Binomial for regulation goals & `P1` totals; Normal/Skellam for SOG (major leagues).
   - **Basketball:** Normal distribution parameterized by **expected possession tempo $\times$ regime efficiency + fatigue decay penalty** for Spreads and Totals.
2. **De-Vig Bookmaker Odds** (Multiplicative / Shin method) to find true market implied probability $P_{\text{mkt}}$:
   $$\text{Edge (EV\%)} = \left( P_{\text{model}} \times \text{Odds}_{\text{decimal}} \right) - 1$$
   $$\text{ProbGap} = P_{\text{model}} - P_{\text{mkt}}$$

---

## 5. Target Market Matrix

Restricted strictly to widely available markets that isolate the structural edge without adding unnecessary variance.

| Sport & Tier | Trigger Archetype | Target Market(s) | Typical Odds Band |
| :--- | :--- | :--- | :--- |
| **Non-Major Soccer** | Strong Home Host vs. High-`LCI` Fatigued / Bus-Travel Visitor | **`Home Team Over 1.5 Goals`** or **`Home DNB` / `AH -0.25`** | `1.65 – 2.05` (`1.38 – 1.55` for Safety Double) |
| **Non-Major Soccer** | Two High-`LI` Lock Teams or Table-Caution Clash + High Visitor `BR` | **`Under 2.5 Goals`** or **`BTTS - No`** | `1.65 – 1.95` |
| **Non-Major Soccer** | Artificial Turf / Altitude Host vs. Poor-Traveling Grass Visitor | **`Home DNB`** or **`1X + Under 3.5`** | `1.45 – 1.85` |
| **Non-Major Hockey** | Rested Host vs. `3-in-3` / Overnight-Bus Road Team | **`Home Regulation Win`** or **`Home DNB (ML)`** | `1.55 – 2.05` |
| **Non-Major Hockey** | Top-3 Pro Budget Host vs. Bottom-3 High-`LCI` Semi-Pro Visitor | **`Over 5.5 Goals`** or **`Home Team Over 3.5`** | `1.68 – 1.95` |
| **Non-Major Basketball** | Rested Domestic Team vs. 8-Man Rotation off Mid-Week Continental Travel | **`Rested Team Spread`** (Full Game or `1H Spread`) | `1.75 – 1.95` |
| **Non-Major Basketball** | Slow-Tempo Coach vs. Opponent Coming Off Unsustainable Shooting Outlier | **`Game Total Under`** | `1.75 – 1.95` |
| **Major Fallback (20%)** | Soccer Heavy Territory Favorite vs. Compact Low Block | **`Favorite Team Corners Over`** | `1.70 – 1.95` |
| **Major Fallback (20%)** | NHL / NBA Rested Home vs. Road Back-to-Back (`3-in-4` nights) | **`NHL Home SOG Over / 1P DNB`** or **`NBA Home 1H Spread / Tired Team Under`** | `1.72 – 1.95` |

---

## 6. The 100-Point Trust Score, Staking & Combo Rules

Every candidate bet is scored on a deterministic `0–100` scale. **Minimum publication threshold: `70 / 100` AND `EV >= +4.0%`.**

### Trust Score Formula (`TS = C + S + V`)
1. **Pillar 1 — Behavioral Consistency / Low Entropy (`C`: `0–35 pts`)**
   - Regime hit-rate stability across historical matches in the same context (`0–20 pts`).
   - Low variance / tight Coefficient of Variation bonus (`0–10 pts`).
   - Head coach / roster continuity stability check (`0–5 pts`).
2. **Pillar 2 — Situational & Logistics Catalyst (`S`: `0–35 pts`)**
   - Rest-hour asymmetry (`0–15 pts`).
   - Travel distance (`> 350 km` / `> 700 km`), `3-in-3` / `3-in-6` compression, or mid-week cup hangover (`0–12 pts`).
   - Venue shock (turf vs. grass, altitude `>= 1,500m`, asymmetric table urgency) (`0–8 pts`).
3. **Pillar 3 — Mathematical Value / Price Mispricing (`V`: `0–30 pts`)**
   - Probability edge over de-vigged market odds: `+4%` = `12 pts`, `+7%` = `20 pts`, `>= +11%` = `30 pts` (capped at `+18%`—if edge exceeds `+22%`, flag for anomaly/injury warning rather than blindly trusting stale odds!).

> **Sanity / Trap Guardrail:** If `Model Edge > 22%`, the bot flags an **"Extreme Divergence Warning"** (often caused by an unannounced star suspension, squad strike, or forfeited cup rotation) and routes it to Admin DM review instead of auto-posting blindly.

### Unit Staking Tiers
* **`< 70 / 100`:** Discarded. If 0 picks qualify across all leagues, bot posts a clean *"No High-Conviction Edges Today — Discipline Protects Bankroll"* status (configurable).
* **`70 – 77 / 100` (Tier B — Solid Alignment):** `1.0 Unit`
* **`78 – 85 / 100` (Tier A — Strong Regime Clash):** `1.5 Units`
* **`86 – 100 / 100` (Tier S — Max Structural Mismatch):** `2.0 Units`

### Daily Selection Caps & Conditional 2-Leg Safety Double
* **Daily Singles Cap:** Max **4 Singles/day** (ranked highest Trust Score first) to prevent subscriber fatigue and variance clustering.
* **Conditional 2-Leg Safety Double (`0.5 Units`):**
  Generated **ONLY IF** on the same day:
  1. At least **2 independent matches** (different leagues or non-overlapping matches) qualify with `Trust Score >= 76`.
  2. Each leg uses a **high-floor market** (`Fair Probability >= 72%`, individual decimal odds `1.36 – 1.55`, individual `EV >= +3.5%`), such as `Home DNB`, `Home Over 0.5/1.0`, `1X + Under 3.5`, or `Alt Spread / Alt Total`.
  3. Combined double odds land between **`1.85` and `2.35`**.
  4. **Never 3+ legs. Never adds a sub-76 filler leg.**

---

## 7. Headless Operations, Cron Schedule & Admin Telegram CLI

Because there is no web dashboard, the bot operates in two Telegram spaces:
1. **Public/VIP Prediction Channel** (`TELEGRAM_CHANNEL_ID`): Receives clean daily predictions and next-day transparent recaps.
2. **Private Owner Admin Chat** (`TELEGRAM_ADMIN_ID`): Acts as your headless command terminal.

### Daily Automated Pipeline (Server UTC / Configurable Timezone)
* **`06:00` — Result Settlement & Audit:** Fetches final + period scores for yesterday's picks, grades `WIN / PUSH / LOSS`, logs Closing Line Value (CLV) & unit profit, and sends a clean recap to Admin (and optionally Channel).
* **`06:30` — Data & Fixture Sync:** Pulls today's + tomorrow's fixtures, updates rolling period splits, standings, venue travel distances, and bookmaker odds snapshots; backs up SQLite `.db` (compressed).
* **`08:00` — Engine Scoring & Selection:** Computes regime probabilities and `0–100` Trust Scores across all curated leagues; selects top `1–4` Singles + checks Safety Double eligibility.
* **`08:30` — Publication (`AUTO` vs. `REVIEW` Mode):**
  - In **`AUTO` mode:** Publishes directly to the Telegram Channel at `08:30`.
  - In **`REVIEW` mode** *(recommended for week 1 launch)*: Sends formatted drafts to your **Admin DM** at `08:00` with inline Telegram buttons (`[Post All]`, `[Drop Pick #2]`, `[Skip Today]`), and auto-publishes at `08:30` unless vetoed.

### Private Admin Telegram Commands (No Web UI Needed)
* `/status` — Server uptime, DB size, API quota remaining, current mode (`AUTO` / `REVIEW`), next scheduled run.
* `/scan` — Run an immediate on-demand scan & preview today's top candidates in DM without posting to channel.
* `/stats [7d|30d|all]` — Full performance breakdown by sport, league tier, market type, and Trust Score bracket (`Win%`, `Units`, `ROI%`).
* `/mode [auto|review|paused]` — Switch between hands-off automation, 1-tap DM approval, or pause channel posting.
* `/leagues` — Enable/disable specific leagues or inspect league entropy scores from Telegram.
* `/backup` — Instantly receive a compressed copy of the SQLite database file right in your Telegram DM.

---

## 8. Telegram Channel Post Format

```text
🎯 DAILY STRUCTURAL PICKS — [Date]

1️⃣ [ICE HOCKEY | AHL]
🏒 Hershey Bears vs. Opponent
📌 Pick: Hershey Bears — Regulation Win (1X2)
💰 Odds: 1.82 (Min playable: 1.73) | Stake: 1.5u
🛡 Trust Score: 83 / 100 (Tier A)
   ├ Consistency: 30/35 (11/13 home wins in this regime; low variance)
   ├ Catalyst:    31/35 (Visitor playing 3rd road game in 48h + 540km bus travel)
   └ Value Edge:  22/30 (Model fair odds: 1.66 vs Market: 1.82 | +9.6% EV)

──────────────────────────
🔒 DAILY SAFETY DOUBLE (Optional — 0.5u)
• Leg 1: [France Ligue 2] Metz DNB @ 1.42 (TS: 81/100)
• Leg 2: [Spain ACB] Unicaja -3.5 Alt Spread @ 1.44 (TS: 79/100)
📈 Combined Odds: 2.04 | Stake: 0.5u
```

---

## 9. Project Directory Structure

```text
my-sports-tips/
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml              # Managed via uv (Python 3.12)
├── .env.example                # API keys, TG bot token, channel/admin IDs
├── config/
│   ├── leagues.yaml            # Curated 80/20 league IDs, tiers, travel rules
│   └── thresholds.yaml         # Trust score weights, min EV, staking tiers
├── data/                       # Mounted volume (SQLite WAL DB + backups)
├── src/
│   ├── main.py                 # Async entrypoint (aiogram + APScheduler)
│   ├── config.py               # Pydantic settings loader
│   ├── db/
│   │   ├── models.py           # Matches, Venues, OddsSnapshots, Picks, Ledger
│   │   └── repository.py       # SQLite WAL queries
│   ├── ingest/
│   │   ├── kambi_odds.py       # Zero-key pre-match odds (DNB, Team O1.5, BTTS, Spreads, O/U)
│   │   ├── football_data_uk.py # Zero-key Tier-1/2/3/4 Soccer CSVs + HT/FT + corners + odds
│   │   ├── espn_client.py      # Zero-key JSON fixtures, settlements, quarter/half splits & odds
│   │   └── hockey_open.py      # Zero-key AHL (HockeyTech), DEL2/DEL/3.Liga (OpenLigaDB) & NHL
│   ├── engine/
│   │   ├── logistics.py        # Rest hours, 3-in-3 detection, Haversine km
│   │   ├── regimes.py          # Context splitting, LI, LCI, Blank Rate
│   │   ├── entropy.py          # Variance / CV consistency filter
│   │   ├── probability.py      # NegBinom, Dixon-Coles, Normal tempo models
│   │   └── trust_score.py      # 100-pt scorer, trap guardrail, Double builder
│   └── bot/
│       ├── formatter.py        # Channel & DM message templates
│       ├── publisher.py        # Scheduled posting & settlement recaps
│       └── admin_handlers.py   # /status, /scan, /stats, /mode, /backup
└── scripts/
    └── backtest_calibrate.py   # Historical backtester to verify 70+ cutoff before live launch
```

---

## 10. Implementation & Deployment Roadmap

1. **Phase 1 — Core Foundation & DB Schema:** Set up Python 3.12/`uv` project, SQLite WAL models, config files (`leagues.yaml`), and API ingestion adapters with local caching.
2. **Phase 2 — Behavioral Math & Historical Calibration:** Build Logistics (`Haversine km` + rest compression), Period-Split Regime Indices (`LI`, `LCI`, `Entropy`), Probability models, and `0–100` Trust Scorer; run `backtest_calibrate.py` on completed current-season fixtures to verify hit rates and calibrate thresholds.
3. **Phase 3 — Headless Telegram Bot & Admin Control:** Implement Channel Publisher, Settlement Grader, `REVIEW / AUTO` toggle, and private Admin Telegram commands (`/status`, `/scan`, `/stats`, `/backup`).
4. **Phase 4 — Server Deployment:** Package with `Dockerfile` + `docker-compose.yml`, deploy to your Linux server, verify systemd/Docker auto-restart, and run initial days in `REVIEW` mode before flipping to `AUTO`.
