# Contributing to Sports-Tips

Thank you for helping improve **Sports-Tips**! Our goal is to build an open, transparent, mathematically honest sports intelligence engine where developers, statisticians, and sharp sports watchers can contribute real-world tactical and psychological nuances.

## High-Impact Areas for Contributions

1. **Psychological & Situational Nuances (`src/engine/context_nuances.py`):**
   - Referee card-strictness profiles (pairing strict referees with high-foul/high-pressure derbies for Single-Team and Total Bookings).
   - Managerial bounce / new-coach honeymoon detection (teams that just sacked a manager rarely follow their prior 10-game defensive decay profile).
   - Weather, altitude, and artificial-turf shock modifiers in Nordic, South American, and lower-division European leagues.
2. **New Zero-Key League & Odds Adapters (`src/ingest/`):**
   - Additional VPS-friendly public JSON/CSV feeds for secondary European/Asian basketball, South American Tier-2 soccer, and Nordic minor hockey (`Allsvenskan`, `Mestis`, `Czech Maxa Liga`).
3. **Calibration & Walk-Forward Backtesting (`scripts/`):**
   - Brier-score and Log-Loss calibration reports comparing model probabilities against closing de-vigged lines across Trust Score brackets.
   - Automated parameter tuning without overfitting (keeping strict walk-forward `kickoff_utc < as_of_utc` boundaries).

## Development Workflow

```bash
# 1. Clone and install dependencies with uv (Python 3.12+)
git clone https://github.com/DrunkCodes/Sports-Tips.git
cd Sports-Tips
cp .env.example .env
uv sync

# 2. Run the unit test suite before submitting a PR
uv run pytest -v

# 3. Run a local live dry-run scan (does not post to Telegram)
uv run python scripts/dryrun_scan.py
```

## Core Engineering Rules
- **Zero Future Leakage:** Every historical query must strictly filter `kickoff_utc < target_match.kickoff_utc`.
- **Keep Channel Output Simple:** Keep heavy math inside `src/engine/`, and keep user-facing Telegram templates (`src/bot/formatter.py`) clean, jargon-free, and readable in 3 seconds.
- **Never Commit Secrets:** Never hardcode `.env` tokens, personal Telegram IDs, or private server credentials.
