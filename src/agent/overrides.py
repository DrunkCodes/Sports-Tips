from __future__ import annotations

import copy
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Strict safety bounds for autonomous/proposed harness mutations
THRESHOLD_BOUNDS: dict[str, tuple[float, float, float]] = {
    # key_path: (min_val, max_val, max_step_per_cycle)
    "scoring.min_publish_trust_score": (68.0, 82.0, 2.0),
    "scoring.extreme_divergence_ev_cap": (22.0, 36.0, 3.0),
    "scoring.derivative_divergence_ev_cap": (30.0, 48.0, 4.0),
}

LEAGUE_MULT_BOUNDS: dict[str, tuple[float, float, float]] = {
    "home_advantage_mult": (0.88, 1.15, 0.04),
    "tempo_mult": (0.88, 1.15, 0.04),
    "card_strictness_mult": (0.88, 1.18, 0.05),
    "fatigue_sensitivity_mult": (0.88, 1.30, 0.05),
    "standings_urgency_mult": (0.40, 1.25, 0.05),
}


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _get_nested(d: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    cur: Any = d
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _set_nested(d: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = d
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


class LearnedOverridesStore:
    """
    Stores approved Harness²-Lite mutations in `data/learned_overrides.yaml` (mounted volume)
    so verified learning survives Docker rebuilds while keeping git-tracked base configs clean.
    Every mutation creates a timestamped rollback snapshot in `data/knowledge/override_history/`.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.overrides_path = data_dir / "learned_overrides.yaml"
        self.history_dir = data_dir / "knowledge" / "override_history"
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        if not self.overrides_path.exists():
            return {"thresholds": {}, "league_profiles": {}}
        raw = yaml.safe_load(self.overrides_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return {"thresholds": {}, "league_profiles": {}}
        raw.setdefault("thresholds", {})
        raw.setdefault("league_profiles", {})
        return raw

    def _snapshot_current(self) -> Path | None:
        if not self.overrides_path.exists():
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        snap = self.history_dir / f"overrides_{ts}.yaml"
        shutil.copy2(self.overrides_path, snap)
        return snap

    def apply_mutation(
        self,
        mutation: dict[str, Any],
        current_thresholds: dict[str, Any],
        current_league_profiles: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        """
        Applies a single strictly bounded mutation to `learned_overrides.yaml`.
        Supported `target_type`:
          - "threshold": {"key": "scoring.min_publish_trust_score", "new_value": 73}
          - "block_league_market": {"league_id": "eng_epl", "market_code": "corners_total"}
          - "league_multiplier": {"league_id": "esp_laliga", "field": "card_strictness_mult", "new_value": 1.12}
          - "league_flag": {"league_id": "ned_eredivisie", "field": "block_under_locks", "new_value": True}
        """
        t_type = str(mutation.get("target_type") or "")
        state = self.load()

        if t_type == "threshold":
            key = str(mutation.get("key") or "")
            if key not in THRESHOLD_BOUNDS:
                return (False, f"Threshold key '{key}' is not in the safe mutable allowlist.")
            lo, hi, max_step = THRESHOLD_BOUNDS[key]
            cur_val = float(_get_nested(current_thresholds, key, lo))
            req_val = float(mutation.get("new_value", cur_val))
            # Enforce bounded step per weekly cycle
            delta = max(-max_step, min(max_step, req_val - cur_val))
            bounded = max(lo, min(hi, cur_val + delta))
            final_val: int | float = int(round(bounded)) if key.endswith("score") else round(bounded, 1)
            self._snapshot_current()
            _set_nested(state["thresholds"], key, final_val)
            self.overrides_path.write_text(yaml.safe_dump(state, sort_keys=False), encoding="utf-8")
            return (True, f"Updated `{key}`: {cur_val:g} → {final_val:g} (saved to persistent overrides).")

        if t_type == "block_league_market":
            lg_id = str(mutation.get("league_id") or "").strip()
            mcode = str(mutation.get("market_code") or "").strip()
            if not lg_id or not mcode:
                return (False, "league_id and market_code are required.")
            self._snapshot_current()
            lg_ov = state["league_profiles"].setdefault(lg_id, {})
            blocked = list(lg_ov.get("blocked_markets") or [])
            if mcode not in blocked:
                blocked.append(mcode)
            lg_ov["blocked_markets"] = blocked
            self.overrides_path.write_text(yaml.safe_dump(state, sort_keys=False), encoding="utf-8")
            return (True, f"Blocked `{mcode}` in `{lg_id}` (saved to persistent overrides).")

        if t_type == "league_multiplier":
            lg_id = str(mutation.get("league_id") or "").strip()
            field = str(mutation.get("field") or "").strip()
            if not lg_id or field not in LEAGUE_MULT_BOUNDS:
                return (False, f"Multiplier field '{field}' is not in the safe allowlist.")
            lo, hi, max_step = LEAGUE_MULT_BOUNDS[field]
            base_lg = (current_league_profiles or {}).get(lg_id) or {}
            cur_val = float(base_lg.get(field, 1.0))
            req_val = float(mutation.get("new_value", cur_val))
            delta = max(-max_step, min(max_step, req_val - cur_val))
            bounded = round(max(lo, min(hi, cur_val + delta)), 3)
            self._snapshot_current()
            lg_ov = state["league_profiles"].setdefault(lg_id, {})
            lg_ov[field] = bounded
            self.overrides_path.write_text(yaml.safe_dump(state, sort_keys=False), encoding="utf-8")
            return (True, f"Updated `{lg_id}.{field}`: {cur_val:.3f} → {bounded:.3f}.")

        if t_type == "league_flag":
            lg_id = str(mutation.get("league_id") or "").strip()
            field = str(mutation.get("field") or "").strip()
            if not lg_id or field != "block_under_locks":
                return (False, f"Flag '{field}' is not in the safe allowlist.")
            val = bool(mutation.get("new_value", False))
            self._snapshot_current()
            lg_ov = state["league_profiles"].setdefault(lg_id, {})
            lg_ov[field] = val
            self.overrides_path.write_text(yaml.safe_dump(state, sort_keys=False), encoding="utf-8")
            return (True, f"Set `{lg_id}.{field}` = {val}.")

        return (False, f"Unsupported mutation type: {t_type}")

    def rollback_last(self) -> tuple[bool, str]:
        snaps = sorted(self.history_dir.glob("overrides_*.yaml"))
        if not snaps:
            if self.overrides_path.exists():
                self.overrides_path.unlink()
                return (True, "Removed learned_overrides.yaml — reverted cleanly to base configs.")
            return (False, "No learned overrides or rollback snapshots exist.")
        latest = snaps[-1]
        shutil.copy2(latest, self.overrides_path)
        latest.unlink(missing_ok=True)
        return (True, f"Rolled back learned overrides to snapshot `{latest.name}`.")
