"""Distributed three-tier (P0 pilots -> P1 core -> 5%-gated P2), auto-scheduled queue runner for Batch v17.

Execution Priority Order (strictly enforced in both forward GPU & backward CPU directions):
  - Priority 0 (51 arms — Small-Scale Pilots & Never-Run Experiments, RUNS FIRST!):
      * v17-P0-ZeroAnneal  (18 arms): Continue from completed v15 checkpoints on 6 core maps
        (3m, 8m, 25m, MMM, 3s5z, 1c3s5z x pool-all9 x dyim-v3-zero x 3 seeds, +3k eps)
        with adaptive zero-exploration cooling (T: 0.08 -> 0.01, ent: 0.05 -> 0.0).
      * v17-P0-EgateSMAC   (15 arms): Native SMAC core-5 (3m, 2s3z, MMM, 3s5z, 1c3s5z x pool-all9
        x dyim-v3-egate x 3 seeds) validating Unit-Adaptive Engagement-Gated IM +
        Closed-Loop Adaptive Zero-Exploration Annealing (T: 1.0 -> 0.01, ent: 1.0 -> 0.0).
      * v17-P0-UnderBudget (18 arms): Uniformly expanded budgets on previously under-budgeted hard maps
        (5m_vs_6m: 24k, 10m_vs_11m: 28k, MMM2: 30k x pool-all9 x dyim-v3-egate & onpolicy-mappo x 3 seeds)
        with curriculum warmup (0.25) + adaptive zero-exploration annealing.

  - Priority 1 (432 arms — Custom Mirrored Formations Core Suite: DyIM-egate, R-MAPPO, QMIX x 3 seeds):
      * 24 custom mirrored scenarios on SC2BA COMMON.SC2Map (4 rosters x 3 styles x 2 exact mirrors):
          - 8m (homogeneous 8M), MMM (heterogeneous 7M+2Mr+1Md), 3s5z (5Z+3S), 1c3s5z (1C+3S+5Z)
          - Styles: tight/tightm (interleaved pockets), surr/surrm (encirclement), rand/randm (seeded random pockets)
      * v17-P1-Bot  (216 arms): 24 custom scenarios x fixed-bot x 3 core algos x 3 seeds
      * v17-P1-Pool (216 arms): 24 custom scenarios x pool-all9 x 3 core algos x 3 seeds

  - Priority 2 (576 arms — Remaining Baselines: VDN, IQL, QTRAN, COMA x 3 seeds):
      * v17-P2-Bot  (288 arms): 24 custom scenarios x fixed-bot x 4 other algos x 3 seeds
      * v17-P2-Pool (288 arms): 24 custom scenarios x pool-all9 x 4 other algos x 3 seeds
      * Automatically unlocked ONLY once P0+P1 unfinished arms drop to <= 5% (<= 24 / 483 remaining).

Auto GPU/CPU Scheduling:
  - Reuses the deterministic zero-LLM resource probe & placement engine from v15/v16
    (hot-reloads v17_dispatch_policy.json with fallback to v16/v15 policy).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Condition, Thread
from time import perf_counter, sleep
from typing import Dict, List, Optional, Sequence, Set, Tuple
import zipfile

from bch.records import write_json
from .v17_gpu_guard import card_state, eligible, retry_policy

from .config import V14_EPISODE_BUDGETS
from .custom_formations import (
    CUSTOM_FORMATIONS,
    V17_ALL_CUSTOM_SCENARIOS,
    V17_CUSTOM_RAND_SCENARIOS,
    V17_CUSTOM_SCENARIOS,
)
from .v14_distributed import (
    LEGACY_FINAL_EPISODES,
    ROLLING_WINDOW,
    SC2BA_TEST_REPEATS,
    STALEMATE_WINDOW,
    V14_STAGE1_SEEDS,
    _detect_sc2_path,
    _dyim_v3_base_flags,
    iso_now,
    post_wnc_report,
)
from .v15_distributed import (
    DEFAULT_V15_POLICY,
    V15_EVAL_EVERY_EPISODES,
    V15_LEGACY_EVAL_GAMES,
    V15_SC2BA_VAL_REPEATS,
    _probe_live_host_resources,
    _select_auto_target,
    _tail_episodes_for,
)

BATCH_ID = "v17_custom_formations"
DEFAULT_V17_ROOT = Path(__file__).resolve().parent / "runs" / BATCH_ID
MANIFEST_FILENAME = "v17_queue_manifest.json"
POLICY_FILENAME = "v17_dispatch_policy.json"
DECISIONS_FILENAME = "v17_scheduler_decisions.jsonl"

# Adaptive zero-exploration annealing defaults (closed-loop, performance-driven)
V17_ANNEAL_TEMP_START = 1.0
V17_ANNEAL_TEMP_END = 0.01
V17_ANNEAL_ENTROPY_START_FRAC = 1.0
V17_ANNEAL_ENTROPY_END_FRAC = 0.0
V17_P2_UNLOCK_REMAINING_FRAC = 0.05

# P0 pilot definitions
V17_P0_ZERO_ANNEAL_SCENARIOS: Tuple[str, ...] = ("3m", "8m", "25m", "MMM", "3s5z", "1c3s5z")
V17_P0_ZERO_ANNEAL_EXTRA_EPISODES = 3000

V17_P0_EGATE_SMAC_SCENARIOS: Tuple[str, ...] = ("3m", "2s3z", "MMM", "3s5z", "1c3s5z")

V17_P0_UNDERBUDGET_EPISODES: Dict[str, int] = {
    "5m_vs_6m": 24000,     # expanded from 15k (+60%)
    "10m_vs_11m": 28000,   # expanded from 18k (+56%)
    "MMM2": 30000,         # expanded from 18k (+67%)
}

V17_REGIMES: Tuple[str, ...] = ("fixed-bot", "pool-all9")

V17_P1_METHODS: Tuple[Tuple[str, str, str], ...] = (
    # (kind, algo, method_id)
    ("dyim", "dyim", "dyim-v3-egate"),
    ("baseline", "mappo", "onpolicy-mappo"),
    ("baseline", "qmix", "pymarl-qmix"),
)

V17_P2_METHODS: Tuple[Tuple[str, str, str], ...] = (
    ("baseline", "vdn", "pymarl-vdn"),
    ("baseline", "iql", "pymarl-iql"),
    ("baseline", "qtran", "pymarl-qtran"),
    ("baseline", "coma", "pymarl-coma"),
)

V17_ALL_METHODS: Tuple[str, ...] = (
    "dyim-v3-zero",
    "dyim-v3-egate",
    "onpolicy-mappo",
    "pymarl-qmix",
    "pymarl-vdn",
    "pymarl-iql",
    "pymarl-qtran",
    "pymarl-coma",
)

V17_TRACK_PRIORITY: Tuple[str, ...] = (
    "v17-P0-ZeroAnneal",
    "v17-P0-EgateSMAC",
    "v17-P0-UnderBudget",
    "v17-P1-Bot",
    "v17-P1-Pool",
    "v17-P2-Bot",
    "v17-P2-Pool",
)


def _base_adaptive_fields(
    *,
    temp_start: float = V17_ANNEAL_TEMP_START,
    temp_end: float = V17_ANNEAL_TEMP_END,
    ent_start: float = V17_ANNEAL_ENTROPY_START_FRAC,
    ent_end: float = V17_ANNEAL_ENTROPY_END_FRAC,
    min_progress: float = 0.25,
    force_start_progress: float = 0.72,
    target_wr: float = 0.62,
    collapse_drop: float = 0.12,
    stale_guard: float = 0.18,
    cool_rate: float = 0.06,
) -> dict:
    return {
        "adaptive_anneal": True,
        "anneal_tail_episodes": 0,
        "anneal_temp_start": float(temp_start),
        "anneal_temp_end": float(temp_end),
        "anneal_entropy_start_frac": float(ent_start),
        "anneal_entropy_end_frac": float(ent_end),
        "adaptive_anneal_min_progress": float(min_progress),
        "adaptive_anneal_force_start_progress": float(force_start_progress),
        "adaptive_anneal_target_wr": float(target_wr),
        "adaptive_anneal_collapse_drop": float(collapse_drop),
        "adaptive_anneal_stale_guard": float(stale_guard),
        "adaptive_anneal_cool_rate": float(cool_rate),
    }


def _make_p0_zero_anneal_spec(scenario: str, seed: int) -> dict:
    v14_base = int(V14_EPISODE_BUDGETS[scenario])
    v15_tail = int(_tail_episodes_for(scenario))
    v15_end_ep = v14_base + v15_tail
    total_ep = v15_end_ep + V17_P0_ZERO_ANNEAL_EXTRA_EPISODES
    method = "dyim-v3-zero"
    regime = "pool-all9"
    spec: dict = {
        "arm_key": f"{scenario}/{regime}/{method}/seed_{int(seed)}",
        "priority": 0,
        "track": "v17-P0-ZeroAnneal",
        "scenario": scenario,
        "base_scenario": scenario,
        "formation_kind": "native_smac",
        "mirrored": False,
        "mirror_pair": None,
        "category": "pilot_zero_anneal",
        "regime": regime,
        "method": method,
        "algo": "dyim",
        "seed": int(seed),
        "kind": "dyim",
        "base_train_episodes": v15_end_ep,
        "train_episodes": total_ep,
        "train_steps": total_ep,
        "eval_every_episodes": V15_EVAL_EVERY_EPISODES,
        "val_use_test_layouts": True,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        "parent_batch": "v15_anneal_eval",
        "parent_rel_arm": f"{scenario}/{regime}/dyim-v3/seed_{int(seed)}",
        "im_engage_gate": False,
        **_base_adaptive_fields(
            temp_start=0.08,
            temp_end=0.01,
            ent_start=0.05,
            ent_end=0.0,
            min_progress=0.0,
            force_start_progress=0.25,
            target_wr=0.50,
            cool_rate=0.08,
        ),
    }
    spec.update(_dyim_v3_base_flags())
    return spec


def _make_p0_egate_smac_spec(scenario: str, seed: int) -> dict:
    v14_base = int(V14_EPISODE_BUDGETS[scenario])
    v15_tail = int(_tail_episodes_for(scenario))
    total_ep = v14_base + v15_tail
    method = "dyim-v3-egate"
    regime = "pool-all9"
    spec: dict = {
        "arm_key": f"{scenario}/{regime}/{method}/seed_{int(seed)}",
        "priority": 0,
        "track": "v17-P0-EgateSMAC",
        "scenario": scenario,
        "base_scenario": scenario,
        "formation_kind": "native_smac",
        "mirrored": False,
        "mirror_pair": None,
        "category": "pilot_egate_smac",
        "regime": regime,
        "method": method,
        "algo": "dyim",
        "seed": int(seed),
        "kind": "dyim",
        "base_train_episodes": v14_base,
        "train_episodes": total_ep,
        "train_steps": total_ep,
        "eval_every_episodes": V15_EVAL_EVERY_EPISODES,
        "val_use_test_layouts": True,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        "im_engage_gate": True,
        "im_gate_mode": "unit_adaptive",
        "im_gate_on_margin": 1.0,
        "im_gate_off_margin": 4.0,
        "im_gate_melee_floor": 2.5,
        **_base_adaptive_fields(),
    }
    spec.update(_dyim_v3_base_flags())
    return spec


def _make_p0_underbudget_spec(scenario: str, kind: str, algo: str, method: str, seed: int) -> dict:
    total_ep = int(V17_P0_UNDERBUDGET_EPISODES[scenario])
    base_ep = int(round(total_ep * 0.80))
    regime = "pool-all9"
    spec: dict = {
        "arm_key": f"{scenario}/{regime}/{method}/seed_{int(seed)}",
        "priority": 0,
        "track": "v17-P0-UnderBudget",
        "scenario": scenario,
        "base_scenario": scenario,
        "formation_kind": "native_smac_expanded",
        "mirrored": False,
        "mirror_pair": None,
        "category": "pilot_underbudget",
        "regime": regime,
        "method": method,
        "algo": algo,
        "seed": int(seed),
        "kind": kind,
        "base_train_episodes": base_ep,
        "train_episodes": total_ep,
        "train_steps": total_ep,
        "eval_every_episodes": V15_EVAL_EVERY_EPISODES,
        "val_use_test_layouts": True,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        "curriculum_warmup_frac": 0.25,
        "curriculum_bot_start_prob": 0.85,
        **_base_adaptive_fields(min_progress=0.35, force_start_progress=0.75, target_wr=0.55),
    }
    if kind == "dyim":
        spec.update(_dyim_v3_base_flags())
        spec["im_engage_gate"] = True
        spec["im_gate_mode"] = "unit_adaptive"
        spec["im_gate_on_margin"] = 1.0
        spec["im_gate_off_margin"] = 4.0
        spec["im_gate_melee_floor"] = 2.5
    return spec


def _make_v17_custom_spec(
    *,
    priority: int,
    track: str,
    scenario: str,
    regime: str,
    kind: str,
    algo: str,
    method: str,
    seed: int,
) -> dict:
    cf = CUSTOM_FORMATIONS[scenario]
    base_ep = int(cf.base_episodes)
    tail_ep = int(cf.anneal_tail_episodes)
    total_ep = base_ep + tail_ep
    arm_key = f"{scenario}/{regime}/{method}/seed_{int(seed)}"
    spec: dict = {
        "arm_key": arm_key,
        "priority": int(priority),
        "track": track,
        "scenario": scenario,
        "base_scenario": cf.base_scenario,
        "formation_kind": cf.formation_kind,
        "mirrored": cf.mirrored,
        "mirror_pair": cf.mirror_pair,
        "category": cf.category,
        "regime": regime,
        "method": method,
        "algo": algo,
        "seed": int(seed),
        "kind": kind,
        "base_train_episodes": base_ep,
        "train_episodes": total_ep,
        "train_steps": total_ep,
        "eval_every_episodes": V15_EVAL_EVERY_EPISODES,
        "val_use_test_layouts": True,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        **_base_adaptive_fields(),
    }
    if kind == "dyim":
        spec.update(_dyim_v3_base_flags())
        spec["im_engage_gate"] = True
        spec["im_gate_mode"] = "unit_adaptive"
        spec["im_gate_on_margin"] = 1.0
        spec["im_gate_off_margin"] = 4.0
        spec["im_gate_melee_floor"] = 2.5
    return spec


def build_v17_manifest(
    seeds: Sequence[int] = V14_STAGE1_SEEDS,
    *,
    p2_unlock_remaining_frac: float = V17_P2_UNLOCK_REMAINING_FRAC,
) -> dict:
    """Build deterministic three-tier manifest (P0=51 pilots, P1=432 core, P2=576 other = 1,059 arms)."""
    raw_specs: List[dict] = []

    # Priority 0 (RUNS FIRST): small-scale fast pilots & brand-new never-run experiments
    # Seed-major inside each pilot track so seed_101 finishes fastest for quick validation!
    for seed in seeds:
        for sc in V17_P0_ZERO_ANNEAL_SCENARIOS:
            raw_specs.append(_make_p0_zero_anneal_spec(sc, seed))
    for seed in seeds:
        for sc in V17_P0_EGATE_SMAC_SCENARIOS:
            raw_specs.append(_make_p0_egate_smac_spec(sc, seed))
    for seed in seeds:
        for sc in V17_P0_UNDERBUDGET_EPISODES:
            for kind, algo, method in (
                ("dyim", "dyim", "dyim-v3-egate"),
                ("baseline", "mappo", "onpolicy-mappo"),
            ):
                raw_specs.append(_make_p0_underbudget_spec(sc, kind, algo, method, seed))

    # Order custom scenarios with brand-new random mirrored formations first, then tight, then surr
    ordered_custom = list(V17_CUSTOM_RAND_SCENARIOS) + list(V17_CUSTOM_SCENARIOS)

    # Priority 1: DyIM-egate, R-MAPPO, QMIX x 3 seeds on all 24 custom mirrored formations
    for regime, track in (("fixed-bot", "v17-P1-Bot"), ("pool-all9", "v17-P1-Pool")):
        for seed in seeds:
            for sc in ordered_custom:
                for kind, algo, method in V17_P1_METHODS:
                    raw_specs.append(
                        _make_v17_custom_spec(
                            priority=1,
                            track=track,
                            scenario=sc,
                            regime=regime,
                            kind=kind,
                            algo=algo,
                            method=method,
                            seed=seed,
                        )
                    )

    # Priority 2: VDN, IQL, QTRAN, COMA x 3 seeds (unlocked automatically when P0+P1 remaining <= 5%)
    for regime, track in (("fixed-bot", "v17-P2-Bot"), ("pool-all9", "v17-P2-Pool")):
        for seed in seeds:
            for sc in ordered_custom:
                for kind, algo, method in V17_P2_METHODS:
                    raw_specs.append(
                        _make_v17_custom_spec(
                            priority=2,
                            track=track,
                            scenario=sc,
                            regime=regime,
                            kind=kind,
                            algo=algo,
                            method=method,
                            seed=seed,
                        )
                    )

    groups: List[dict] = []
    seen_keys: Set[str] = set()
    for idx, sp in enumerate(raw_specs):
        ak = sp["arm_key"]
        if ak in seen_keys:
            raise ValueError(f"Duplicate v17 arm_key detected: {ak}")
        seen_keys.add(ak)
        sp["index"] = idx
        groups.append({
            "index": idx,
            "priority": sp["priority"],
            "group_id": f"{sp['track']}/{ak}",
            "track": sp["track"],
            "scenario": sp["scenario"],
            "regime": sp["regime"],
            "seed": sp["seed"],
            "methods": [sp["method"]],
            "train_steps": sp["train_episodes"],
            "train_episodes": sp["train_episodes"],
            "base_train_episodes": sp["base_train_episodes"],
            "anneal_tail_episodes": sp["anneal_tail_episodes"],
            "adaptive_anneal": bool(sp.get("adaptive_anneal", False)),
            "eval_every_episodes": sp["eval_every_episodes"],
            "spec": sp,
        })

    p0_total = sum(1 for sp in raw_specs if sp["priority"] == 0)
    p1_total = sum(1 for sp in raw_specs if sp["priority"] == 1)
    p2_total = sum(1 for sp in raw_specs if sp["priority"] == 2)
    gate_base_total = p0_total + p1_total
    unlock_rem = int(math.floor(gate_base_total * float(p2_unlock_remaining_frac) + 1e-9))

    return {
        "format": "hrl-v2-v17-manifest-v2",
        "batch_id": BATCH_ID,
        "created_at": iso_now(),
        "budget_unit": "episodes",
        "seeds": list(seeds),
        "scenarios": sorted({sp["scenario"] for sp in raw_specs}),
        "custom_scenarios": list(ordered_custom),
        "regimes": list(V17_REGIMES),
        "methods": list(V17_ALL_METHODS),
        "priority0_tracks": ["v17-P0-ZeroAnneal", "v17-P0-EgateSMAC", "v17-P0-UnderBudget"],
        "priority1_methods": [m for _, _, m in V17_P1_METHODS],
        "priority2_methods": [m for _, _, m in V17_P2_METHODS],
        "priority0_arms": p0_total,
        "priority1_arms": p1_total,
        "priority2_arms": p2_total,
        "p2_unlock_remaining_frac": float(p2_unlock_remaining_frac),
        "p2_unlock_remaining_arms": unlock_rem,
        "adaptive_anneal": True,
        "anneal_temp_start": V17_ANNEAL_TEMP_START,
        "anneal_temp_end": V17_ANNEAL_TEMP_END,
        "anneal_entropy_end_frac": V17_ANNEAL_ENTROPY_END_FRAC,
        "im_gate_mode": "unit_adaptive",
        "eval_every_episodes": V15_EVAL_EVERY_EPISODES,
        "val_use_test_layouts": True,
        "legacy_eval_games": V15_LEGACY_EVAL_GAMES,
        "sc2ba_val_repeats": V15_SC2BA_VAL_REPEATS,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        "total_groups": len(groups),
        "total_arms": len(groups),
        "groups": groups,
    }


def load_dispatch_policy(out_root: Path) -> dict:
    """Hot-reload live v17 GPU/CPU dispatch policy (falling back cleanly to v16/v15 policy)."""
    merged = dict(DEFAULT_V15_POLICY)
    candidates = (
        out_root / POLICY_FILENAME,
        out_root.parent / "v16_pymarl_baselines" / "v16_dispatch_policy.json",
        out_root.parent / "v15_anneal_eval" / "v15_dispatch_policy.json",
    )
    for cand in candidates:
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if k in merged or k in ("updated_at", "updated_by"):
                            merged[k] = v
                    break
            except Exception:
                pass
    merged["allowed_gpus"] = [int(g) for g in (merged.get("allowed_gpus") or []) if isinstance(g, int) or str(g).isdigit()]
    merged["blocked_gpus"] = [int(g) for g in (merged.get("blocked_gpus") or []) if isinstance(g, int) or str(g).isdigit()]
    merged["shared_allow_gpus"] = [int(g) for g in (merged.get("shared_allow_gpus") or []) if isinstance(g, int) or str(g).isdigit()]
    return merged


def _arm_dir(root: Path, spec: dict) -> Path:
    return root / "arms" / spec["scenario"] / spec["regime"] / spec["method"] / f"seed_{spec['seed']}"


def _is_valid_ckpt(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 10240 and zipfile.is_zipfile(path)


def _resolve_parent_ckpt(out_root: Path, spec: dict) -> Optional[Path]:
    parent_batch = spec.get("parent_batch")
    parent_rel = spec.get("parent_rel_arm")
    if not parent_batch or not parent_rel:
        return None
    parent_dir = out_root.parent / str(parent_batch) / "arms" / str(parent_rel)
    for fname in ("checkpoint_final.pt", "checkpoint_latest.pt"):
        cand = parent_dir / fname
        if _is_valid_ckpt(cand):
            return cand
    return None


def compute_priority1_gate(
    out_root: Path,
    p01_specs: Sequence[dict],
    *,
    unlock_remaining_frac: float = V17_P2_UNLOCK_REMAINING_FRAC,
) -> dict:
    """Evaluate the P0+P1 <= 5% remaining gate controlling Priority-2 launch."""
    p01_total = len(p01_specs)
    p01_done = sum(1 for sp in p01_specs if (_arm_dir(out_root, sp) / "done.json").is_file())
    p01_remaining = max(0, p01_total - p01_done)
    rem_frac = (p01_remaining / float(p01_total)) if p01_total > 0 else 0.0
    threshold_rem = int(math.floor(p01_total * float(unlock_remaining_frac) + 1e-9))
    unlocked = (p01_total == 0) or (p01_remaining <= threshold_rem)
    return {
        "p1_total": p01_total,
        "p1_completed": p01_done,
        "p1_remaining": p01_remaining,
        "p1_remaining_frac": round(rem_frac, 4),
        "p1_remaining_pct": round(rem_frac * 100.0, 2),
        "unlock_remaining_frac": float(unlock_remaining_frac),
        "unlock_threshold_remaining": threshold_rem,
        "p2_unlocked": bool(unlocked),
    }


def _has_fresh_running_status(arm_dir: Path, max_age_sec: float = 600.0) -> bool:
    st_p = arm_dir / "status.json"
    if not st_p.is_file():
        return False
    try:
        st_obj = json.loads(st_p.read_text(encoding="utf-8"))
        if st_obj.get("state") != "running":
            return False
        upd_raw = st_obj.get("updated_at")
        if upd_raw:
            upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
            if (datetime.now(timezone.utc) - upd_dt).total_seconds() < max_age_sec:
                return True
        if (datetime.now(timezone.utc).timestamp() - st_p.stat().st_mtime) < max_age_sec:
            return True
    except Exception:
        pass
    return False


def _read_saved_episodes(arm_dir: Path, default_ep: int = 0) -> int:
    best = int(default_ep)
    for fn, key in (
        ("codebook_evolution.jsonl", "episodes"),
        ("train_log.jsonl", "episodes"),
        ("frozen_eval_500.jsonl", "checkpoint_episodes"),
    ):
        p = arm_dir / fn
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
            tail = raw[-4096:].decode("utf-8", errors="ignore")
            for ln in reversed(tail.splitlines()):
                ln = ln.strip()
                if not ln.startswith("{"):
                    continue
                val = json.loads(ln).get(key)
                if isinstance(val, (int, float)) and int(val) > best:
                    best = int(val)
                break
        except Exception:
            pass
    st_p = arm_dir / "status.json"
    if st_p.is_file():
        try:
            st_ep = json.loads(st_p.read_text(encoding="utf-8")).get("steps")
            if isinstance(st_ep, (int, float)) and int(st_ep) > best:
                best = int(st_ep)
        except Exception:
            pass
    return best


def _is_arm_idle_unclaimed(out_root: Path, spec: dict, host_id: str) -> bool:
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        return False
    if _has_fresh_running_status(arm_dir, max_age_sec=600.0):
        return False
    st_p = arm_dir / "status.json"
    if st_p.is_file():
        try:
            st_obj = json.loads(st_p.read_text(encoding="utf-8"))
            st_state = st_obj.get("state")
            if st_state in ("blocked", "failed", "error"):
                return False
            if st_state == "running" and st_obj.get("host_id") != host_id:
                upd_raw = st_obj.get("updated_at")
                if upd_raw:
                    upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
                    if (datetime.now(timezone.utc) - upd_dt).total_seconds() < 3600:
                        return False
        except Exception:
            pass
    lock_p = arm_dir / ".claim.lock"
    if lock_p.is_file():
        try:
            if (datetime.now(timezone.utc).timestamp() - lock_p.stat().st_mtime) < 7200:
                return False
        except Exception:
            pass
    return True


def _try_claim_arm(arm_dir: Path, host_id: str) -> bool:
    arm_dir.mkdir(parents=True, exist_ok=True)
    if _has_fresh_running_status(arm_dir, max_age_sec=600.0):
        return False
    lock_p = arm_dir / ".claim.lock"
    if lock_p.is_file():
        try:
            if (datetime.now(timezone.utc).timestamp() - lock_p.stat().st_mtime) >= 7200:
                lock_p.unlink(missing_ok=True)
        except Exception:
            pass
    try:
        fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, f"{host_id}:{os.getpid()}:{iso_now()}\n".encode("utf-8"))
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False
    except Exception:
        return True


def _release_claim_arm(arm_dir: Path) -> None:
    try:
        (arm_dir / ".claim.lock").unlink(missing_ok=True)
    except Exception:
        pass


def _write_and_report_status(
    arm_dir: Path,
    spec: dict,
    *,
    state: str,
    host_id: str,
    direction: str,
    gpu: Optional[int],
    episodes: int,
    target_episodes: int,
    env_steps: Optional[int] = None,
    all9_win_rate: Optional[float] = None,
    rolling100_win_rate: Optional[float] = None,
    wall_seconds: Optional[float] = None,
    error: str = "",
    wnc_url: str = "",
) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "batch_id": BATCH_ID,
        "priority": int(spec.get("priority", 1)),
        "arm_key": spec["arm_key"],
        "track": spec["track"],
        "scenario": spec["scenario"],
        "base_scenario": spec.get("base_scenario"),
        "formation_kind": spec.get("formation_kind"),
        "mirrored": spec.get("mirrored"),
        "regime": spec["regime"],
        "method": spec["method"],
        "seed": spec["seed"],
        "state": state,
        "host_id": host_id,
        "direction": direction,
        "gpu": gpu,
        "steps": int(episodes),
        "target_steps": int(target_episodes),
        "episodes": int(episodes),
        "target_episodes": int(target_episodes),
        "base_train_episodes": int(spec["base_train_episodes"]),
        "anneal_tail_episodes": int(spec["anneal_tail_episodes"]),
        "adaptive_anneal": bool(spec.get("adaptive_anneal", False)),
        "env_steps": int(env_steps) if env_steps is not None else None,
        "all9_win_rate": all9_win_rate,
        "rolling100_win_rate": rolling100_win_rate,
        "wall_seconds": wall_seconds,
        "error": error[:800],
        "updated_at": iso_now(),
    }
    write_json(arm_dir / "status.json", payload)
    post_wnc_report(wnc_url, payload)


def _build_v17_command(
    spec: dict,
    arm_dir: Path,
    resume_ckpt: Optional[Path],
    device: str,
) -> List[str]:
    if spec["kind"] == "dyim":
        cmd = [
            sys.executable, "-m", "hrl_v2.run_experiment",
            "--scenario", str(spec["scenario"]),
            "--regime", str(spec["regime"]),
            "--seed", str(spec["seed"]),
            "--train-episodes", str(spec["train_episodes"]),
            "--eval-every-episodes", str(spec.get("eval_every_episodes", V15_EVAL_EVERY_EPISODES)),
            "--rolling-window", str(spec.get("rolling_window", ROLLING_WINDOW)),
            "--val-repeats", str(V15_SC2BA_VAL_REPEATS),
            "--test-repeats", str(SC2BA_TEST_REPEATS),
            "--legacy-eval-episodes", str(V15_LEGACY_EVAL_GAMES),
            "--legacy-final-episodes", str(LEGACY_FINAL_EPISODES),
            "--anneal-tail-episodes", str(spec.get("anneal_tail_episodes", 0)),
            "--anneal-temp-start", str(spec.get("anneal_temp_start", V17_ANNEAL_TEMP_START)),
            "--anneal-temp-end", str(spec.get("anneal_temp_end", V17_ANNEAL_TEMP_END)),
            "--anneal-entropy-start-frac", str(spec.get("anneal_entropy_start_frac", V17_ANNEAL_ENTROPY_START_FRAC)),
            "--anneal-entropy-end-frac", str(spec.get("anneal_entropy_end_frac", V17_ANNEAL_ENTROPY_END_FRAC)),
            "--val-use-test-layouts",
            "--im-mode", str(spec.get("im_mode", "learnable")),
            "--im-kernel", str(spec.get("im_kernel", "range_adaptive")),
            "--im-sigma", str(spec.get("im_sigma", 3.0)),
            "--im-weight-mode", str(spec.get("im_weight_mode", "learnable")),
            "--split-merge-warmup-frac", str(spec.get("split_merge_warmup_frac", 0.30)),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("use_unit_fusion"):
            cmd += ["--use-unit-fusion"]
        if spec.get("use_im_cross_attn"):
            cmd += ["--use-im-cross-attn"]
        if spec.get("adaptive_max_clusters"):
            cmd += ["--adaptive-max-clusters"]
        if spec.get("use_popart"):
            cmd += ["--use-popart"]
        if spec.get("no_engage_zone"):
            cmd += ["--no-engage-zone"]
        if spec.get("im_engage_gate"):
            cmd += [
                "--im-engage-gate",
                "--im-gate-mode", str(spec.get("im_gate_mode", "unit_adaptive")),
                "--im-gate-on-margin", str(spec.get("im_gate_on_margin", 1.0)),
                "--im-gate-off-margin", str(spec.get("im_gate_off_margin", 4.0)),
                "--im-gate-melee-floor", str(spec.get("im_gate_melee_floor", 2.5)),
            ]
    else:
        cmd = [
            sys.executable, "-m", "hrl_v2.run_baseline",
            "--algo", str(spec["algo"]),
            "--scenario", str(spec["scenario"]),
            "--regime", str(spec["regime"]),
            "--seed", str(spec["seed"]),
            "--train-episodes", str(spec["train_episodes"]),
            "--eval-every-episodes", str(spec.get("eval_every_episodes", V15_EVAL_EVERY_EPISODES)),
            "--rolling-window", str(spec.get("rolling_window", ROLLING_WINDOW)),
            "--val-repeats", str(V15_SC2BA_VAL_REPEATS),
            "--test-repeats", str(SC2BA_TEST_REPEATS),
            "--legacy-eval-episodes", str(V15_LEGACY_EVAL_GAMES),
            "--legacy-final-episodes", str(LEGACY_FINAL_EPISODES),
            "--anneal-tail-episodes", str(spec.get("anneal_tail_episodes", 0)),
            "--anneal-temp-start", str(spec.get("anneal_temp_start", V17_ANNEAL_TEMP_START)),
            "--anneal-temp-end", str(spec.get("anneal_temp_end", V17_ANNEAL_TEMP_END)),
            "--anneal-entropy-start-frac", str(spec.get("anneal_entropy_start_frac", V17_ANNEAL_ENTROPY_START_FRAC)),
            "--anneal-entropy-end-frac", str(spec.get("anneal_entropy_end_frac", V17_ANNEAL_ENTROPY_END_FRAC)),
            "--base-milestone-episodes", str(spec["base_train_episodes"]),
            "--val-use-test-layouts",
            "--device", device,
            "--out-dir", str(arm_dir),
        ]

    if spec.get("adaptive_anneal"):
        cmd += [
            "--adaptive-anneal",
            "--adaptive-anneal-min-progress", str(spec.get("adaptive_anneal_min_progress", 0.25)),
            "--adaptive-anneal-force-start-progress", str(spec.get("adaptive_anneal_force_start_progress", 0.72)),
            "--adaptive-anneal-target-wr", str(spec.get("adaptive_anneal_target_wr", 0.62)),
            "--adaptive-anneal-collapse-drop", str(spec.get("adaptive_anneal_collapse_drop", 0.12)),
            "--adaptive-anneal-stale-guard", str(spec.get("adaptive_anneal_stale_guard", 0.18)),
            "--adaptive-anneal-cool-rate", str(spec.get("adaptive_anneal_cool_rate", 0.06)),
        ]
    if spec.get("curriculum_warmup_frac", 0.0) > 0.0:
        cmd += [
            "--curriculum-warmup-frac", str(spec["curriculum_warmup_frac"]),
            "--curriculum-bot-start-prob", str(spec.get("curriculum_bot_start_prob", 0.85)),
        ]
    if resume_ckpt is not None:
        cmd += ["--resume-from", str(resume_ckpt)]
    if spec.get("extended_horizon"):
        cmd += ["--extended-horizon"]
    if spec.get("stalemate_window"):
        cmd += ["--stalemate-window", str(spec["stalemate_window"])]
    return cmd


def _run_one_v17_arm(
    spec: dict,
    *,
    out_root: Path,
    host_id: str,
    direction: str,
    device: str,
    gpu_idx: Optional[int],
    wnc_url: str,
    repo_root: Path,
    pre_claimed: bool = False,
) -> dict:
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        if pre_claimed:
            _release_claim_arm(arm_dir)
        return {"arm_key": spec["arm_key"], "status": "skipped"}

    if not pre_claimed:
        if not _is_arm_idle_unclaimed(out_root, spec, host_id):
            return {"arm_key": spec["arm_key"], "status": "skipped"}
        if not _try_claim_arm(arm_dir, host_id):
            return {"arm_key": spec["arm_key"], "status": "skipped"}

    target_ep = int(spec["train_episodes"])
    latest_ckpt = arm_dir / "checkpoint_latest.pt"
    resume_ckpt: Optional[Path] = latest_ckpt if _is_valid_ckpt(latest_ckpt) else None
    resume_tag = "latest" if resume_ckpt is not None else "fresh"
    if latest_ckpt.exists() and resume_ckpt is None:
        try:
            latest_ckpt.unlink()
        except Exception:
            pass
    if resume_ckpt is None and spec.get("parent_batch"):
        parent_ckpt = _resolve_parent_ckpt(out_root, spec)
        if parent_ckpt is None:
            _write_and_report_status(
                arm_dir, spec,
                state="blocked",
                host_id=host_id,
                direction=direction,
                gpu=gpu_idx,
                episodes=0,
                target_episodes=target_ep,
                error=f"Missing parent checkpoint in {spec['parent_batch']}/{spec.get('parent_rel_arm')}",
                wnc_url=wnc_url,
            )
            _release_claim_arm(arm_dir)
            return {"arm_key": spec["arm_key"], "status": "blocked", "error": "missing parent checkpoint"}
        resume_ckpt = parent_ckpt
        resume_tag = f"parent:{spec['parent_batch']}"

    start_ep = _read_saved_episodes(arm_dir, int(spec["base_train_episodes"]) if resume_tag.startswith("parent:") else 0) if resume_ckpt is not None else 0

    _write_and_report_status(
        arm_dir, spec,
        state="running",
        host_id=host_id,
        direction=direction,
        gpu=gpu_idx,
        episodes=start_ep,
        target_episodes=target_ep,
        wnc_url=wnc_url,
    )

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(repo_root)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    sc2_path = _detect_sc2_path(repo_root)
    if sc2_path:
        env["SC2PATH"] = sc2_path
    tmp_dir = out_root / ".tmp" / f"{spec['scenario']}_{spec['regime']}_{spec['method']}_s{spec['seed']}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    if device == "cuda" and gpu_idx is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        child_device = "cuda"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        child_device = "cpu"

    env["HRL_V2_STATUS_META"] = json.dumps({
        "batch_id": BATCH_ID,
        "priority": int(spec.get("priority", 1)),
        "arm_key": spec["arm_key"],
        "track": spec["track"],
        "scenario": spec["scenario"],
        "regime": spec["regime"],
        "method": spec["method"],
        "seed": spec["seed"],
        "host_id": host_id,
        "direction": direction,
        "gpu": gpu_idx,
    }, ensure_ascii=False)

    cmd = _build_v17_command(spec, arm_dir, resume_ckpt, child_device)
    log_path = arm_dir / "run.log"
    t0 = perf_counter()
    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(
                f"\n=== [{iso_now()}] v17 P{spec['priority']} start host={host_id} dev={child_device} gpu={gpu_idx} "
                f"resume={resume_tag} ep={start_ep}->{target_ep} ===\n"
            )
            log_fh.flush()
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                check=False,
            )
        wall = round(perf_counter() - t0, 2)
        if proc.returncode == 0 and (arm_dir / "done.json").is_file():
            done_data = json.loads((arm_dir / "done.json").read_text(encoding="utf-8"))
            done_data["batch_id"] = BATCH_ID
            done_data["priority"] = int(spec["priority"])
            done_data["host_id"] = host_id
            done_data["direction"] = direction
            done_data["gpu"] = gpu_idx
            write_json(arm_dir / "done.json", done_data)
            wr = done_data.get("all9_win_rate")
            r100 = done_data.get("rolling100_win_rate")
            _write_and_report_status(
                arm_dir, spec,
                state="completed",
                host_id=host_id,
                direction=direction,
                gpu=gpu_idx,
                episodes=int(done_data.get("train_episodes") or target_ep),
                target_episodes=target_ep,
                env_steps=done_data.get("train_steps"),
                all9_win_rate=round(float(wr) * 100.0, 2) if wr is not None else None,
                rolling100_win_rate=round(float(r100) * 100.0, 2) if r100 is not None else None,
                wall_seconds=wall,
                wnc_url=wnc_url,
            )
            return {"arm_key": spec["arm_key"], "status": "completed", "wall_seconds": wall}

        tail_err = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            tail_err = "\n".join(lines[-8:])
        except Exception:
            pass
        err_msg = f"Exit code {proc.returncode}: {tail_err}"
        _write_and_report_status(
            arm_dir, spec,
            state="blocked",
            host_id=host_id,
            direction=direction,
            gpu=gpu_idx,
            episodes=_read_saved_episodes(arm_dir, start_ep),
            target_episodes=target_ep,
            wall_seconds=wall,
            error=err_msg,
            wnc_url=wnc_url,
        )
        return {"arm_key": spec["arm_key"], "status": "blocked", "error": err_msg[:300]}
    finally:
        _release_claim_arm(arm_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _load_or_init_manifest(out_root: Path, *, seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    mpath = out_root / MANIFEST_FILENAME
    if mpath.is_file():
        return json.loads(mpath.read_text(encoding="utf-8"))
    manifest = build_v17_manifest(seeds=seeds)
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(mpath, manifest)
    return manifest


def cmd_init(args) -> None:
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else V14_STAGE1_SEEDS
    manifest = build_v17_manifest(seeds=seeds, p2_unlock_remaining_frac=float(args.p2_unlock_frac))
    mpath = out_root / MANIFEST_FILENAME
    write_json(mpath, manifest)

    # Always refresh or initialize v17_dispatch_policy.json inheriting live v16/v15 policy
    ppath = out_root / POLICY_FILENAME
    pol = load_dispatch_policy(out_root)
    pol["updated_at"] = iso_now()
    pol["updated_by"] = "v17_init"
    write_json(ppath, pol)

    gate_base = manifest["priority0_arms"] + manifest["priority1_arms"]
    print(
        f"[INIT {BATCH_ID}] wrote {manifest['total_arms']} arms "
        f"(P0={manifest['priority0_arms']} [ZeroAnneal/EgateSMAC/UnderBudget], "
        f"P1={manifest['priority1_arms']} [24 Custom x DyIM-egate/MAPPO/QMIX], "
        f"P2={manifest['priority2_arms']} [24 Custom x VDN/IQL/QTRAN/COMA], "
        f"P2 unlocks when P0+P1 remaining <= {manifest['p2_unlock_remaining_arms']} / {gate_base} "
        f"[{manifest['p2_unlock_remaining_frac']*100:.1f}%]) -> {mpath}",
        flush=True,
    )


def cmd_status(args) -> None:
    out_root = Path(args.out_root).resolve()
    manifest = _load_or_init_manifest(out_root)
    p01_specs = [g["spec"] for g in manifest["groups"] if int(g.get("priority", g["spec"].get("priority", 1))) <= 1]
    unlock_frac = float(manifest.get("p2_unlock_remaining_frac", V17_P2_UNLOCK_REMAINING_FRAC))
    gate = compute_priority1_gate(out_root, p01_specs, unlock_remaining_frac=unlock_frac)

    counts = {
        "total": len(manifest["groups"]),
        "completed": 0,
        "running": 0,
        "blocked": 0,
        "ready_to_run": 0,
        "gated_p2": 0,
    }
    by_track: Dict[str, Dict[str, int]] = {}
    for g in manifest["groups"]:
        sp = g["spec"]
        tr = sp["track"]
        prio = int(sp.get("priority", 1))
        bt = by_track.setdefault(tr, {"priority": prio, "total": 0, "done": 0, "running": 0, "ready": 0, "gated": 0})
        bt["total"] += 1
        ad = _arm_dir(out_root, sp)
        if (ad / "done.json").is_file():
            counts["completed"] += 1
            bt["done"] += 1
            continue
        st_file = ad / "status.json"
        if st_file.is_file():
            try:
                st = json.loads(st_file.read_text(encoding="utf-8")).get("state")
                if st == "running":
                    counts["running"] += 1
                    bt["running"] += 1
                    continue
                if st == "blocked":
                    counts["blocked"] += 1
                    continue
            except Exception:
                pass
        if prio >= 2 and not gate["p2_unlocked"]:
            counts["gated_p2"] += 1
            bt["gated"] += 1
        else:
            counts["ready_to_run"] += 1
            bt["ready"] += 1
    print(json.dumps({"batch_id": BATCH_ID, "counts": counts, "priority1_gate": gate, "by_track": by_track}, ensure_ascii=False, indent=2))


def cmd_run(args) -> None:
    out_root = Path(args.out_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = _load_or_init_manifest(out_root)
    full_specs = [g["spec"] for g in manifest["groups"]]
    full_p01_specs = [sp for sp in full_specs if int(sp.get("priority", 1)) <= 1]
    unlock_frac = float(getattr(args, "p2_unlock_frac", manifest.get("p2_unlock_remaining_frac", V17_P2_UNLOCK_REMAINING_FRAC)))
    enforce_gate = not bool(getattr(args, "ignore_p2_gate", False))

    all_specs = list(full_specs)
    retry_keys = getattr(args, "retry_keys", None)
    if retry_keys:
        if not args.auto_schedule or args.device != "cuda":
            raise ValueError("--retry-keys requires --auto-schedule --device cuda")
        selected = set(json.loads(Path(retry_keys).read_bytes()))
        if not selected or not selected.issubset({sp["arm_key"] for sp in full_specs}):
            raise ValueError("Unknown or empty recovery arm list")
        all_specs = [sp for sp in full_specs if sp["arm_key"] in selected]
    wanted_tracks = {t.strip() for t in args.tracks.split(",") if t.strip()} if args.tracks else None
    wanted_seeds = {int(s.strip()) for s in args.seeds.split(",") if s.strip()} if args.seeds else None
    wanted_scens = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None
    wanted_methods = {m.strip() for m in args.methods.split(",") if m.strip()} if args.methods else None

    if wanted_tracks:
        all_specs = [s for s in all_specs if s["track"] in wanted_tracks]
    if wanted_seeds:
        all_specs = [s for s in all_specs if int(s["seed"]) in wanted_seeds]
    if wanted_scens:
        all_specs = [s for s in all_specs if s["scenario"] in wanted_scens]
    if wanted_methods:
        all_specs = [s for s in all_specs if s["method"] in wanted_methods]

    # CRITICAL: strictly preserve P0 -> P1 -> P2 tier precedence even in backward (CPU head-to-tail) mode!
    p0_filtered = [s for s in all_specs if int(s.get("priority", 1)) == 0]
    p1_filtered = [s for s in all_specs if int(s.get("priority", 1)) == 1]
    p2_filtered = [s for s in all_specs if int(s.get("priority", 1)) >= 2]
    if args.direction == "backward":
        ordered_specs = list(reversed(p0_filtered)) + list(reversed(p1_filtered)) + list(reversed(p2_filtered))
    else:
        ordered_specs = p0_filtered + p1_filtered + p2_filtered

    gpu_list: List[Optional[int]] = (
        [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
        if (args.gpus and args.device != "cpu")
        else ([0] if args.device == "cuda" else [None])
    )

    pending: List[dict] = []
    results: List[dict] = []
    for sp in ordered_specs:
        if (_arm_dir(out_root, sp) / "done.json").is_file():
            results.append({"arm_key": sp["arm_key"], "status": "skipped"})
        else:
            pending.append(sp)

    gate_init = compute_priority1_gate(out_root, full_p01_specs, unlock_remaining_frac=unlock_frac)
    ready_init = sum(
        1 for sp in pending
        if (not enforce_gate or int(sp.get("priority", 1)) <= 1 or gate_init["p2_unlocked"])
        and _is_arm_idle_unclaimed(out_root, sp, args.host_id)
    )
    n_workers = max(1, int(args.workers))
    max_arms = max(0, int(getattr(args, "max_arms", 0)))
    auto_sched = bool(getattr(args, "auto_schedule", False))
    if auto_sched and not (out_root / POLICY_FILENAME).is_file():
        pol0 = load_dispatch_policy(out_root)
        pol0["updated_at"] = iso_now()
        pol0["updated_by"] = "v17_auto_init"
        write_json(out_root / POLICY_FILENAME, pol0)

    print(
        f"[START {BATCH_ID}] host={args.host_id} dir={args.direction} device={args.device} "
        f"gpus={gpu_list} workers={n_workers} max_arms={max_arms or 'ALL'} auto_schedule={auto_sched} "
        f"p01_gate={gate_init['p1_completed']}/{gate_init['p1_total']} (rem={gate_init['p1_remaining_pct']}%, "
        f"p2_unlocked={gate_init['p2_unlocked']}) pending={len(pending)} ready_now={ready_init} "
        f"pre_completed={len(results)} out={out_root}",
        flush=True,
    )

    cond = Condition()
    in_flight: Set[str] = set()
    in_flight_by_gpu: Dict[int, int] = {}
    in_flight_cpu_box = [0]
    dispatched_count_box = [0]
    decisions_log = out_root / DECISIONS_FILENAME

    def _log_decision(arm_key: str, priority: int, device: str, gpu_idx: Optional[int], reason: str) -> None:
        try:
            with decisions_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "ts": iso_now(),
                    "batch_id": BATCH_ID,
                    "priority": priority,
                    "arm_key": arm_key,
                    "device": device,
                    "gpu": gpu_idx,
                    "reason": reason,
                }, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _rescan_unclaimed() -> int:
        added = 0
        queued_keys = {s["arm_key"] for s in pending}
        for sp in ordered_specs:
            ak = sp["arm_key"]
            if ak in queued_keys or ak in in_flight:
                continue
            if (_arm_dir(out_root, sp) / "done.json").is_file():
                continue
            if _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                pending.append(sp)
                queued_keys.add(ak)
                added += 1
        return added

    def _pop_next_ready(worker_idx: int) -> Tuple[Optional[dict], str, Optional[int], bool]:
        while True:
            if max_arms > 0 and dispatched_count_box[0] >= max_arms:
                return None, args.device, None, True
            if not pending:
                if _rescan_unclaimed() == 0:
                    return None, args.device, None, True

            gate = compute_priority1_gate(out_root, full_p01_specs, unlock_remaining_frac=unlock_frac)
            p2_allowed = (not enforce_gate) or gate["p2_unlocked"]

            if auto_sched:
                policy = load_dispatch_policy(out_root)
                probe = _probe_live_host_resources()
                if retry_keys:
                    policy = retry_policy(policy, probe, in_flight_by_gpu, gpu_list)
                policy["allowed_gpus"] = [
                    idx for idx in policy["allowed_gpus"]
                    if eligible(idx, policy, probe, datetime.now(timezone.utc).timestamp(), card_state(out_root, idx))
                ]
                last_wait_reason = ""
                saw_gated_p2 = False
                idx = 0
                while idx < len(pending):
                    sp = pending[idx]
                    prio = int(sp.get("priority", 1))
                    if prio >= 2 and not p2_allowed:
                        saw_gated_p2 = True
                        idx += 1
                        continue
                    if not _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
                    eff_policy = dict(policy)
                    if sp["method"] not in ("pymarl-qmix",):
                        eff_policy["qmix_on_cpu"] = False
                    dev_pick, gpu_pick, reason = _select_auto_target(
                        sp, eff_policy, probe, in_flight_by_gpu, in_flight_cpu_box[0]
                    )
                    if dev_pick is not None:
                        if not _try_claim_arm(_arm_dir(out_root, sp), args.host_id):
                            pending.pop(idx)
                            results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                            continue
                        pending.pop(idx)
                        in_flight.add(sp["arm_key"])
                        dispatched_count_box[0] += 1
                        if dev_pick == "cuda" and gpu_pick is not None:
                            in_flight_by_gpu[gpu_pick] = in_flight_by_gpu.get(gpu_pick, 0) + 1
                        else:
                            in_flight_cpu_box[0] += 1
                        _log_decision(sp["arm_key"], prio, dev_pick, gpu_pick, reason)
                        print(f"[AUTO-DISPATCH v17 P{prio}] {sp['arm_key']} -> {dev_pick}:{gpu_pick} | {reason}", flush=True)
                        return sp, dev_pick, gpu_pick, False
                    last_wait_reason = reason
                    idx += 1

                if pending:
                    if last_wait_reason:
                        print(f"[AUTO-WAIT v17] {last_wait_reason} (re-checking in 20s)", flush=True)
                    elif saw_gated_p2:
                        print(
                            f"[GATE-WAIT v17] P0+P1 remaining {gate['p1_remaining']}/{gate['p1_total']} "
                            f"({gate['p1_remaining_pct']}% > {gate['unlock_remaining_frac']*100:.1f}%), "
                            f"waiting to unlock Priority-2 (re-checking in 20s)",
                            flush=True,
                        )
                    cond.wait(timeout=20.0)
                    _rescan_unclaimed()
                    continue
                return None, args.device, None, True
            else:
                static_gpu = gpu_list[worker_idx % len(gpu_list)]
                if args.device == "cuda" and static_gpu is not None:
                    policy = load_dispatch_policy(out_root)
                    probe = _probe_live_host_resources()
                    if not eligible(static_gpu, policy, probe, datetime.now(timezone.utc).timestamp(),
                                    card_state(out_root, static_gpu)):
                        cond.wait(timeout=20.0)
                        continue
                saw_gated_p2 = False
                idx = 0
                while idx < len(pending):
                    sp = pending[idx]
                    prio = int(sp.get("priority", 1))
                    if prio >= 2 and not p2_allowed:
                        saw_gated_p2 = True
                        idx += 1
                        continue
                    if not _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
                    if not _try_claim_arm(_arm_dir(out_root, sp), args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
                    pending.pop(idx)
                    in_flight.add(sp["arm_key"])
                    dispatched_count_box[0] += 1
                    _log_decision(sp["arm_key"], prio, args.device, static_gpu, f"manual({args.host_id})")
                    return sp, args.device, static_gpu, False
                if saw_gated_p2 and (gate["p1_remaining"] > 0):
                    print(
                        f"[GATE-WAIT v17] P0+P1 remaining {gate['p1_remaining']}/{gate['p1_total']} "
                        f"({gate['p1_remaining_pct']}% > {gate['unlock_remaining_frac']*100:.1f}%), "
                        f"waiting to unlock Priority-2 (re-checking in 20s)",
                        flush=True,
                    )
                    cond.wait(timeout=20.0)
                    _rescan_unclaimed()
                    continue
                return None, args.device, None, True

    def _worker_loop(worker_idx: int) -> None:
        if worker_idx > 0:
            sleep(min(24.0, worker_idx * 0.35))
        while True:
            with cond:
                spec, picked_device, picked_gpu, should_exit = _pop_next_ready(worker_idx)
            if should_exit or spec is None:
                return
            res = _run_one_v17_arm(
                spec,
                out_root=out_root,
                host_id=args.host_id,
                direction=args.direction,
                device=picked_device,
                gpu_idx=picked_gpu,
                wnc_url=args.wnc_url,
                repo_root=repo_root,
                pre_claimed=True,
            )
            with cond:
                in_flight.discard(spec["arm_key"])
                if auto_sched:
                    if picked_device == "cuda" and picked_gpu is not None:
                        in_flight_by_gpu[picked_gpu] = max(0, in_flight_by_gpu.get(picked_gpu, 1) - 1)
                    else:
                        in_flight_cpu_box[0] = max(0, in_flight_cpu_box[0] - 1)
                results.append(res)
                cond.notify_all()

    threads = [
        Thread(target=_worker_loop, args=(i,), name=f"v17-worker-{i}", daemon=False)
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    completed = sum(1 for r in results if r["status"] in ("completed", "skipped"))
    blocked = sum(1 for r in results if r["status"] == "blocked")
    gate_final = compute_priority1_gate(out_root, full_p01_specs, unlock_remaining_frac=unlock_frac)
    summary_path = (Path(retry_keys).with_suffix(".summary.json") if retry_keys
                    else out_root / "v17_run_summary.json")
    write_json(summary_path, {
        "batch_id": BATCH_ID,
        "host_id": args.host_id,
        "direction": args.direction,
        "workers": n_workers,
        "gpus": gpu_list,
        "priority1_gate": gate_final,
        "updated_at": iso_now(),
        "completed_or_skipped": completed,
        "blocked": blocked,
        "remaining": len(pending),
        "total_processed": len(results),
    })
    print(f"[FINISH {BATCH_ID}] completed_or_skipped={completed} blocked={blocked} remaining={len(pending)}", flush=True)


def cmd_repair_blocked(args) -> None:
    out_root = Path(args.out_root).resolve()
    manifest = _load_or_init_manifest(out_root)
    now_dt = datetime.now(timezone.utc)
    repaired: List[dict] = []
    by_cat: Dict[str, int] = {}

    for g in manifest["groups"]:
        sp = g["spec"]
        ad = _arm_dir(out_root, sp)
        if (ad / "done.json").is_file():
            continue
        st_p = ad / "status.json"
        lock_p = ad / ".claim.lock"
        st_obj = {}
        if st_p.is_file():
            try:
                st_obj = json.loads(st_p.read_text(encoding="utf-8"))
            except Exception:
                st_obj = {"state": "blocked", "error": "corrupt status.json"}

        st_state = str(st_obj.get("state") or "")
        is_stale_run = False
        if st_state == "running":
            upd_raw = st_obj.get("updated_at")
            if upd_raw:
                try:
                    age_s = (now_dt - datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))).total_seconds()
                    if age_s >= float(args.stale_seconds):
                        is_stale_run = True
                except Exception:
                    pass

        if st_state not in ("blocked", "failed", "error") and not is_stale_run:
            continue

        err_txt = str(st_obj.get("error") or "")
        if "Exit code -9" in err_txt or "MemoryError" in err_txt or "out of memory" in err_txt.lower():
            cat = "OOM_OR_SIGKILL"
        elif "websocket" in err_txt.lower() or "ConnectionError" in err_txt:
            cat = "SC2_IPC"
        elif is_stale_run:
            cat = "STALE_RUNNING"
        else:
            cat = "OTHER_BLOCKED"
        by_cat[cat] = by_cat.get(cat, 0) + 1

        latest_ckpt = ad / "checkpoint_latest.pt"
        has_valid_ckpt = _is_valid_ckpt(latest_ckpt)
        saved_ep = _read_saved_episodes(ad, 0) if has_valid_ckpt else 0
        if args.apply:
            if not has_valid_ckpt and latest_ckpt.exists():
                latest_ckpt.unlink(missing_ok=True)
            lock_p.unlink(missing_ok=True)
            _write_and_report_status(
                ad, sp,
                state="queued",
                host_id=str(st_obj.get("host_id") or "requeued"),
                direction=str(st_obj.get("direction") or "forward"),
                gpu=st_obj.get("gpu"),
                episodes=saved_ep,
                target_episodes=int(sp["train_episodes"]),
                error="",
                wnc_url=args.wnc_url,
            )
        repaired.append({
            "arm_key": sp["arm_key"],
            "priority": int(sp.get("priority", 1)),
            "category": cat,
            "has_valid_checkpoint": has_valid_ckpt,
            "resume_episodes": saved_ep,
            "target_episodes": int(sp["train_episodes"]),
        })

    print(json.dumps({
        "ok": True,
        "batch_id": BATCH_ID,
        "applied": bool(args.apply),
        "blocked_found": len(repaired),
        "by_category": by_cat,
        "arms": [r["arm_key"] for r in repaired],
        "details": repaired,
    }, ensure_ascii=False))


def parse_args():
    p = argparse.ArgumentParser(description="Distributed three-tier (P0->P1->5%->P2) runner for v17_custom_formations.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize deterministic 1,059-arm P0/P1/P2 v17 manifest & policy")
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V17_ROOT)
    p_init.add_argument("--seeds", default="")
    p_init.add_argument("--p2-unlock-frac", type=float, default=V17_P2_UNLOCK_REMAINING_FRAC)

    p_stat = sub.add_parser("status", help="Inspect v17 progress & P0+P1 5% unlock gate")
    p_stat.add_argument("--out-root", type=Path, default=DEFAULT_V17_ROOT)

    p_rep = sub.add_parser("repair-blocked", help="Inspect or reset blocked/stale v17 arms back to queued")
    p_rep.add_argument("--out-root", type=Path, default=DEFAULT_V17_ROOT)
    p_rep.add_argument("--apply", action="store_true")
    p_rep.add_argument("--stale-seconds", type=float, default=3600.0)
    p_rep.add_argument("--wnc-url", default="")

    p_run = sub.add_parser("run", help="Run v17 arms with P0 -> P1 -> 5% -> P2 gating and auto GPU/CPU scheduling")
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V17_ROOT)
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--max-arms", type=int, default=0)
    p_run.add_argument("--direction", choices=["forward", "backward"], default="forward")
    p_run.add_argument("--host-id", default="gpu-server-v17")
    p_run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    p_run.add_argument("--gpus", default="4")
    p_run.add_argument("--tracks", default="")
    p_run.add_argument("--seeds", default="")
    p_run.add_argument("--scenarios", default="")
    p_run.add_argument("--methods", default="")
    p_run.add_argument("--p2-unlock-frac", type=float, default=V17_P2_UNLOCK_REMAINING_FRAC)
    p_run.add_argument("--ignore-p2-gate", action="store_true")
    p_run.add_argument("--auto-schedule", action="store_true")
    p_run.add_argument("--retry-keys", type=Path, help="Only recover the listed arm keys on eligible GPUs")
    p_run.add_argument("--wnc-url", default="")
    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "repair-blocked":
        cmd_repair_blocked(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
