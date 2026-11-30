"""Distributed multi-worker queue runner for Batch v14_dyim_v3 (GPU 4 + optional CPU).

Paper-grade DyIM-v3 (ATIF + Engagement Zone + Unit+IM Dual-Stream + Spatial Cross-Attention
+ Adaptive M_max + PopArt + Extended Horizon + Stalemate Early-Draw) Stage 1 batch:
  - Seeds (Stage 1): 101, 202, 303 (3 seeds; easily extendable to 10 seeds)
  - Core maps (6):
      * 5 Symmetric SC2BA: 3m (12k eps), 2s3z (15k eps), MMM (15k eps), 3s5z (20k eps), 1c3s5z (20k eps)
      * 1 Legacy artificial: MM8m (20k eps)
  - NO IM-hash arms (deprecated per user decision).
  - Strictly episode-based training budgets + Rolling-100 training win/draw/stalemate metrics
    + >=100-game frozen evaluation (SC2BA: 2 layouts x 9 opps x 6 repeats = 108 games; MM: 100 games)
    + Extended Horizon (~1.8x-2.0x SC2BA limits) + StalemateTracker (W_stale=40).

Tracks (309 total arms across 3 seeds, ordered seed-major for fast complete insights):
  1. v14-Main        (114 arms):
       - 5 SC2BA x pool-all9 x (dyim-v3, dyim-v3-curr, onpolicy-mappo, pymarl-qmix) x 3 seeds (60)
       - 5 SC2BA x fixed-bot x (dyim-v3, onpolicy-mappo, pymarl-qmix) x 3 seeds (45)
       - MM8m    x fixed-bot x (dyim-v3, onpolicy-mappo, pymarl-qmix) x 3 seeds (9)
  2. v14-PK          (15 arenas):
       - 5 symmetric SC2BA x 3 seeds, 6-agent reciprocal Red/Blue PK (480 matches/arena):
         dyim_v3_pool, dyim_v3_bot, dyim_v3_curr, mappo_pool, mappo_bot, qmix_pool
         (directly measures pool-vs-bot advantage within DyIM and within MAPPO + cross-algorithm PK!)
  3. v14-Ablation    (108 arms):
       - 5 SC2BA (pool-all9) + MM8m (fixed-bot) x 6 DyIM-v3 own architectural ablations x 3 seeds:
         ab-no-im, ab-fixed-im1ch, ab-no-engage, ab-no-unit-fusion, ab-fixed-k, ab-no-guid
  4. v14-Sensitivity (72 arms):
       - 4 SC2BA (3m, 2s3z, MMM, 3s5z) x pool-all9 x 6 IM rule formula sensitivity arms x 3 seeds:
         im-ring, im-gauss-s15, im-gauss-s30, im-gauss-s50, im-ana-weight, im-equal-1ch
"""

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
import zipfile
from typing import Dict, List, Optional, Sequence, Set, Tuple
import urllib.request

from bch.records import write_json

from .config import V14_EPISODE_BUDGETS

BATCH_ID = "v14_dyim_v3"
DEFAULT_V14_ROOT = Path(__file__).resolve().parent / "runs" / BATCH_ID

V14_STAGE1_SEEDS: Tuple[int, ...] = (101, 202, 303)
SC2BA_CORE5: Tuple[str, ...] = ("3m", "2s3z", "MMM", "3s5z", "1c3s5z")
SC2BA_SENS4: Tuple[str, ...] = ("3m", "2s3z", "MMM", "3s5z")
LEGACY_CORE1: Tuple[str, ...] = ("MM8m",)

# Remaining 13 scenarios for idle-CPU extension queue (Priority 1: Legacy MM5; Priority 2: SC2BA-8)
LEGACY_EXT5: Tuple[str, ...] = ("MM4", "MM4dist", "MM4distm", "MM4m", "MM8")
SC2BA_EXT8: Tuple[str, ...] = ("5z_vs_3s", "3z_vs_3s", "8m", "5m_vs_6m", "10m_vs_11m", "3s5z_vs_3s6z", "25m", "MMM2")
SC2BA_EXT_SYM2: Tuple[str, ...] = ("8m", "25m")

STALEMATE_WINDOW = 40
ROLLING_WINDOW = 100
LEGACY_EPISODE_LIMIT = 312
SC2BA_VAL_REPEATS = 2
SC2BA_TEST_REPEATS = 6  # 2 layouts x 9 opponents x 6 = 108 games (>= 100)
LEGACY_EVAL_EPISODES = 40
LEGACY_FINAL_EPISODES = 100
PK_REPEATS = 4
PK_MATCH_TARGET = 480   # 6 contenders -> 30 ordered pairs x 4 layouts x 4 repeats = 480 matches

ALL_METHODS: Tuple[str, ...] = (
    "dyim-v3",
    "dyim-v3-curr",
    "onpolicy-mappo",
    "pymarl-qmix",
    "arena-pk",
    "ab-no-im",
    "ab-fixed-im1ch",
    "ab-no-engage",
    "ab-no-unit-fusion",
    "ab-fixed-k",
    "ab-no-guid",
    "im-ring",
    "im-gauss-s15",
    "im-gauss-s30",
    "im-gauss-s50",
    "im-ana-weight",
    "im-equal-1ch",
)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _episode_budget_for(scenario: str) -> Tuple[int, int]:
    ep = int(V14_EPISODE_BUDGETS.get(scenario, 15000))
    if ep <= 4000:
        ev = 1000
    elif ep <= 12000:
        ev = 2000
    else:
        ev = 2500
    return ep, ev


def _dyim_v3_base_flags() -> dict:
    return {
        "im_mode": "learnable",
        "im_kernel": "range_adaptive",
        "im_sigma": 3.0,
        "im_weight_mode": "learnable",
        "no_engage_zone": False,
        "use_unit_fusion": True,
        "use_im_cross_attn": True,
        "adaptive_max_clusters": True,
        "use_popart": True,
        "split_merge_warmup_frac": 0.30,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
    }


def _make_dyim_spec(
    *,
    track: str,
    scenario: str,
    regime: str,
    method: str,
    seed: int,
    overrides: Optional[dict] = None,
) -> dict:
    train_ep, eval_ep = _episode_budget_for(scenario)
    spec = {
        "track": track,
        "scenario": scenario,
        "regime": regime,
        "method": method,
        "seed": int(seed),
        "kind": "dyim",
        "train_episodes": train_ep,
        "eval_every_episodes": eval_ep,
        "train_steps": train_ep,  # tracked as episode budget for unified progress boards
        **_dyim_v3_base_flags(),
    }
    if scenario.startswith("MM"):
        spec["legacy_episode_limit"] = LEGACY_EPISODE_LIMIT
    if overrides:
        spec.update(overrides)
    return spec


def _make_baseline_spec(
    *,
    track: str,
    scenario: str,
    regime: str,
    algo: str,
    seed: int,
) -> dict:
    train_ep, eval_ep = _episode_budget_for(scenario)
    method = "pymarl-qmix" if algo == "qmix" else "onpolicy-mappo"
    spec = {
        "track": track,
        "scenario": scenario,
        "regime": regime,
        "method": method,
        "seed": int(seed),
        "kind": "baseline",
        "algo": algo,
        "train_episodes": train_ep,
        "eval_every_episodes": eval_ep,
        "train_steps": train_ep,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
    }
    if scenario.startswith("MM"):
        spec["legacy_episode_limit"] = LEGACY_EPISODE_LIMIT
    return spec


ABLATION_OVERRIDES: Dict[str, dict] = {
    "ab-no-im": {
        "im_mode": "none",
        "use_unit_fusion": True,
        "use_im_cross_attn": False,
    },
    "ab-fixed-im1ch": {
        "im_mode": "legacy",
        "im_channels": 1,
        "use_unit_fusion": False,
        "use_im_cross_attn": False,
    },
    "ab-no-engage": {
        "no_engage_zone": True,
    },
    "ab-no-unit-fusion": {
        "use_unit_fusion": False,
    },
    "ab-fixed-k": {
        "no_dynamic_codebook": True,
    },
    "ab-no-guid": {
        "no_guidance": True,
    },
}

SENSITIVITY_OVERRIDES: Dict[str, dict] = {
    "im-ring": {
        "im_mode": "analytical",
        "im_kernel": "ring",
        "im_weight_mode": "analytical",
    },
    "im-gauss-s15": {
        "im_mode": "analytical",
        "im_kernel": "gaussian",
        "im_sigma": 1.5,
        "im_weight_mode": "analytical",
    },
    "im-gauss-s30": {
        "im_mode": "analytical",
        "im_kernel": "gaussian",
        "im_sigma": 3.0,
        "im_weight_mode": "analytical",
    },
    "im-gauss-s50": {
        "im_mode": "analytical",
        "im_kernel": "gaussian",
        "im_sigma": 5.0,
        "im_weight_mode": "analytical",
    },
    "im-ana-weight": {
        "im_mode": "analytical",
        "im_kernel": "range_adaptive",
        "im_sigma": 3.0,
        "im_weight_mode": "analytical",
    },
    "im-equal-1ch": {
        "im_mode": "analytical",
        "im_kernel": "gaussian",
        "im_sigma": 3.0,
        "im_weight_mode": "equal",
        "no_engage_zone": True,
    },
}


def build_v14_manifest(seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    """Build deterministic seed-major 309-arm Stage 1 manifest for v14_dyim_v3."""
    arms: List[dict] = []

    for seed in seeds:
        # 1. Track v14-Main (SC2BA core 5: pool-all9 + fixed-bot; strict intra-regime parity)
        for sc in SC2BA_CORE5:
            # pool-all9
            arms.append(_make_dyim_spec(
                track="v14-Main", scenario=sc, regime="pool-all9", method="dyim-v3", seed=seed
            ))
            arms.append(_make_dyim_spec(
                track="v14-Main", scenario=sc, regime="pool-all9", method="dyim-v3-curr", seed=seed,
                overrides={"curriculum_warmup_frac": 0.25, "curriculum_bot_start_prob": 0.85},
            ))
            arms.append(_make_baseline_spec(
                track="v14-Main", scenario=sc, regime="pool-all9", algo="mappo", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Main", scenario=sc, regime="pool-all9", algo="qmix", seed=seed
            ))
            # fixed-bot
            arms.append(_make_dyim_spec(
                track="v14-Main", scenario=sc, regime="fixed-bot", method="dyim-v3", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Main", scenario=sc, regime="fixed-bot", algo="mappo", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Main", scenario=sc, regime="fixed-bot", algo="qmix", seed=seed
            ))

        # 2. Track v14-PK (6-agent reciprocal Red/Blue PK including pool-vs-bot for both DyIM and MAPPO)
        for sc in SC2BA_CORE5:
            arms.append({
                "track": "v14-PK",
                "scenario": sc,
                "regime": "pk-round-robin",
                "method": "arena-pk",
                "seed": int(seed),
                "kind": "pk",
                "train_episodes": PK_MATCH_TARGET,
                "eval_every_episodes": PK_MATCH_TARGET,
                "train_steps": PK_MATCH_TARGET,
                "layouts": "standard,offset,diagonal,near",
                "repeats": PK_REPEATS,
                "extended_horizon": True,
                "stalemate_window": STALEMATE_WINDOW,
                "pk_agents": [
                    {"label": "dyim_v3_pool", "kind": "dyim", "dep_arm": f"{sc}/pool-all9/dyim-v3/seed_{seed}"},
                    {"label": "dyim_v3_bot", "kind": "dyim", "dep_arm": f"{sc}/fixed-bot/dyim-v3/seed_{seed}"},
                    {"label": "dyim_v3_curr", "kind": "dyim", "dep_arm": f"{sc}/pool-all9/dyim-v3-curr/seed_{seed}"},
                    {"label": "mappo_pool", "kind": "mappo", "dep_arm": f"{sc}/pool-all9/onpolicy-mappo/seed_{seed}"},
                    {"label": "mappo_bot", "kind": "mappo", "dep_arm": f"{sc}/fixed-bot/onpolicy-mappo/seed_{seed}"},
                    {"label": "qmix_pool", "kind": "qmix", "dep_arm": f"{sc}/pool-all9/pymarl-qmix/seed_{seed}"},
                ],
            })

        # 3. Track v14-Main (Legacy MM8m under fixed-bot)
        for sc in LEGACY_CORE1:
            arms.append(_make_dyim_spec(
                track="v14-Main", scenario=sc, regime="fixed-bot", method="dyim-v3", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Main", scenario=sc, regime="fixed-bot", algo="mappo", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Main", scenario=sc, regime="fixed-bot", algo="qmix", seed=seed
            ))

        # 4. Track v14-Ablation (6 DyIM-v3 own architectural ablations)
        for sc in SC2BA_CORE5:
            for m, ov in ABLATION_OVERRIDES.items():
                arms.append(_make_dyim_spec(
                    track="v14-Ablation", scenario=sc, regime="pool-all9", method=m, seed=seed, overrides=ov
                ))
        for sc in LEGACY_CORE1:
            for m, ov in ABLATION_OVERRIDES.items():
                arms.append(_make_dyim_spec(
                    track="v14-Ablation", scenario=sc, regime="fixed-bot", method=m, seed=seed, overrides=ov
                ))

        # 5. Track v14-Sensitivity (6 IM rule formula sensitivity settings on 4 representative SC2BA maps)
        for sc in SC2BA_SENS4:
            for m, ov in SENSITIVITY_OVERRIDES.items():
                arms.append(_make_dyim_spec(
                    track="v14-Sensitivity", scenario=sc, regime="pool-all9", method=m, seed=seed, overrides=ov
                ))

    groups = []
    for idx, item in enumerate(arms):
        ak = f"{item['scenario']}/{item['regime']}/{item['method']}/seed_{item['seed']}"
        item["index"] = idx
        item["arm_key"] = ak
        groups.append({
            "index": idx,
            "group_id": f"{item['track']}/{ak}",
            "track": item["track"],
            "scenario": item["scenario"],
            "regime": item["regime"],
            "seed": item["seed"],
            "methods": [item["method"]],
            "train_steps": item["train_episodes"],
            "train_episodes": item["train_episodes"],
            "spec": item,
        })

    return {
        "format": "hrl-v2-v14-manifest-v1",
        "batch_id": BATCH_ID,
        "created_at": iso_now(),
        "budget_unit": "episodes",
        "seeds": list(seeds),
        "scenarios_sc2ba": list(SC2BA_CORE5),
        "scenarios_legacy_mm": list(LEGACY_CORE1),
        "pk_supported_scenarios": list(SC2BA_CORE5),
        "methods": list(ALL_METHODS),
        "episode_budgets": {k: V14_EPISODE_BUDGETS[k] for k in SC2BA_CORE5 + LEGACY_CORE1},
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        "total_groups": len(groups),
        "total_arms": len(arms),
        "groups": groups,
    }


def build_v14_ext_manifest(seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    """Build priority-ordered CPU extension manifest for the remaining 13 scenarios.

    Priority 1: v14-Ext-Legacy5 (45 arms) — remaining 5 legacy custom maps (MM4, MM4dist, MM4distm @ 4k;
                MM4m @ 8k; MM8 @ 10k) x 3 seeds x (dyim-v3, onpolicy-mappo, pymarl-qmix).
    Priority 2: v14-Ext-SC2BA8 + v14-Ext-PK (174 arms) — remaining 8 SC2BA maps x 3 seeds (seed-major)
                with v13-calibrated budgets + symmetric 6x6 PK on 8m & 25m.
    Priority 3: v14-Ext-Legacy5-Ab (90 arms) — 6 DyIM-v3 architectural ablations on the 5 legacy custom maps.
    """
    arms: List[dict] = []

    # Priority 1: Remaining 5 Legacy Custom Scenarios (all 3 seeds, fastest-first)
    for seed in seeds:
        for sc in LEGACY_EXT5:
            arms.append(_make_dyim_spec(
                track="v14-Ext-Legacy5", scenario=sc, regime="fixed-bot", method="dyim-v3", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Ext-Legacy5", scenario=sc, regime="fixed-bot", algo="mappo", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Ext-Legacy5", scenario=sc, regime="fixed-bot", algo="qmix", seed=seed
            ))

    # Priority 2: Remaining 8 SC2BA Scenarios (seed-major for fastest full-19-map seed_101 coverage)
    for seed in seeds:
        for sc in SC2BA_EXT8:
            arms.append(_make_dyim_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="pool-all9", method="dyim-v3", seed=seed
            ))
            arms.append(_make_dyim_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="pool-all9", method="dyim-v3-curr", seed=seed,
                overrides={"curriculum_warmup_frac": 0.25, "curriculum_bot_start_prob": 0.85},
            ))
            arms.append(_make_baseline_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="pool-all9", algo="mappo", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="pool-all9", algo="qmix", seed=seed
            ))
            arms.append(_make_dyim_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="fixed-bot", method="dyim-v3", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="fixed-bot", algo="mappo", seed=seed
            ))
            arms.append(_make_baseline_spec(
                track="v14-Ext-SC2BA8", scenario=sc, regime="fixed-bot", algo="qmix", seed=seed
            ))
        for sc in SC2BA_EXT_SYM2:
            arms.append({
                "track": "v14-Ext-PK",
                "scenario": sc,
                "regime": "pk-round-robin",
                "method": "arena-pk",
                "seed": int(seed),
                "kind": "pk",
                "train_episodes": PK_MATCH_TARGET,
                "eval_every_episodes": PK_MATCH_TARGET,
                "train_steps": PK_MATCH_TARGET,
                "layouts": "standard,offset,diagonal,near",
                "repeats": PK_REPEATS,
                "extended_horizon": True,
                "stalemate_window": STALEMATE_WINDOW,
                "pk_agents": [
                    {"label": "dyim_v3_pool", "kind": "dyim", "dep_arm": f"{sc}/pool-all9/dyim-v3/seed_{seed}"},
                    {"label": "dyim_v3_bot", "kind": "dyim", "dep_arm": f"{sc}/fixed-bot/dyim-v3/seed_{seed}"},
                    {"label": "dyim_v3_curr", "kind": "dyim", "dep_arm": f"{sc}/pool-all9/dyim-v3-curr/seed_{seed}"},
                    {"label": "mappo_pool", "kind": "mappo", "dep_arm": f"{sc}/pool-all9/onpolicy-mappo/seed_{seed}"},
                    {"label": "mappo_bot", "kind": "mappo", "dep_arm": f"{sc}/fixed-bot/onpolicy-mappo/seed_{seed}"},
                    {"label": "qmix_pool", "kind": "qmix", "dep_arm": f"{sc}/pool-all9/pymarl-qmix/seed_{seed}"},
                ],
            })

    # Priority 3: 6 DyIM-v3 Architectural Ablations on the 5 Legacy Custom Maps
    for seed in seeds:
        for sc in LEGACY_EXT5:
            for m, ov in ABLATION_OVERRIDES.items():
                arms.append(_make_dyim_spec(
                    track="v14-Ext-Legacy5-Ab", scenario=sc, regime="fixed-bot", method=m, seed=seed, overrides=ov
                ))

    groups = []
    for idx, item in enumerate(arms):
        ak = f"{item['scenario']}/{item['regime']}/{item['method']}/seed_{item['seed']}"
        item["index"] = idx
        item["arm_key"] = ak
        groups.append({
            "index": idx,
            "group_id": f"{item['track']}/{ak}",
            "track": item["track"],
            "scenario": item["scenario"],
            "regime": item["regime"],
            "seed": item["seed"],
            "methods": [item["method"]],
            "train_steps": item["train_episodes"],
            "train_episodes": item["train_episodes"],
            "spec": item,
        })

    return {
        "format": "hrl-v2-v14-ext-manifest-v1",
        "batch_id": f"{BATCH_ID}_ext",
        "created_at": iso_now(),
        "budget_unit": "episodes",
        "seeds": list(seeds),
        "scenarios_sc2ba": list(SC2BA_EXT8),
        "scenarios_legacy_mm": list(LEGACY_EXT5),
        "pk_supported_scenarios": list(SC2BA_EXT_SYM2),
        "methods": list(ALL_METHODS),
        "episode_budgets": {k: V14_EPISODE_BUDGETS[k] for k in LEGACY_EXT5 + SC2BA_EXT8},
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
        "total_groups": len(groups),
        "total_arms": len(arms),
        "groups": groups,
    }


def post_wnc_report(wnc_url: str, payload: dict) -> None:
    if not wnc_url:
        return
    req = urllib.request.Request(
        wnc_url,
        data=json.dumps({"action": "distributed-report", **payload}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:4321"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4):
            pass
    except Exception:
        pass


def _arm_dir(out_root: Path, spec: dict) -> Path:
    return out_root / "arms" / spec["scenario"] / spec["regime"] / spec["method"] / f"seed_{spec['seed']}"


BUDGET_STEP_EPISODES = 5000
MAX_ADAPTIVE_EPISODES = 40000
MIN_ADAPTIVE_EPISODES = 4000


def _read_prior_seed_convergence(arm_dir: Path, scenario: str, regime: str) -> Optional[dict]:
    """Read completed prior seed convergence diagnostics (eval WR, Q3->Q4 slope, first>=95% ep, end entropy)."""
    rep_path = arm_dir / "report.json"
    if not rep_path.is_file():
        return None
    try:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    fe = rep.get("final_eval") or {}
    use_bot = (regime == "fixed-bot") or scenario.startswith("MM")
    eval_wr = fe.get("bot_win_rate") if use_bot else fe.get("all9_win_rate")
    if eval_wr is None:
        eval_wr = fe.get("win_rate", 0.0)
    eval_wr_pct = float(eval_wr) * 100.0
    prior_ep = int(rep.get("train_episodes") or rep.get("target_episodes") or 0)
    if prior_ep <= 0:
        return None

    log_path = arm_dir / "codebook_evolution.jsonl"
    if not log_path.is_file():
        log_path = arm_dir / "train_log.jsonl"
    traj: List[Tuple[int, float]] = []
    end_ent: Optional[float] = None
    first_95_ep: Optional[int] = None
    if log_path.is_file():
        for raw_ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            try:
                row = json.loads(ln)
            except Exception:
                continue
            ep_v = row.get("episodes")
            r100 = row.get("rolling100_win_rate")
            if isinstance(ep_v, (int, float)) and isinstance(r100, (int, float)):
                traj.append((int(ep_v), float(r100) * 100.0))
                if first_95_ep is None and float(r100) >= 0.95:
                    first_95_ep = int(ep_v)
            ent_v = row.get("low_entropy") if row.get("low_entropy") is not None else row.get("dist_entropy")
            if isinstance(ent_v, (int, float)):
                end_ent = float(ent_v)

    if len(traj) >= 8:
        n = len(traj)
        q3 = sum(y for _, y in traj[n // 2 : (3 * n) // 4]) / max(1, len(traj[n // 2 : (3 * n) // 4]))
        q4 = sum(y for _, y in traj[(3 * n) // 4 :]) / max(1, len(traj[(3 * n) // 4 :]))
        slope = q4 - q3
    else:
        q3 = q4 = eval_wr_pct
        slope = 0.0
    return {
        "prior_ep": prior_ep,
        "eval_wr": round(eval_wr_pct, 2),
        "q3_r100": round(q3, 2),
        "q4_r100": round(q4, 2),
        "slope_pp": round(slope, 2),
        "first_95_ep": first_95_ep,
        "end_ent": round(end_ent, 3) if end_ent is not None else None,
    }


def adapt_episode_budget_from_prior_seed(out_root: Path, spec: dict) -> Tuple[dict, Optional[dict]]:
    """Dynamically adjust episode budget for seed_k (> first seed) based on prior seed convergence.

    - Unconverged prior seed -> expand by multiples of 5,000 (+5,000 or +10,000, cap 40,000).
    - Early-saturated prior seed -> shrink by multiples of 5,000 (floor 4,000).
    """
    if spec.get("kind") == "pk":
        return spec, None
    cur_seed = int(spec["seed"])
    prior_candidates = [s for s in V14_STAGE1_SEEDS if s < cur_seed]
    if not prior_candidates:
        return spec, None

    diag = None
    prior_seed_used = None
    for ps in reversed(prior_candidates):
        cand_dir = out_root / "arms" / spec["scenario"] / spec["regime"] / spec["method"] / f"seed_{ps}"
        if (cand_dir / "done.json").is_file():
            diag = _read_prior_seed_convergence(cand_dir, spec["scenario"], spec["regime"])
            if diag is not None:
                prior_seed_used = ps
                break
    if diag is None:
        return spec, None

    base_ep = int(spec["train_episodes"])
    prior_ep = int(round(int(diag["prior_ep"]) / 1000.0)) * 1000
    slope = float(diag["slope_pp"])
    eval_wr = float(diag["eval_wr"])
    q3, q4 = float(diag["q3_r100"]), float(diag["q4_r100"])
    first_95 = diag["first_95_ep"]
    end_ent = diag["end_ent"]

    new_ep = base_ep
    action = "keep"
    reason = "converged within nominal budget"

    # Case 1: Clearly NOT converged -> expand by >= 5,000 in multiples of 5,000
    if slope >= 8.0 and eval_wr < 75.0:
        new_ep = min(MAX_ADAPTIVE_EPISODES, prior_ep + 2 * BUDGET_STEP_EPISODES)
        action = "expand_2x"
        reason = f"steep late climb (Q3->Q4 {slope:+.1f} pp) & eval {eval_wr:.1f}% < 75%"
    elif (slope >= 4.0 and eval_wr < 88.0) or (
        eval_wr < 75.0 and end_ent is not None and end_ent >= 1.15 and slope >= 1.0
    ):
        new_ep = min(MAX_ADAPTIVE_EPISODES, prior_ep + BUDGET_STEP_EPISODES)
        action = "expand_1x"
        reason = f"still climbing (slope {slope:+.1f} pp, eval {eval_wr:.1f}%, ent={end_ent})"
    # Case 2: Early saturation -> shrink cleanly in multiples of 5,000
    elif (
        prior_ep >= 10000
        and first_95 is not None
        and first_95 <= int(0.35 * prior_ep)
        and q3 >= 95.0
        and q4 >= 95.0
        and eval_wr >= 95.0
    ):
        target_5k = int(math.ceil((first_95 * 2.5) / BUDGET_STEP_EPISODES)) * BUDGET_STEP_EPISODES
        cand_ep = max(MIN_ADAPTIVE_EPISODES, target_5k)
        if cand_ep <= prior_ep - BUDGET_STEP_EPISODES:
            new_ep = cand_ep
            action = "shrink"
            reason = f"early >=95% saturation @{first_95} ep ({first_95/prior_ep*100:.0f}% budget), Q3/Q4/Eval >=95%"

    if new_ep == base_ep:
        return spec, {
            "arm_key": spec["arm_key"],
            "prior_seed": prior_seed_used,
            "action": action,
            "base_episodes": base_ep,
            "adapted_episodes": new_ep,
            "delta_episodes": 0,
            "reason": reason,
            **diag,
        }

    updated = dict(spec)
    updated["train_episodes"] = int(new_ep)
    updated["train_steps"] = int(new_ep)
    updated["eval_every_episodes"] = 1000 if new_ep <= 4000 else (2000 if new_ep <= 12000 else 2500)
    receipt = {
        "arm_key": spec["arm_key"],
        "prior_seed": prior_seed_used,
        "action": action,
        "base_episodes": base_ep,
        "adapted_episodes": int(new_ep),
        "delta_episodes": int(new_ep - base_ep),
        "reason": reason,
        **diag,
    }
    return updated, receipt


def _write_and_report_status(
    arm_dir: Path,
    spec: dict,
    *,
    state: str,
    host_id: str,
    direction: str,
    gpu: Optional[int],
    episodes: int,
    env_steps: Optional[int] = None,
    all9_win_rate: Optional[float] = None,
    rolling100_win_rate: Optional[float] = None,
    wall_seconds: Optional[float] = None,
    error: str = "",
    wnc_url: str = "",
) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    target_ep = int(spec["train_episodes"])
    payload = {
        "batch_id": BATCH_ID,
        "arm_key": spec["arm_key"],
        "track": spec["track"],
        "scenario": spec["scenario"],
        "regime": spec["regime"],
        "method": spec["method"],
        "seed": spec["seed"],
        "state": state,
        "host_id": host_id,
        "direction": direction,
        "gpu": gpu,
        "steps": int(episodes),
        "target_steps": target_ep,
        "episodes": int(episodes),
        "target_episodes": target_ep,
        "env_steps": int(env_steps) if env_steps is not None else None,
        "all9_win_rate": all9_win_rate,
        "rolling100_win_rate": rolling100_win_rate,
        "wall_seconds": wall_seconds,
        "error": error[:800],
        "updated_at": iso_now(),
    }
    write_json(arm_dir / "status.json", payload)
    post_wnc_report(wnc_url, payload)


def _pk_deps(spec: dict) -> List[str]:
    if spec["kind"] != "pk":
        return []
    return [ag["dep_arm"] for ag in spec.get("pk_agents", [])]


def _pk_checkpoints_ready(out_root: Path, spec: dict) -> bool:
    for dep_arm in _pk_deps(spec):
        dep_dir = out_root / "arms" / dep_arm
        if not ((dep_dir / "checkpoint_final.pt").is_file() and (dep_dir / "done.json").is_file()):
            return False
    return True


def _build_arm_command(
    spec: dict,
    arm_dir: Path,
    out_root: Path,
    device: str,
) -> List[str]:
    py = sys.executable
    kind = spec["kind"]
    if kind == "dyim":
        cmd = [
            py, "-m", "hrl_v2.run_experiment",
            "--scenario", spec["scenario"],
            "--regime", spec["regime"],
            "--seed", str(spec["seed"]),
            "--train-episodes", str(spec["train_episodes"]),
            "--eval-every-episodes", str(spec["eval_every_episodes"]),
            "--rolling-window", str(spec.get("rolling_window", ROLLING_WINDOW)),
            "--im-mode", str(spec.get("im_mode", "learnable")),
            "--im-kernel", str(spec.get("im_kernel", "range_adaptive")),
            "--im-sigma", str(spec.get("im_sigma", 3.0)),
            "--im-weight-mode", str(spec.get("im_weight_mode", "learnable")),
            "--split-merge-warmup-frac", str(spec.get("split_merge_warmup_frac", 0.30)),
            "--val-repeats", str(SC2BA_VAL_REPEATS),
            "--test-repeats", str(SC2BA_TEST_REPEATS),
            "--legacy-eval-episodes", str(LEGACY_EVAL_EPISODES),
            "--legacy-final-episodes", str(LEGACY_FINAL_EPISODES),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("extended_horizon"):
            cmd += ["--extended-horizon"]
        if spec.get("stalemate_window"):
            cmd += ["--stalemate-window", str(spec["stalemate_window"])]
        if spec.get("no_engage_zone"):
            cmd += ["--no-engage-zone"]
        if spec.get("use_unit_fusion"):
            cmd += ["--use-unit-fusion"]
        if spec.get("use_im_cross_attn"):
            cmd += ["--use-im-cross-attn"]
        if spec.get("adaptive_max_clusters"):
            cmd += ["--adaptive-max-clusters"]
        if spec.get("use_popart"):
            cmd += ["--use-popart"]
        if spec.get("im_channels") is not None:
            cmd += ["--im-channels", str(spec["im_channels"])]
        if spec.get("legacy_episode_limit") is not None:
            cmd += ["--legacy-episode-limit", str(spec["legacy_episode_limit"])]
        if spec.get("curriculum_warmup_frac"):
            cmd += [
                "--curriculum-warmup-frac", str(spec["curriculum_warmup_frac"]),
                "--curriculum-bot-start-prob", str(spec.get("curriculum_bot_start_prob", 0.85)),
            ]
        if spec.get("no_dynamic_codebook"):
            cmd += ["--no-dynamic-codebook"]
        if spec.get("no_guidance"):
            cmd += ["--no-guidance"]
        latest_ckpt = arm_dir / "checkpoint_latest.pt"
        if latest_ckpt.is_file() and latest_ckpt.stat().st_size > 10240 and zipfile.is_zipfile(latest_ckpt):
            cmd += ["--resume-from", str(latest_ckpt)]
        return cmd

    if kind == "baseline":
        cmd = [
            py, "-m", "hrl_v2.run_baseline",
            "--algo", spec["algo"],
            "--scenario", spec["scenario"],
            "--regime", spec["regime"],
            "--seed", str(spec["seed"]),
            "--train-episodes", str(spec["train_episodes"]),
            "--eval-every-episodes", str(spec["eval_every_episodes"]),
            "--rolling-window", str(spec.get("rolling_window", ROLLING_WINDOW)),
            "--val-repeats", str(SC2BA_VAL_REPEATS),
            "--test-repeats", str(SC2BA_TEST_REPEATS),
            "--legacy-eval-episodes", str(LEGACY_EVAL_EPISODES),
            "--legacy-final-episodes", str(LEGACY_FINAL_EPISODES),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("extended_horizon"):
            cmd += ["--extended-horizon"]
        if spec.get("stalemate_window"):
            cmd += ["--stalemate-window", str(spec["stalemate_window"])]
        if spec.get("legacy_episode_limit") is not None:
            cmd += ["--legacy-episode-limit", str(spec["legacy_episode_limit"])]
        latest_ckpt = arm_dir / "checkpoint_latest.pt"
        if latest_ckpt.is_file() and latest_ckpt.stat().st_size > 10240 and zipfile.is_zipfile(latest_ckpt):
            cmd += ["--resume-from", str(latest_ckpt)]
        return cmd

    if kind == "pk":
        cmd = [
            py, "-m", "hrl_v2.arena_pk",
            "--scenario", spec["scenario"],
            "--layouts", spec.get("layouts", "standard,offset,diagonal,near"),
            "--repeats", str(spec.get("repeats", PK_REPEATS)),
            "--seed", str(spec["seed"]),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("extended_horizon"):
            cmd += ["--extended-horizon"]
        if spec.get("stalemate_window"):
            cmd += ["--stalemate-window", str(spec["stalemate_window"])]
        for ag in spec["pk_agents"]:
            dep_dir = out_root / "arms" / ag["dep_arm"]
            ckpt = dep_dir / "checkpoint_final.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"PK dependency checkpoint missing: {ckpt}")
            cmd += ["--agent", f"{ag['label']}={ag['kind']}:{ckpt}"]
        return cmd

    raise ValueError(f"Unsupported arm kind: {kind}")


def _run_one_arm(
    spec: dict,
    *,
    out_root: Path,
    host_id: str,
    direction: str,
    device: str,
    gpu_idx: Optional[int],
    wnc_url: str,
    repo_root: Path,
    adaptive_seed_budget: bool = True,
) -> dict:
    if adaptive_seed_budget:
        spec, adapt_rec = adapt_episode_budget_from_prior_seed(out_root, spec)
        if adapt_rec is not None and adapt_rec["delta_episodes"] != 0:
            adapt_log = out_root / "v14_budget_adaptations.jsonl"
            with adapt_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": iso_now(), **adapt_rec}, ensure_ascii=False) + "\n")
            print(
                f"[BUDGET ADAPT] {spec['arm_key']}: {adapt_rec['base_episodes']} -> {adapt_rec['adapted_episodes']} eps "
                f"({adapt_rec['delta_episodes']:+d}, {adapt_rec['action']} | {adapt_rec['reason']})",
                flush=True,
            )
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        return {"arm_key": spec["arm_key"], "status": "skipped"}

    # Cross-process guard: never overwrite an arm actively running in another host/session
    existing_status = arm_dir / "status.json"
    if existing_status.is_file():
        try:
            st_obj = json.loads(existing_status.read_text(encoding="utf-8"))
            if st_obj.get("state") == "running" and st_obj.get("host_id") != host_id:
                upd_raw = st_obj.get("updated_at")
                if upd_raw:
                    upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
                    age_s = (datetime.now(timezone.utc) - upd_dt).total_seconds()
                    if age_s < 1800:
                        return {"arm_key": spec["arm_key"], "status": "skipped"}
        except Exception:
            pass

    arm_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / ".tmp" / spec["arm_key"].replace("/", "__")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    run_device = device
    run_gpu = gpu_idx
    t0 = perf_counter()
    log_path = arm_dir / "worker.log"
    try:
        max_attempts = 2
        proc = None
        tail = ""
        for attempt in range(max_attempts):
            status_meta = {
                "batch_id": BATCH_ID,
                "arm_key": spec["arm_key"],
                "track": spec["track"],
                "scenario": spec["scenario"],
                "regime": spec["regime"],
                "method": spec["method"],
                "seed": spec["seed"],
                "host_id": host_id,
                "direction": direction,
                "gpu": run_gpu,
            }
            _write_and_report_status(
                arm_dir, spec, state="running", host_id=host_id, direction=direction,
                gpu=run_gpu, episodes=0, wnc_url=wnc_url,
            )

            env = os.environ.copy()
            env["PYTHONPATH"] = str(repo_root)
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env["TMPDIR"] = str(tmp_dir)
            env["TEMP"] = str(tmp_dir)
            env["TMP"] = str(tmp_dir)
            env["HRL_V2_STATUS_META"] = json.dumps(status_meta, ensure_ascii=False)
            # Keep CPU thread pools bounded to 1 per worker so parallel workers never oversubscribe CPU
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            if run_device == "cpu" or run_gpu is None:
                env["CUDA_VISIBLE_DEVICES"] = ""
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(run_gpu)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

            cmd = _build_arm_command(spec, arm_dir, out_root, run_device)
            mode = "w" if attempt == 0 else "a"
            with log_path.open(mode, encoding="utf-8") as log_f:
                log_f.write(
                    f"\n# ATTEMPT {attempt + 1}/{max_attempts} CMD: {' '.join(cmd)}\n"
                    f"# DEVICE: {run_device} GPU: {run_gpu}\n# STARTED: {iso_now()}\n\n"
                )
                log_f.flush()
                proc = subprocess.run(cmd, cwd=str(repo_root), env=env, stdout=log_f, stderr=subprocess.STDOUT)

            if proc.returncode == 0 and (arm_dir / "done.json").is_file():
                break

            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
            is_oom = ("CUDA out of memory" in tail) or ("CUDA error: out of memory" in tail) or ("OutOfMemoryError" in tail)
            is_ws = ("Websocket timed out" in tail) or ("pysc2.lib.protocol.ConnectionError" in tail)
            if attempt + 1 < max_attempts and (is_oom or is_ws):
                if is_oom and run_device != "cpu":
                    print(
                        f"[AUTO-RETRY OOM->CPU] {spec['arm_key']} hit CUDA OOM on GPU {run_gpu}; "
                        f"falling back to CPU after 10s",
                        flush=True,
                    )
                    run_device = "cpu"
                    run_gpu = None
                else:
                    print(f"[AUTO-RETRY WS] {spec['arm_key']} transient SC2 disconnect; retrying in 10s", flush=True)
                sleep(10.0)
                continue
            break

        wall = round(perf_counter() - t0, 2)
        if proc is None or proc.returncode != 0 or not (arm_dir / "done.json").is_file():
            err_tail = log_path.read_text(encoding="utf-8", errors="replace")[-700:] if log_path.exists() else tail[-700:]
            err_msg = f"Exit code {proc.returncode if proc else -1}. {err_tail}"
            _write_and_report_status(
                arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
                gpu=run_gpu, episodes=0, wall_seconds=wall, error=err_msg, wnc_url=wnc_url,
            )
            return {"arm_key": spec["arm_key"], "status": "blocked", "error": err_msg}

        done_data = json.loads((arm_dir / "done.json").read_text(encoding="utf-8"))
        if spec["kind"] == "pk" and (arm_dir / "pk_matrix.json").is_file():
            pk_mirror = out_root.parent / "pk" / f"v14_{spec['scenario']}_s{spec['seed']}"
            pk_mirror.mkdir(parents=True, exist_ok=True)
            for fname in ("pk_matrix.json", "pk_summary.csv", "done.json"):
                src = arm_dir / fname
                if src.is_file():
                    (pk_mirror / fname).write_bytes(src.read_bytes())

        wr_val = None
        r100_val = None
        if spec["kind"] == "pk":
            ranking = done_data.get("ranking") or []
            if ranking:
                wr_val = round(float(ranking[0].get("mean_win_rate", 0.0)) * 100.0, 2)
        else:
            raw_wr = done_data.get("bot_win_rate") if spec["scenario"].startswith("MM") else done_data.get("all9_win_rate")
            if raw_wr is not None:
                wr_val = round(float(raw_wr) * 100.0, 2)
            raw_r100 = done_data.get("rolling100_win_rate")
            if raw_r100 is not None:
                r100_val = round(float(raw_r100) * 100.0, 2)

        done_data["host_id"] = host_id
        done_data["direction"] = direction
        done_data["gpu_index"] = run_gpu
        write_json(arm_dir / "done.json", done_data)

        _write_and_report_status(
            arm_dir, spec, state="completed", host_id=host_id, direction=direction,
            gpu=run_gpu,
            episodes=int(done_data.get("train_episodes", spec["train_episodes"])),
            env_steps=int(done_data.get("train_steps", 0)) if done_data.get("train_steps") is not None else None,
            all9_win_rate=wr_val,
            rolling100_win_rate=r100_val,
            wall_seconds=wall,
            wnc_url=wnc_url,
        )
        print(f"[DONE v14] {spec['arm_key']} | wr={wr_val}% | r100={r100_val}% | {wall}s", flush=True)
        return {"arm_key": spec["arm_key"], "status": "completed", "wr": wr_val, "wall_seconds": wall}
    except Exception as exc:
        wall = round(perf_counter() - t0, 2)
        _write_and_report_status(
            arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
            gpu=run_gpu, episodes=0, wall_seconds=wall, error=str(exc), wnc_url=wnc_url,
        )
        return {"arm_key": spec["arm_key"], "status": "blocked", "error": str(exc)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_init(args) -> None:
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else V14_STAGE1_SEEDS
    scope = getattr(args, "scope", "core")
    if scope == "ext":
        manifest = build_v14_ext_manifest(seeds=seeds)
        mpath = out_root / "v14_ext_queue_manifest.json"
    else:
        manifest = build_v14_manifest(seeds=seeds)
        mpath = out_root / "v14_queue_manifest.json"
    write_json(mpath, manifest)
    print(
        f"[INIT {BATCH_ID} scope={scope}] wrote {manifest['total_arms']} arms "
        f"(seeds={list(seeds)}) -> {mpath}",
        flush=True,
    )


def _load_specs_for_scope(out_root: Path, scope: str) -> List[dict]:
    def _load_one(mpath: Path, builder) -> List[dict]:
        if mpath.is_file():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        else:
            manifest = builder()
            write_json(mpath, manifest)
        return [g["spec"] for g in manifest["groups"]]

    if scope == "ext":
        return _load_one(out_root / "v14_ext_queue_manifest.json", build_v14_ext_manifest)
    if scope == "all":
        seen: Set[str] = set()
        merged: List[dict] = []
        for s in _load_one(out_root / "v14_queue_manifest.json", build_v14_manifest) + _load_one(
            out_root / "v14_ext_queue_manifest.json", build_v14_ext_manifest
        ):
            if s["arm_key"] not in seen:
                seen.add(s["arm_key"])
                merged.append(s)
        return merged
    return _load_one(out_root / "v14_queue_manifest.json", build_v14_manifest)


def _pk_dep_still_pending_on_disk(out_root: Path, dep_arm: str) -> bool:
    dep_dir = out_root / "arms" / dep_arm
    if (dep_dir / "done.json").is_file() and (dep_dir / "checkpoint_final.pt").is_file():
        return False
    st_path = dep_dir / "status.json"
    if not st_path.is_file():
        # Queued in another worker session
        return True
    try:
        st_obj = json.loads(st_path.read_text(encoding="utf-8"))
        return st_obj.get("state") in ("running", "queued")
    except Exception:
        return True


def cmd_run(args) -> None:
    out_root = Path(args.out_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    out_root.mkdir(parents=True, exist_ok=True)
    scope = getattr(args, "scope", "core")
    all_specs = _load_specs_for_scope(out_root, scope)

    wanted_tracks = {t.strip() for t in args.tracks.split(",") if t.strip()} if args.tracks else None
    wanted_seeds = {int(s.strip()) for s in args.seeds.split(",") if s.strip()} if args.seeds else None
    wanted_scens = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None
    wanted_keys: Optional[Set[str]] = None
    arm_keys_file = getattr(args, "arm_keys_file", "")
    if arm_keys_file:
        kf = Path(arm_keys_file)
        if kf.is_file():
            wanted_keys = {ln.strip() for ln in kf.read_text(encoding="utf-8").splitlines() if ln.strip()}
    gpu_list: List[Optional[int]] = (
        [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
        if (args.gpus and args.device != "cpu")
        else ([0] if args.device == "cuda" else [None])
    )

    if wanted_tracks:
        all_specs = [s for s in all_specs if s["track"] in wanted_tracks]
    if wanted_seeds:
        all_specs = [s for s in all_specs if int(s["seed"]) in wanted_seeds]
    if wanted_scens:
        all_specs = [s for s in all_specs if s["scenario"] in wanted_scens]
    if wanted_keys is not None:
        all_specs = [s for s in all_specs if s["arm_key"] in wanted_keys]
    if args.direction == "backward":
        all_specs = list(reversed(all_specs))

    pending: List[dict] = []
    results: List[dict] = []
    for spec in all_specs:
        if (_arm_dir(out_root, spec) / "done.json").is_file():
            results.append({"arm_key": spec["arm_key"], "status": "skipped"})
        else:
            pending.append(spec)

    n_workers = max(1, int(args.workers))
    wait_external_pk = bool(getattr(args, "wait_external_pk", False))
    print(
        f"[START {BATCH_ID}] host={args.host_id} dir={args.direction} device={args.device} "
        f"gpus={gpu_list} workers={n_workers} pending={len(pending)} pre_completed={len(results)} "
        f"wait_ext_pk={wait_external_pk} out={out_root}",
        flush=True,
    )

    cond = Condition()
    in_flight: Set[str] = set()
    blocked_keys: Set[str] = set()

    def _pop_next_ready() -> Tuple[Optional[dict], bool]:
        while True:
            for idx, spec in enumerate(pending):
                if spec["kind"] == "pk" and _pk_checkpoints_ready(out_root, spec):
                    pending.pop(idx)
                    in_flight.add(spec["arm_key"])
                    return spec, False

            for idx, spec in enumerate(pending):
                if spec["kind"] != "pk":
                    pending.pop(idx)
                    in_flight.add(spec["arm_key"])
                    return spec, False

            if not pending:
                return None, True

            still_possible = False
            for spec in pending:
                for d in _pk_deps(spec):
                    if d in in_flight or (wait_external_pk and _pk_dep_still_pending_on_disk(out_root, d)):
                        still_possible = True
                        break
                if still_possible:
                    break

            if still_possible:
                cond.wait(timeout=15.0 if wait_external_pk else 2.0)
                continue

            unmet = pending.pop(0)
            missing = [
                d for d in _pk_deps(unmet)
                if not ((out_root / "arms" / d / "checkpoint_final.pt").is_file())
            ]
            err_msg = f"PK prerequisites unavailable ({len(missing)} missing): {', '.join(missing[:5])}"
            _write_and_report_status(
                _arm_dir(out_root, unmet), unmet, state="blocked",
                host_id=args.host_id, direction=args.direction,
                gpu=gpu_list[0], episodes=0, error=err_msg, wnc_url=args.wnc_url,
            )
            results.append({"arm_key": unmet["arm_key"], "status": "blocked", "error": err_msg})
            blocked_keys.add(unmet["arm_key"])
            print(f"[BLOCKED v14 PK] {unmet['arm_key']} | {err_msg}", flush=True)

    def _worker_loop(worker_idx: int) -> None:
        gpu_idx = gpu_list[worker_idx % len(gpu_list)]
        while True:
            with cond:
                spec, should_exit = _pop_next_ready()
            if should_exit or spec is None:
                return
            res = _run_one_arm(
                spec,
                out_root=out_root,
                host_id=args.host_id,
                direction=args.direction,
                device=args.device,
                gpu_idx=gpu_idx,
                wnc_url=args.wnc_url,
                repo_root=repo_root,
                adaptive_seed_budget=not bool(getattr(args, "no_adaptive_seed_budget", False)),
            )
            with cond:
                in_flight.discard(spec["arm_key"])
                results.append(res)
                if res["status"] == "blocked":
                    blocked_keys.add(spec["arm_key"])
                cond.notify_all()

    threads = [
        Thread(target=_worker_loop, args=(i,), name=f"v14-worker-{i}", daemon=False)
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    completed = sum(1 for r in results if r["status"] in ("completed", "skipped"))
    blocked = sum(1 for r in results if r["status"] == "blocked")
    write_json(out_root / "v14_run_summary.json", {
        "batch_id": BATCH_ID,
        "host_id": args.host_id,
        "direction": args.direction,
        "workers": n_workers,
        "gpus": gpu_list,
        "updated_at": iso_now(),
        "completed_or_skipped": completed,
        "blocked": blocked,
        "total_processed": len(results),
    })
    print(f"[FINISH {BATCH_ID}] completed_or_skipped={completed} blocked={blocked}", flush=True)


def _classify_blocked_error(err: str, method: str = "") -> str:
    low = (err or "").lower()
    if (
        "cuda out of memory" in low
        or "cuda error: out of memory" in low
        or "outofmemoryerror" in low
        or "memory in use" in low
        or "module._apply(fn)" in low
    ):
        return "CUDA_OOM"
    if "pk prerequisites unavailable" in low:
        return "PK_PREREQS_MISSING"
    if "sc2path" in low or ("reset_round" in low and "full_restart" in low):
        return "MISSING_SC2PATH"
    if "websocket timed out" in low or "connectionerror" in low or "pysc2/lib/stopwatch" in low or "_catch_game_end" in low:
        return "SC2_WEBSOCKET_TIMEOUT"
    return "OTHER"


def _detect_sc2_path(repo_root: Path) -> str:
    candidates = [
        os.environ.get("SC2PATH", ""),
        str(repo_root / ".sc2"),
        str(repo_root.parent / "StarCraftII"),
        str(repo_root / "StarCraftII"),
        "/data/Share/Student/2020/BaiChunhui/StarCraftII",
        "/data/Share/Student/2020/BaiChunhui/SC2BA-Lab/.sc2",
    ]
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_dir() and ((p / "Versions").is_dir() or (p / "Maps").is_dir()):
            return str(p)
    return str(repo_root / ".sc2")


def _query_gpu_free_mib() -> Dict[int, int]:
    free_map: Dict[int, int] = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        for ln in out.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                free_map[int(parts[0])] = int(parts[1])
    except Exception:
        pass
    return free_map


def _tmux_session_exists(name: str) -> bool:
    try:
        rc = subprocess.run(
            ["tmux", "has-session", "-t", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).returncode
        return rc == 0
    except Exception:
        return False


def cmd_repair_blocked(args) -> None:
    out_root = Path(args.out_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    arms_root = out_root / "arms"
    blocked_items: List[dict] = []

    if arms_root.is_dir():
        for sf in sorted(arms_root.glob("*/*/*/*/status.json")):
            arm_dir = sf.parent
            if (arm_dir / "done.json").is_file():
                continue
            try:
                st = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if st.get("state") != "blocked":
                continue
            rel = arm_dir.relative_to(arms_root).as_posix()
            parts = rel.split("/")
            scenario = parts[0] if len(parts) >= 1 else str(st.get("scenario", ""))
            regime = parts[1] if len(parts) >= 2 else str(st.get("regime", ""))
            method = parts[2] if len(parts) >= 3 else str(st.get("method", ""))
            err_str = str(st.get("error") or "")
            cat = _classify_blocked_error(err_str, method)
            ckpt = arm_dir / "checkpoint_latest.pt"
            has_ckpt = bool(ckpt.is_file() and ckpt.stat().st_size > 10240)
            blocked_items.append({
                "arm_key": rel,
                "scenario": scenario,
                "regime": regime,
                "method": method,
                "host_id": st.get("host_id"),
                "gpu": st.get("gpu"),
                "category": cat,
                "has_checkpoint": has_ckpt,
                "status_path": str(sf),
            })

    by_category: Dict[str, int] = {}
    for it in blocked_items:
        by_category[it["category"]] = by_category.get(it["category"], 0) + 1

    preferred_gpus = [int(g.strip()) for g in args.preferred_gpus.split(",") if g.strip().isdigit()]
    gpu_free = _query_gpu_free_mib()
    chosen_gpu: Optional[int] = None
    best_free = -1
    for g in preferred_gpus:
        fm = gpu_free.get(g, -1)
        if fm >= int(args.min_gpu_free_mib) and fm > best_free:
            best_free = fm
            chosen_gpu = g

    gpu_arms: List[str] = []
    cpu_arms: List[str] = []
    pk_wait_arms: List[str] = []

    for it in blocked_items:
        ak = it["arm_key"]
        cat = it["category"]
        method = it["method"]
        if cat == "PK_PREREQS_MISSING" or method == "arena-pk":
            pk_wait_arms.append(ak)
            cpu_arms.append(ak)
        elif cat == "CUDA_OOM" and method != "pymarl-qmix" and chosen_gpu is not None:
            gpu_arms.append(ak)
        else:
            # QMIX CUDA OOM -> route to CPU (zero VRAM spike); WS timeout / SC2PATH -> CPU w/ checkpoint resume
            cpu_arms.append(ak)

    result: dict = {
        "ok": True,
        "applied": bool(args.apply),
        "blocked_found": len(blocked_items),
        "by_category": by_category,
        "chosen_gpu": chosen_gpu,
        "chosen_gpu_free_mib": best_free if chosen_gpu is not None else None,
        "gpu_arms": gpu_arms,
        "cpu_arms": cpu_arms,
        "pk_wait_arms": pk_wait_arms,
        "gpu_session": None,
        "cpu_session": None,
    }

    if args.apply and blocked_items:
        # 1. Clean ONLY blocked status.json files (strictly preserving checkpoint_latest.pt & running/done arms)
        for it in blocked_items:
            sf = Path(it["status_path"])
            try:
                if sf.is_file():
                    sf.unlink()
            except Exception:
                pass

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        logs_dir = repo_root / "deployment-logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        tmp_base = out_root / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        sc2_path = _detect_sc2_path(repo_root)
        py_bin = sys.executable

        def _spawn_tmux(base_name: str, arm_list: List[str], *, device: str, gpu: Optional[int], workers: int, host_id: str, wait_pk: bool) -> str:
            sess = base_name if not _tmux_session_exists(base_name) else f"{base_name}_{ts}"
            keys_file = out_root / f".repair_{sess}.txt"
            keys_file.write_text("\n".join(arm_list) + "\n", encoding="utf-8")
            log_file = logs_dir / f"{sess}.log"
            env_parts = [
                f"PYTHONPATH={repo_root}",
                f"SC2PATH={sc2_path}",
                f"TMPDIR={tmp_base}",
                f"TEMP={tmp_base}",
                f"TMP={tmp_base}",
                "OMP_NUM_THREADS=1",
                "MKL_NUM_THREADS=1",
                "OPENBLAS_NUM_THREADS=1",
                "PYTHONUTF8=1",
                "PYTHONUNBUFFERED=1",
            ]
            if device == "cpu" or gpu is None:
                env_parts.append("CUDA_VISIBLE_DEVICES=''")
                gpu_cli = ""
            else:
                env_parts.append("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128")
                gpu_cli = f" --gpus {gpu}"
            pk_cli = " --wait-external-pk" if wait_pk else ""
            cmd_str = (
                f"cd {repo_root} && {' '.join(env_parts)} "
                f"{py_bin} -m hrl_v2.v14_distributed run --scope all --direction forward "
                f"--workers {max(1, min(workers, len(arm_list)))} --device {device}{gpu_cli} "
                f"--host-id {host_id} --out-root {out_root} --arm-keys-file {keys_file}{pk_cli} "
                f"--wnc-url '' 2>&1 | tee {log_file}"
            )
            subprocess.run(["tmux", "new-session", "-d", "-s", sess, cmd_str], check=True)
            return sess

        if gpu_arms and chosen_gpu is not None:
            result["gpu_session"] = _spawn_tmux(
                f"v14_repair_gpu{chosen_gpu}",
                gpu_arms,
                device="cuda",
                gpu=chosen_gpu,
                workers=int(args.gpu_workers),
                host_id=f"gpu-server-gpu{chosen_gpu}",
                wait_pk=False,
            )
        if cpu_arms:
            result["cpu_session"] = _spawn_tmux(
                "v14_repair_cpu",
                cpu_arms,
                device="cpu",
                gpu=None,
                workers=int(args.cpu_workers),
                host_id="gpu-server-repair-cpu",
                wait_pk=bool(pk_wait_arms),
            )

    print(json.dumps(result, ensure_ascii=False), flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Distributed queue runner for v14_dyim_v3 (GPU/CPU).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize deterministic v14 queue manifest (core 309 or ext 309 arms)")
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V14_ROOT)
    p_init.add_argument("--seeds", default="", help="Optional comma-separated seeds override (default 101,202,303)")
    p_init.add_argument("--scope", choices=["core", "ext"], default="core", help="core (6 main maps) or ext (remaining 13 maps)")

    p_run = sub.add_parser("run", help="Run v14_dyim_v3 arms with dynamic PK scheduling & status reporting")
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V14_ROOT)
    p_run.add_argument("--scope", choices=["core", "ext", "all"], default="core", help="core, ext, or all (merged)")
    p_run.add_argument("--workers", type=int, default=24)
    p_run.add_argument("--direction", choices=["forward", "backward"], default="forward")
    p_run.add_argument("--host-id", default="gpu-server")
    p_run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    p_run.add_argument("--gpus", default="4", help="Comma-separated GPU IDs to pin workers to (e.g. '4' or '4,5')")
    p_run.add_argument("--tracks", default="", help="Optional comma-separated tracks filter")
    p_run.add_argument("--seeds", default="", help="Optional comma-separated seeds filter")
    p_run.add_argument("--scenarios", default="", help="Optional comma-separated scenarios filter")
    p_run.add_argument("--arm-keys-file", default="", help="Optional file listing exact arm_key targets (one per line)")
    p_run.add_argument("--wait-external-pk", action="store_true", help="Wait for PK deps running/queued in external sessions")
    p_run.add_argument("--no-adaptive-seed-budget", action="store_true", help="Disable seed-to-seed dynamic episode scaling")
    p_run.add_argument("--wnc-url", default="", help="Optional WNC /studio/experiment-console.json endpoint")

    p_rep = sub.add_parser("repair-blocked", help="Classify blocked v14 arms by root cause and non-disruptively requeue")
    p_rep.add_argument("--out-root", type=Path, default=DEFAULT_V14_ROOT)
    p_rep.add_argument("--apply", action="store_true", help="Reset blocked status files and launch isolated recovery tmux sessions")
    p_rep.add_argument("--preferred-gpus", default="4,6,7", help="Comma-separated candidate GPU indices for non-QMIX GPU retries")
    p_rep.add_argument("--min-gpu-free-mib", type=int, default=4500, help="Minimum free VRAM (MiB) required to route GPU retries")
    p_rep.add_argument("--gpu-workers", type=int, default=2, help="Max concurrent workers for GPU recovery session")
    p_rep.add_argument("--cpu-workers", type=int, default=6, help="Max concurrent workers for CPU/PK recovery session")
    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "repair-blocked":
        cmd_repair_blocked(args)


if __name__ == "__main__":
    main()
