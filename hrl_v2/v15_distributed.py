"""Distributed ready-first queue runner for Batch v15_anneal_eval.

Runs on top of completed v14_dyim_v3 checkpoints (STRICTLY READ-ONLY on v14_dyim_v3):
  1. Late-stage smooth 3-level exploration/temperature cosine annealing:
       - DyIM-v3 / ablations / IM sensitivity: cosine T: 1.0 -> 0.08 across all 3 levels
         (upper granularity, cluster latent skill, lower atomic actor) + entropy coef -> 0.05x
         with exact on-policy PPO ratio=1.0 (identical T in rollout and update).
       - onpolicy-mappo: cosine entropy_coef -> 0.05x + smooth deterministic rollout rate 0 -> 0.95.
       - pymarl-qmix: cosine epsilon 0.05 -> 0.005 over the continuation tail.
  2. Matched periodic frozen deterministic evaluation every 500 episodes:
       - Legacy MM & SC2BA fixed-bot: 32 frozen games vs bot (standard+near for SC2BA).
       - SC2BA pool-all9: 36 frozen games (2 layouts standard+near x 9 opponents x 2 repeats).
       - Logged to both learning_curve.json and frozen_eval_500.jsonl, followed by full
         108/100-game final frozen evaluation at the end of the tail.
  3. Prerequisite-ready-first execution:
       - Immediately runs arms whose v14 parent already has done.json + valid checkpoint_final.pt.
       - Arms whose v14 parent is still running wait automatically when --wait-v14 is passed
         and launch as soon as v14 finishes them (zero writes or disruption to v14).
"""

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Condition, Thread
from time import perf_counter, sleep
from typing import Dict, List, Optional, Sequence, Set, Tuple
import zipfile

try:
    import pwd
except ImportError:
    pwd = None  # Windows fallback

from bch.records import write_json

from .v14_distributed import (
    ALL_METHODS,
    DEFAULT_V14_ROOT,
    LEGACY_FINAL_EPISODES,
    ROLLING_WINDOW,
    SC2BA_TEST_REPEATS,
    STALEMATE_WINDOW,
    V14_STAGE1_SEEDS,
    _detect_sc2_path,
    build_v14_ext_manifest,
    build_v14_manifest,
    iso_now,
    post_wnc_report,
)

BATCH_ID = "v15_anneal_eval"
DEFAULT_V15_ROOT = Path(__file__).resolve().parent / "runs" / BATCH_ID

V15_EVAL_EVERY_EPISODES = 500
V15_LEGACY_EVAL_GAMES = 32
V15_SC2BA_VAL_REPEATS = 2  # 2 layouts (standard+near) x 9 opps x 2 = 36 games
V15_ANNEAL_TEMP_START = 1.0
V15_ANNEAL_TEMP_END = 0.08
V15_ANNEAL_ENTROPY_END_FRAC = 0.05

SHORT_4K_SCENARIOS: Set[str] = {"MM4", "MM4dist", "MM4distm"}

V15_TRACK_PRIORITY: Tuple[str, ...] = (
    "v15-Main",
    "v15-Ext-Legacy5",
    "v15-Ext-SC2BA8",
    "v15-Ablation",
    "v15-Sensitivity",
    "v15-Ext-Legacy5-Ab",
)

POLICY_FILENAME = "v15_dispatch_policy.json"

DEFAULT_V15_POLICY: dict = {
    "mode": "auto",  # auto | paused | cpu_only
    "allowed_gpus": [0, 1, 2, 3, 4, 5, 6, 7],
    "blocked_gpus": [],
    "shared_allow_gpus": [],
    "allow_shared_other_user_gpus": True,
    "prefer_own_cards": False,
    "min_gpu_free_mib": 5000,
    "max_gpu_util_pct": 75,
    "vram_per_worker_mib": 900,
    "max_workers_per_gpu": 16,
    "max_total_gpu_workers": 16,
    "qmix_on_cpu": True,
    "cpu_fallback_enabled": True,
    "max_cpu_load_ratio": 1.75,
    "max_cpu_workers": 8,
}


def load_dispatch_policy(out_root: Path) -> dict:
    """Hot-reload live v15 scheduling policy from disk before every arm dispatch."""
    merged = dict(DEFAULT_V15_POLICY)
    p = out_root / POLICY_FILENAME
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if k in merged or k in ("updated_at", "updated_by"):
                        merged[k] = v
        except Exception:
            pass
    merged["allowed_gpus"] = [int(g) for g in (merged.get("allowed_gpus") or []) if isinstance(g, int) or str(g).isdigit()]
    merged["blocked_gpus"] = [int(g) for g in (merged.get("blocked_gpus") or []) if isinstance(g, int) or str(g).isdigit()]
    merged["shared_allow_gpus"] = [int(g) for g in (merged.get("shared_allow_gpus") or []) if isinstance(g, int) or str(g).isdigit()]
    return merged


def _probe_live_host_resources() -> dict:
    """Deterministic real-time hardware probe (nvidia-smi + /proc owners + CPU loadavg)."""
    self_user = getpass.getuser()
    cores = max(1, os.cpu_count() or 1)
    try:
        load1, load5, load15 = os.getloadavg()
    except Exception:
        load1 = load5 = load15 = 0.0
    gpus: Dict[int, dict] = {}
    uuid_to_idx: Dict[str, int] = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=6,
        )
        for ln in out.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) < 6:
                continue
            idx = int(parts[0])
            uuid_to_idx[parts[1]] = idx
            gpus[idx] = {
                "index": idx,
                "used_mib": int(float(parts[2])),
                "free_mib": int(float(parts[3])),
                "total_mib": int(float(parts[4])),
                "util_pct": float(parts[5]),
                "self_procs": 0,
                "other_procs": 0,
                "other_users": [],
            }
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=6,
        )
        for ln in apps.strip().splitlines():
            if not ln.strip():
                continue
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) < 2:
                continue
            g_idx = uuid_to_idx.get(parts[0])
            if g_idx is None or g_idx not in gpus:
                continue
            pid = parts[1]
            user = "unknown"
            if pwd is not None:
                try:
                    user = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
                except Exception:
                    user = "unknown"
            if user == self_user:
                gpus[g_idx]["self_procs"] += 1
            else:
                gpus[g_idx]["other_procs"] += 1
                if user not in gpus[g_idx]["other_users"]:
                    gpus[g_idx]["other_users"].append(user)
    except Exception:
        pass
    return {
        "self_user": self_user,
        "cores": cores,
        "load1": round(load1, 2),
        "load5": round(load5, 2),
        "load15": round(load15, 2),
        "load_ratio": round(load1 / cores, 3),
        "gpus": gpus,
    }


def _select_auto_target(
    spec: dict,
    policy: dict,
    probe: dict,
    in_flight_by_gpu: Dict[int, int],
    in_flight_cpu: int,
) -> Tuple[Optional[str], Optional[int], str]:
    """Pure deterministic (zero-LLM) GPU/CPU placement rule evaluator."""
    mode = str(policy.get("mode", "auto"))
    if mode == "paused":
        return None, None, "paused by operator policy"

    load_ratio = float(probe.get("load_ratio", 0.0))
    max_load_ratio = float(policy.get("max_cpu_load_ratio", 1.65))
    max_cpu_w = int(policy.get("max_cpu_workers", 8))
    cpu_ok = (load_ratio <= max_load_ratio) and (in_flight_cpu < max_cpu_w)

    if mode == "cpu_only":
        if cpu_ok:
            return "cpu", None, f"cpu_only policy (load_ratio={load_ratio:.2f}<={max_load_ratio})"
        return None, None, f"cpu_only throttled (load_ratio={load_ratio:.2f}, cpu_w={in_flight_cpu}/{max_cpu_w})"

    if spec.get("method") == "pymarl-qmix" and bool(policy.get("qmix_on_cpu", True)):
        if cpu_ok:
            return "cpu", None, f"qmix_on_cpu rule (load_ratio={load_ratio:.2f}, cpu_w={in_flight_cpu}/{max_cpu_w})"
        return None, None, f"qmix_on_cpu throttled (load_ratio={load_ratio:.2f}, cpu_w={in_flight_cpu}/{max_cpu_w})"

    allowed = set(policy.get("allowed_gpus") or [])
    blocked = set(policy.get("blocked_gpus") or [])
    shared_allow = set(policy.get("shared_allow_gpus") or [])
    allow_shared_all = bool(policy.get("allow_shared_other_user_gpus", True))
    min_free = int(policy.get("min_gpu_free_mib", 5000))
    max_util_shared = float(policy.get("max_gpu_util_pct", 75))
    vram_pad = max(200, int(policy.get("vram_per_worker_mib", 900)) // 3)
    max_per_gpu = int(policy.get("max_workers_per_gpu", 16))
    max_tot_gpu = int(policy.get("max_total_gpu_workers", 16))

    tot_in_flight_gpu = sum(in_flight_by_gpu.values())
    if tot_in_flight_gpu < max_tot_gpu:
        candidates: List[Tuple[float, int, str]] = []
        for idx, g in sorted((probe.get("gpus") or {}).items()):
            if idx not in allowed or idx in blocked:
                continue
            cur_w = in_flight_by_gpu.get(idx, 0)
            eff_free = int(g["free_mib"]) - cur_w * vram_pad
            if eff_free < min_free:
                continue
            other_n = int(g["other_procs"])
            used_mib = int(g["used_mib"])
            util_pct = float(g["util_pct"])
            if other_n == 0 and used_mib < 500 and util_pct <= 10.0:
                own_bonus = 4000.0
                tier_tag = "idle"
            elif other_n == 0:
                # Own-only card: NO artificial util block or rigid cap trap as long as VRAM >= min_free;
                # smooth util penalty naturally spreads new arms to less-loaded GPUs first!
                own_bonus = 2000.0
                tier_tag = "own_usable"
            else:
                if cur_w >= max_per_gpu:
                    continue
                if not allow_shared_all and idx not in shared_allow:
                    continue
                if util_pct > max_util_shared:
                    continue
                own_bonus = 0.0
                tier_tag = f"shared({','.join(g['other_users'][:2])})"
            score = eff_free + own_bonus - util_pct * 120.0 - cur_w * 1400.0
            candidates.append(
                (score, idx, f"GPU {idx} [{tier_tag}] free={g['free_mib']}MiB util={util_pct:.0f}% w={cur_w}")
            )
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            _, best_gpu, reason = candidates[0]
            return "cuda", best_gpu, reason

    if bool(policy.get("cpu_fallback_enabled", True)) and cpu_ok:
        return "cpu", None, f"cpu_fallback (no eligible GPU; load_ratio={load_ratio:.2f}, cpu_w={in_flight_cpu}/{max_cpu_w})"

    return None, None, f"waiting_resources (gpu_w={tot_in_flight_gpu}/{max_tot_gpu}, load_ratio={load_ratio:.2f})"


def _tail_episodes_for(scenario: str) -> int:
    return 2000 if scenario in SHORT_4K_SCENARIOS else 4000


def _v14_track_to_v15(track: str) -> str:
    if track.startswith("v14-"):
        return "v15-" + track[4:]
    return f"v15-{track}"


def build_v15_manifest(seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    """Build priority-ordered 597-arm continuation & periodic frozen-eval manifest from v14 core+ext."""
    m_core = build_v14_manifest(seeds=seeds)
    m_ext = build_v14_ext_manifest(seeds=seeds)

    raw_specs: List[dict] = []
    seen: Set[str] = set()
    for g in m_core["groups"] + m_ext["groups"]:
        sp = dict(g["spec"])
        if sp.get("kind") == "pk":
            continue
        ak = sp["arm_key"]
        if ak in seen:
            continue
        seen.add(ak)
        v15_track = _v14_track_to_v15(sp["track"])
        base_ep = int(sp["train_episodes"])
        tail_ep = _tail_episodes_for(sp["scenario"])
        sp["track"] = v15_track
        sp["parent_batch"] = "v14_dyim_v3"
        sp["parent_arm_key"] = ak
        sp["base_train_episodes"] = base_ep
        sp["anneal_tail_episodes"] = tail_ep
        sp["train_episodes"] = base_ep + tail_ep
        sp["train_steps"] = base_ep + tail_ep
        sp["eval_every_episodes"] = V15_EVAL_EVERY_EPISODES
        sp["anneal_temp_start"] = V15_ANNEAL_TEMP_START
        sp["anneal_temp_end"] = V15_ANNEAL_TEMP_END
        sp["anneal_entropy_end_frac"] = V15_ANNEAL_ENTROPY_END_FRAC
        sp["val_use_test_layouts"] = True
        raw_specs.append(sp)

    track_rank = {t: i for i, t in enumerate(V15_TRACK_PRIORITY)}
    raw_specs.sort(key=lambda s: (track_rank.get(s["track"], 99), int(s["seed"]), int(s.get("index", 0))))

    groups: List[dict] = []
    for idx, sp in enumerate(raw_specs):
        sp["index"] = idx
        ak = sp["arm_key"]
        groups.append({
            "index": idx,
            "group_id": f"{sp['track']}/{ak}",
            "track": sp["track"],
            "scenario": sp["scenario"],
            "regime": sp["regime"],
            "seed": sp["seed"],
            "methods": [sp["method"]],
            "train_steps": sp["train_episodes"],
            "train_episodes": sp["train_episodes"],
            "anneal_tail_episodes": sp["anneal_tail_episodes"],
            "eval_every_episodes": sp["eval_every_episodes"],
            "spec": sp,
        })

    return {
        "format": "hrl-v2-v15-manifest-v1",
        "batch_id": BATCH_ID,
        "parent_batch": "v14_dyim_v3",
        "created_at": iso_now(),
        "budget_unit": "episodes",
        "seeds": list(seeds),
        "methods": [m for m in ALL_METHODS if m != "arena-pk"],
        "anneal_temp_start": V15_ANNEAL_TEMP_START,
        "anneal_temp_end": V15_ANNEAL_TEMP_END,
        "anneal_entropy_end_frac": V15_ANNEAL_ENTROPY_END_FRAC,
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


def _arm_dir(root: Path, spec: dict) -> Path:
    return root / "arms" / spec["scenario"] / spec["regime"] / spec["method"] / f"seed_{spec['seed']}"


def _is_valid_ckpt(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 10240 and zipfile.is_zipfile(path)


def _v14_parent_info(v14_root: Path, spec: dict) -> Optional[dict]:
    """Return parent done metadata + checkpoint path iff v14 parent is completely finished."""
    pdir = _arm_dir(v14_root, spec)
    done_p = pdir / "done.json"
    ckpt_p = pdir / "checkpoint_final.pt"
    if not (done_p.is_file() and _is_valid_ckpt(ckpt_p)):
        return None
    try:
        done_data = json.loads(done_p.read_text(encoding="utf-8"))
        parent_ep = int(done_data.get("train_episodes") or spec["base_train_episodes"])
        return {
            "parent_dir": pdir,
            "checkpoint": ckpt_p,
            "parent_episodes": parent_ep,
            "done_data": done_data,
        }
    except Exception:
        return None


def _v14_parent_still_pending(v14_root: Path, spec: dict) -> bool:
    """Return True if v14 parent could still complete (running/queued/not yet started)."""
    pdir = _arm_dir(v14_root, spec)
    if (pdir / "done.json").is_file() and _is_valid_ckpt(pdir / "checkpoint_final.pt"):
        return False
    st_p = pdir / "status.json"
    if not st_p.is_file():
        return True
    try:
        st = json.loads(st_p.read_text(encoding="utf-8"))
        return st.get("state") in ("running", "queued")
    except Exception:
        return True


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
        "parent_batch": "v14_dyim_v3",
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
        "target_steps": int(target_episodes),
        "episodes": int(episodes),
        "target_episodes": int(target_episodes),
        "anneal_tail_episodes": int(spec["anneal_tail_episodes"]),
        "env_steps": int(env_steps) if env_steps is not None else None,
        "all9_win_rate": all9_win_rate,
        "rolling100_win_rate": rolling100_win_rate,
        "wall_seconds": wall_seconds,
        "error": error[:800],
        "updated_at": iso_now(),
    }
    write_json(arm_dir / "status.json", payload)
    post_wnc_report(wnc_url, payload)


def _build_v15_command(
    spec: dict,
    arm_dir: Path,
    resume_ckpt: Path,
    target_episodes: int,
    device: str,
) -> List[str]:
    py = sys.executable
    kind = spec["kind"]
    tail_ep = int(spec["anneal_tail_episodes"])
    eval_ep = int(spec.get("eval_every_episodes", V15_EVAL_EVERY_EPISODES))
    t_start = str(spec.get("anneal_temp_start", V15_ANNEAL_TEMP_START))
    t_end = str(spec.get("anneal_temp_end", V15_ANNEAL_TEMP_END))
    e_end = str(spec.get("anneal_entropy_end_frac", V15_ANNEAL_ENTROPY_END_FRAC))

    if kind == "dyim":
        cmd = [
            py, "-m", "hrl_v2.run_experiment",
            "--scenario", spec["scenario"],
            "--regime", spec["regime"],
            "--seed", str(spec["seed"]),
            "--train-episodes", str(target_episodes),
            "--eval-every-episodes", str(eval_ep),
            "--rolling-window", str(spec.get("rolling_window", ROLLING_WINDOW)),
            "--im-mode", str(spec.get("im_mode", "learnable")),
            "--im-kernel", str(spec.get("im_kernel", "range_adaptive")),
            "--im-sigma", str(spec.get("im_sigma", 3.0)),
            "--im-weight-mode", str(spec.get("im_weight_mode", "learnable")),
            "--split-merge-warmup-frac", str(spec.get("split_merge_warmup_frac", 0.30)),
            "--val-repeats", str(V15_SC2BA_VAL_REPEATS),
            "--test-repeats", str(SC2BA_TEST_REPEATS),
            "--legacy-eval-episodes", str(V15_LEGACY_EVAL_GAMES),
            "--legacy-final-episodes", str(LEGACY_FINAL_EPISODES),
            "--anneal-tail-episodes", str(tail_ep),
            "--anneal-temp-start", t_start,
            "--anneal-temp-end", t_end,
            "--anneal-entropy-end-frac", e_end,
            "--val-use-test-layouts",
            "--resume-from", str(resume_ckpt),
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
        return cmd

    if kind == "baseline":
        cmd = [
            py, "-m", "hrl_v2.run_baseline",
            "--algo", spec["algo"],
            "--scenario", spec["scenario"],
            "--regime", spec["regime"],
            "--seed", str(spec["seed"]),
            "--train-episodes", str(target_episodes),
            "--eval-every-episodes", str(eval_ep),
            "--rolling-window", str(spec.get("rolling_window", ROLLING_WINDOW)),
            "--val-repeats", str(V15_SC2BA_VAL_REPEATS),
            "--test-repeats", str(SC2BA_TEST_REPEATS),
            "--legacy-eval-episodes", str(V15_LEGACY_EVAL_GAMES),
            "--legacy-final-episodes", str(LEGACY_FINAL_EPISODES),
            "--anneal-tail-episodes", str(tail_ep),
            "--anneal-temp-start", t_start,
            "--anneal-temp-end", t_end,
            "--anneal-entropy-end-frac", e_end,
            "--val-use-test-layouts",
            "--resume-from", str(resume_ckpt),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("extended_horizon"):
            cmd += ["--extended-horizon"]
        if spec.get("stalemate_window"):
            cmd += ["--stalemate-window", str(spec["stalemate_window"])]
        if spec.get("legacy_episode_limit") is not None:
            cmd += ["--legacy-episode-limit", str(spec["legacy_episode_limit"])]
        return cmd

    raise ValueError(f"Unsupported v15 arm kind: {kind}")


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
    """Return True iff the v15 arm is neither completed nor actively claimed/running in another session."""
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        return False
    existing_status = arm_dir / "status.json"
    if existing_status.is_file():
        try:
            st_obj = json.loads(existing_status.read_text(encoding="utf-8"))
            st_state = st_obj.get("state")
            if st_state in ("blocked", "failed", "error"):
                return False
            if st_state == "running" and st_obj.get("host_id") != host_id:
                upd_raw = st_obj.get("updated_at")
                if upd_raw:
                    upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
                    if (datetime.now(timezone.utc) - upd_dt).total_seconds() < 1800:
                        return False
        except Exception:
            pass
    lock_p = arm_dir / ".claim.lock"
    if lock_p.is_file():
        try:
            st = lock_p.stat()
            if (datetime.now(timezone.utc).timestamp() - st.st_mtime) < 1800:
                return False
        except Exception:
            pass
    return True


def _try_claim_arm(arm_dir: Path, host_id: str) -> bool:
    """Atomically claim an arm directory across concurrent tmux sessions via O_CREAT|O_EXCL."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    lock_p = arm_dir / ".claim.lock"
    if lock_p.is_file():
        try:
            if (datetime.now(timezone.utc).timestamp() - lock_p.stat().st_mtime) >= 1800:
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


def _run_one_v15_arm(
    spec: dict,
    *,
    v14_root: Path,
    out_root: Path,
    host_id: str,
    direction: str,
    device: str,
    gpu_idx: Optional[int],
    wnc_url: str,
    repo_root: Path,
    qmix_on_cpu: bool = False,
    pre_claimed: bool = False,
) -> dict:
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        if pre_claimed:
            _release_claim_arm(arm_dir)
        return {"arm_key": spec["arm_key"], "status": "skipped"}

    parent_info = _v14_parent_info(v14_root, spec)
    if parent_info is None:
        if pre_claimed:
            _release_claim_arm(arm_dir)
        return {"arm_key": spec["arm_key"], "status": "waiting_v14"}

    if not pre_claimed:
        if not _is_arm_idle_unclaimed(out_root, spec, host_id):
            return {"arm_key": spec["arm_key"], "status": "skipped"}
        if not _try_claim_arm(arm_dir, host_id):
            return {"arm_key": spec["arm_key"], "status": "skipped"}

    parent_ep = int(parent_info["parent_episodes"])
    tail_ep = int(spec["anneal_tail_episodes"])
    target_ep = parent_ep + tail_ep

    arm_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / ".tmp" / spec["arm_key"].replace("/", "__")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Prefer v15's own checkpoint_latest.pt when resuming an interrupted v15 run; otherwise v14 checkpoint_final.pt
    v15_latest = arm_dir / "checkpoint_latest.pt"
    resume_ckpt = v15_latest if _is_valid_ckpt(v15_latest) else parent_info["checkpoint"]

    run_device = "cpu" if (qmix_on_cpu and spec["method"] == "pymarl-qmix") else device
    run_gpu = None if run_device == "cpu" else gpu_idx

    t0 = perf_counter()
    log_path = arm_dir / "worker.log"
    sc2_path = _detect_sc2_path(repo_root)

    try:
        max_attempts = 3
        proc = None
        tail = ""
        for attempt in range(max_attempts):
            if _is_valid_ckpt(v15_latest):
                resume_ckpt = v15_latest
            saved_ep = _read_saved_episodes(arm_dir, parent_ep)
            status_meta = {
                "batch_id": BATCH_ID,
                "parent_batch": "v14_dyim_v3",
                "arm_key": spec["arm_key"],
                "track": spec["track"],
                "scenario": spec["scenario"],
                "regime": spec["regime"],
                "method": spec["method"],
                "seed": spec["seed"],
                "host_id": host_id,
                "direction": direction,
                "gpu": run_gpu,
                "parent_episodes": parent_ep,
                "anneal_tail_episodes": tail_ep,
            }
            _write_and_report_status(
                arm_dir, spec, state="running", host_id=host_id, direction=direction,
                gpu=run_gpu, episodes=saved_ep, target_episodes=target_ep, wnc_url=wnc_url,
            )

            env = os.environ.copy()
            env["PYTHONPATH"] = str(repo_root)
            env["SC2PATH"] = sc2_path
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env["TMPDIR"] = str(tmp_dir)
            env["TEMP"] = str(tmp_dir)
            env["TMP"] = str(tmp_dir)
            env["HRL_V2_STATUS_META"] = json.dumps(status_meta, ensure_ascii=False)
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            if run_device == "cpu" or run_gpu is None:
                env["CUDA_VISIBLE_DEVICES"] = ""
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(run_gpu)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

            cmd = _build_v15_command(spec, arm_dir, resume_ckpt, target_ep, run_device)
            mode = "a" if (attempt > 0 or _is_valid_ckpt(v15_latest)) and log_path.exists() else "w"
            with log_path.open(mode, encoding="utf-8") as log_f:
                log_f.write(
                    f"\n# V15 ATTEMPT {attempt + 1}/{max_attempts} CMD: {' '.join(cmd)}\n"
                    f"# PARENT_EP={parent_ep} TAIL={tail_ep} TARGET={target_ep} DEVICE={run_device} GPU={run_gpu}\n"
                    f"# STARTED: {iso_now()}\n\n"
                )
                log_f.flush()
                proc = subprocess.run(cmd, cwd=str(repo_root), env=env, stdout=log_f, stderr=subprocess.STDOUT)

            if proc.returncode == 0 and (arm_dir / "done.json").is_file():
                break

            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
            rc = proc.returncode if proc is not None else -1
            is_oom = ("CUDA out of memory" in tail) or ("CUDA error: out of memory" in tail) or ("OutOfMemoryError" in tail) or ("MemoryError" in tail)
            is_sig = rc < 0
            is_ws = any(tok in tail for tok in (
                "Websocket timed out",
                "pysc2.lib.protocol.ConnectionError",
                "unable to parse websocket frame",
                "ConnectionResetError",
                "BrokenPipeError",
                "EOFError",
                "ProcessLookupError",
            ))
            if attempt + 1 < max_attempts and (is_oom or is_sig or is_ws):
                if (is_oom or rc == -9) and run_device != "cpu":
                    print(f"[V15 AUTO-RETRY OOM/SIG->CPU] {spec['arm_key']} rc={rc} falling back to CPU", flush=True)
                    run_device = "cpu"
                    run_gpu = None
                else:
                    print(f"[V15 AUTO-RETRY] {spec['arm_key']} rc={rc} transient signal/SC2 error; retrying in 15s", flush=True)
                sleep(15.0)
                continue
            break

        wall = round(perf_counter() - t0, 2)
        if proc is None or proc.returncode != 0 or not (arm_dir / "done.json").is_file():
            err_tail = log_path.read_text(encoding="utf-8", errors="replace")[-700:] if log_path.exists() else tail[-700:]
            err_msg = f"Exit code {proc.returncode if proc else -1}. {err_tail}"
            saved_ep_err = _read_saved_episodes(arm_dir, parent_ep)
            _write_and_report_status(
                arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
                gpu=run_gpu, episodes=saved_ep_err, target_episodes=target_ep,
                wall_seconds=wall, error=err_msg, wnc_url=wnc_url,
            )
            return {"arm_key": spec["arm_key"], "status": "blocked", "error": err_msg}

        done_data = json.loads((arm_dir / "done.json").read_text(encoding="utf-8"))
        use_bot = spec["scenario"].startswith("MM") or spec["regime"] == "fixed-bot"
        raw_wr = done_data.get("bot_win_rate") if use_bot else done_data.get("all9_win_rate")
        wr_val = round(float(raw_wr) * 100.0, 2) if raw_wr is not None else None
        raw_r100 = done_data.get("rolling100_win_rate")
        r100_val = round(float(raw_r100) * 100.0, 2) if raw_r100 is not None else None

        done_data["batch_id"] = BATCH_ID
        done_data["parent_batch"] = "v14_dyim_v3"
        done_data["parent_episodes"] = parent_ep
        done_data["anneal_tail_episodes"] = tail_ep
        done_data["host_id"] = host_id
        done_data["direction"] = direction
        done_data["gpu_index"] = run_gpu
        write_json(arm_dir / "done.json", done_data)

        _write_and_report_status(
            arm_dir, spec, state="completed", host_id=host_id, direction=direction,
            gpu=run_gpu,
            episodes=int(done_data.get("train_episodes", target_ep)),
            target_episodes=target_ep,
            env_steps=int(done_data.get("train_steps", 0)) if done_data.get("train_steps") is not None else None,
            all9_win_rate=wr_val,
            rolling100_win_rate=r100_val,
            wall_seconds=wall,
            wnc_url=wnc_url,
        )
        print(
            f"[DONE v15] {spec['arm_key']} ({parent_ep}->{target_ep} ep) | wr={wr_val}% | r100={r100_val}% | {wall}s",
            flush=True,
        )
        return {"arm_key": spec["arm_key"], "status": "completed", "wr": wr_val, "wall_seconds": wall}
    except Exception as exc:
        wall = round(perf_counter() - t0, 2)
        _write_and_report_status(
            arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
            gpu=run_gpu, episodes=parent_ep, target_episodes=target_ep,
            wall_seconds=wall, error=str(exc), wnc_url=wnc_url,
        )
        return {"arm_key": spec["arm_key"], "status": "blocked", "error": str(exc)}
    finally:
        _release_claim_arm(arm_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _load_or_init_manifest(out_root: Path, seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    mpath = out_root / "v15_queue_manifest.json"
    if mpath.is_file():
        return json.loads(mpath.read_text(encoding="utf-8"))
    manifest = build_v15_manifest(seeds=seeds)
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(mpath, manifest)
    return manifest


def cmd_init(args) -> None:
    out_root = Path(args.out_root).resolve()
    v14_root = Path(args.v14_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else V14_STAGE1_SEEDS
    manifest = build_v15_manifest(seeds=seeds)
    mpath = out_root / "v15_queue_manifest.json"
    write_json(mpath, manifest)
    ready_n = sum(1 for g in manifest["groups"] if _v14_parent_info(v14_root, g["spec"]) is not None)
    print(
        f"[INIT {BATCH_ID}] wrote {manifest['total_arms']} arms -> {mpath} "
        f"(v14 parents already ready: {ready_n}/{manifest['total_arms']})",
        flush=True,
    )


def cmd_status(args) -> None:
    out_root = Path(args.out_root).resolve()
    v14_root = Path(args.v14_root).resolve()
    manifest = _load_or_init_manifest(out_root)
    counts = {
        "total": len(manifest["groups"]),
        "v15_completed": 0,
        "v15_running": 0,
        "v15_blocked": 0,
        "ready_to_run": 0,
        "waiting_v14": 0,
    }
    by_track: Dict[str, Dict[str, int]] = {}
    for g in manifest["groups"]:
        sp = g["spec"]
        tr = sp["track"]
        bt = by_track.setdefault(tr, {"total": 0, "done": 0, "ready": 0, "wait_v14": 0})
        bt["total"] += 1
        ad = _arm_dir(out_root, sp)
        if (ad / "done.json").is_file():
            counts["v15_completed"] += 1
            bt["done"] += 1
            continue
        st_file = ad / "status.json"
        if st_file.is_file():
            try:
                st = json.loads(st_file.read_text(encoding="utf-8")).get("state")
                if st == "running":
                    counts["v15_running"] += 1
                    continue
                if st == "blocked":
                    counts["v15_blocked"] += 1
                    continue
            except Exception:
                pass
        if _v14_parent_info(v14_root, sp) is not None:
            counts["ready_to_run"] += 1
            bt["ready"] += 1
        else:
            counts["waiting_v14"] += 1
            bt["wait_v14"] += 1
    print(json.dumps({"batch_id": BATCH_ID, "counts": counts, "by_track": by_track}, ensure_ascii=False, indent=2))


def cmd_run(args) -> None:
    out_root = Path(args.out_root).resolve()
    v14_root = Path(args.v14_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = _load_or_init_manifest(out_root)
    all_specs = [g["spec"] for g in manifest["groups"]]

    wanted_tracks = {t.strip() for t in args.tracks.split(",") if t.strip()} if args.tracks else None
    wanted_seeds = {int(s.strip()) for s in args.seeds.split(",") if s.strip()} if args.seeds else None
    wanted_scens = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None
    wanted_methods = {m.strip() for m in args.methods.split(",") if m.strip()} if args.methods else None
    skip_methods = {m.strip() for m in args.skip_methods.split(",") if m.strip()} if args.skip_methods else set()

    if wanted_tracks:
        all_specs = [s for s in all_specs if s["track"] in wanted_tracks]
    if wanted_seeds:
        all_specs = [s for s in all_specs if int(s["seed"]) in wanted_seeds]
    if wanted_scens:
        all_specs = [s for s in all_specs if s["scenario"] in wanted_scens]
    if wanted_methods:
        all_specs = [s for s in all_specs if s["method"] in wanted_methods]
    if skip_methods:
        all_specs = [s for s in all_specs if s["method"] not in skip_methods]
    if args.direction == "backward":
        all_specs = list(reversed(all_specs))

    gpu_list: List[Optional[int]] = (
        [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
        if (args.gpus and args.device != "cpu")
        else ([0] if args.device == "cuda" else [None])
    )

    pending: List[dict] = []
    results: List[dict] = []
    for sp in all_specs:
        if (_arm_dir(out_root, sp) / "done.json").is_file():
            results.append({"arm_key": sp["arm_key"], "status": "skipped"})
        else:
            pending.append(sp)

    ready_init = sum(1 for sp in pending if _v14_parent_info(v14_root, sp) is not None and _is_arm_idle_unclaimed(out_root, sp, args.host_id))
    n_workers = max(1, int(args.workers))
    max_arms = max(0, int(getattr(args, "max_arms", 0)))
    wait_v14 = bool(args.wait_v14)
    auto_sched = bool(getattr(args, "auto_schedule", False))
    if auto_sched and not (out_root / POLICY_FILENAME).is_file():
        write_json(out_root / POLICY_FILENAME, {**DEFAULT_V15_POLICY, "updated_at": iso_now(), "updated_by": "v15_auto_init"})
    print(
        f"[START {BATCH_ID}] host={args.host_id} dir={args.direction} device={args.device} "
        f"gpus={gpu_list} workers={n_workers} max_arms={max_arms or 'ALL'} auto_schedule={auto_sched} "
        f"pending={len(pending)} ready_idle_now={ready_init} pre_completed={len(results)} wait_v14={wait_v14} "
        f"v14_root={v14_root} out={out_root}",
        flush=True,
    )

    cond = Condition()
    in_flight: Set[str] = set()
    in_flight_by_gpu: Dict[int, int] = {}
    in_flight_cpu_box = [0]
    dispatched_count_box = [0]
    decisions_log = out_root / "v15_scheduler_decisions.jsonl"

    def _log_decision(arm_key: str, device: str, gpu_idx: Optional[int], reason: str) -> None:
        try:
            with decisions_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "ts": iso_now(),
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
        for sp in all_specs:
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

            if auto_sched:
                policy = load_dispatch_policy(out_root)
                probe = _probe_live_host_resources()
                any_ready_parent = False
                last_wait_reason = ""
                idx = 0
                while idx < len(pending):
                    sp = pending[idx]
                    if not _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
                    if _v14_parent_info(v14_root, sp) is None:
                        idx += 1
                        continue
                    any_ready_parent = True
                    dev_pick, gpu_pick, reason = _select_auto_target(
                        sp, policy, probe, in_flight_by_gpu, in_flight_cpu_box[0]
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
                        _log_decision(sp["arm_key"], dev_pick, gpu_pick, reason)
                        print(f"[AUTO-DISPATCH v15] {sp['arm_key']} -> {dev_pick}:{gpu_pick} | {reason}", flush=True)
                        return sp, dev_pick, gpu_pick, False
                    last_wait_reason = reason
                    idx += 1
                if any_ready_parent:
                    if last_wait_reason:
                        print(f"[AUTO-WAIT v15] {last_wait_reason} (re-checking in 20s)", flush=True)
                    cond.wait(timeout=20.0)
                    continue
            else:
                static_gpu = gpu_list[worker_idx % len(gpu_list)]
                idx = 0
                while idx < len(pending):
                    sp = pending[idx]
                    if not _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
                    if _v14_parent_info(v14_root, sp) is None:
                        idx += 1
                        continue
                    if not _try_claim_arm(_arm_dir(out_root, sp), args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
                    pending.pop(idx)
                    in_flight.add(sp["arm_key"])
                    dispatched_count_box[0] += 1
                    _log_decision(sp["arm_key"], args.device, static_gpu, f"manual({args.host_id})")
                    return sp, args.device, static_gpu, False

            if not wait_v14:
                return None, args.device, None, True

            still_running_v14 = any(_v14_parent_still_pending(v14_root, sp) for sp in pending)
            if still_running_v14 or in_flight:
                cond.wait(timeout=30.0)
                continue
            return None, args.device, None, True

    def _worker_loop(worker_idx: int) -> None:
        while True:
            with cond:
                spec, picked_device, picked_gpu, should_exit = _pop_next_ready(worker_idx)
            if should_exit or spec is None:
                return
            eff_qmix_cpu = False if auto_sched else bool(args.qmix_on_cpu)
            res = _run_one_v15_arm(
                spec,
                v14_root=v14_root,
                out_root=out_root,
                host_id=args.host_id,
                direction=args.direction,
                device=picked_device,
                gpu_idx=picked_gpu,
                wnc_url=args.wnc_url,
                repo_root=repo_root,
                qmix_on_cpu=eff_qmix_cpu,
                pre_claimed=True,
            )
            with cond:
                in_flight.discard(spec["arm_key"])
                if auto_sched:
                    if picked_device == "cuda" and picked_gpu is not None:
                        in_flight_by_gpu[picked_gpu] = max(0, in_flight_by_gpu.get(picked_gpu, 1) - 1)
                    else:
                        in_flight_cpu_box[0] = max(0, in_flight_cpu_box[0] - 1)
                if res["status"] == "waiting_v14":
                    pending.append(spec)
                else:
                    results.append(res)
                cond.notify_all()

    threads = [
        Thread(target=_worker_loop, args=(i,), name=f"v15-worker-{i}", daemon=False)
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    completed = sum(1 for r in results if r["status"] in ("completed", "skipped"))
    blocked = sum(1 for r in results if r["status"] == "blocked")
    write_json(out_root / "v15_run_summary.json", {
        "batch_id": BATCH_ID,
        "parent_batch": "v14_dyim_v3",
        "host_id": args.host_id,
        "direction": args.direction,
        "workers": n_workers,
        "gpus": gpu_list,
        "updated_at": iso_now(),
        "completed_or_skipped": completed,
        "blocked": blocked,
        "remaining_waiting_v14": len(pending),
        "total_processed": len(results),
    })
    print(
        f"[FINISH {BATCH_ID}] completed_or_skipped={completed} blocked={blocked} waiting_v14={len(pending)}",
        flush=True,
    )


def cmd_repair_blocked(args) -> None:
    out_root = Path(args.out_root).resolve()
    v14_root = Path(args.v14_root).resolve()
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

        p_info = _v14_parent_info(v14_root, sp)
        parent_ep = int(p_info["parent_episodes"]) if p_info else int(sp.get("train_episodes", 0)) - int(sp["anneal_tail_episodes"])
        target_ep = parent_ep + int(sp["anneal_tail_episodes"])
        latest_ckpt = ad / "checkpoint_latest.pt"
        has_valid_ckpt = _is_valid_ckpt(latest_ckpt)
        saved_ep = _read_saved_episodes(ad, parent_ep) if has_valid_ckpt else parent_ep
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
                target_episodes=target_ep,
                error="",
                wnc_url=args.wnc_url,
            )
        repaired.append({
            "arm_key": sp["arm_key"],
            "category": cat,
            "has_valid_checkpoint": has_valid_ckpt,
            "resume_episodes": saved_ep,
            "target_episodes": target_ep,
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
    p = argparse.ArgumentParser(description="Ready-first distributed queue runner for v15_anneal_eval.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize deterministic 597-arm v15 manifest")
    p_init.add_argument("--v14-root", type=Path, default=DEFAULT_V14_ROOT)
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V15_ROOT)
    p_init.add_argument("--seeds", default="", help="Optional comma-separated seeds (default 101,202,303)")

    p_stat = sub.add_parser("status", help="Inspect v15 readiness and progress breakdown")
    p_stat.add_argument("--v14-root", type=Path, default=DEFAULT_V14_ROOT)
    p_stat.add_argument("--out-root", type=Path, default=DEFAULT_V15_ROOT)

    p_rep = sub.add_parser("repair-blocked", help="Inspect or reset blocked/stale v15 arms back to queued")
    p_rep.add_argument("--v14-root", type=Path, default=DEFAULT_V14_ROOT)
    p_rep.add_argument("--out-root", type=Path, default=DEFAULT_V15_ROOT)
    p_rep.add_argument("--apply", action="store_true")
    p_rep.add_argument("--stale-seconds", type=float, default=3600.0)
    p_rep.add_argument("--wnc-url", default="")

    p_run = sub.add_parser("run", help="Run ready v15 continuation arms (strictly read-only on v14)")
    p_run.add_argument("--v14-root", type=Path, default=DEFAULT_V14_ROOT)
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V15_ROOT)
    p_run.add_argument("--workers", type=int, default=10)
    p_run.add_argument("--max-arms", type=int, default=0, help="Run at most N idle ready arms then exit (0 = unlimited)")
    p_run.add_argument("--direction", choices=["forward", "backward"], default="forward")
    p_run.add_argument("--host-id", default="gpu-server-v15")
    p_run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    p_run.add_argument("--gpus", default="4")
    p_run.add_argument("--tracks", default="")
    p_run.add_argument("--seeds", default="")
    p_run.add_argument("--scenarios", default="")
    p_run.add_argument("--methods", default="")
    p_run.add_argument("--skip-methods", default="")
    p_run.add_argument("--qmix-on-cpu", action="store_true", help="Route pymarl-qmix arms to CPU to guarantee zero VRAM spikes")
    p_run.add_argument("--auto-schedule", action="store_true", help="Live deterministic GPU/CPU auto-placement driven by hot-reloaded v15_dispatch_policy.json")
    p_run.add_argument("--wait-v14", action="store_true", help="Poll every 30s for remaining v14 arms to finish")
    p_run.add_argument("--wnc-url", default="")

    p_pol = sub.add_parser("policy-init", help="Write default v15_dispatch_policy.json if missing")
    p_pol.add_argument("--out-root", type=Path, default=DEFAULT_V15_ROOT)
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
    elif args.cmd == "policy-init":
        out_root = Path(args.out_root).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        p = out_root / POLICY_FILENAME
        if not p.is_file():
            write_json(p, {**DEFAULT_V15_POLICY, "updated_at": iso_now(), "updated_by": "cli-init"})
        print(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
