"""Distributed multi-worker & auto-scheduled queue runner for Batch v16_pymarl_baselines.

Built directly on top of the unified v14 + v15 matched evaluation protocol:
  - Expands baseline comparisons across 4 canonical PyMARL multi-agent RL algorithms:
      1. pymarl-vdn   (VDN: RNNAgent + VDNMixer additive value decomposition, Double-Q)
      2. pymarl-iql   (IQL: Independent RNNAgent Double-Q without value mixing)
      3. pymarl-qtran (QTRAN: RNNAgent + QTranBase joint action-value factorization)
      4. pymarl-coma  (COMA: Counterfactual multi-agent policy gradient + centralized TD(lambda) critic)
  - Covers all 19 scenarios (MM-6 fixed-bot + SC2BA-13 pool-all9 & fixed-bot) x 3 seeds (101, 202, 303)
    = 32 scenario-regimes x 3 seeds x 4 algorithms = 384 arms:
      * v16-Core        (132 arms): 5 Core SC2BA (pool-all9 + fixed-bot) + MM8m (fixed-bot)
      * v16-Ext-Legacy5 (60 arms):  MM4, MM4dist, MM4distm, MM4m, MM8 (fixed-bot)
      * v16-Ext-SC2BA8  (192 arms): 5z_vs_3s, 3z_vs_3s, 8m, 5m_vs_6m, 10m_vs_11m, 3s5z_vs_3s6z, 25m, MMM2
  - Single-pass v14 + v15 unified training & evaluation:
      * Trains through exact v14 base_episodes, automatically saving checkpoint_v14_base.pt +
        full 108/100-game frozen evaluation in report_v14_milestone.json at base_episodes.
      * Continues seamlessly through v15 anneal_tail_episodes (+2k for 4k maps, +4k for >=5k maps)
        with cosine exploration annealing + 500-episode periodic frozen eval (frozen_eval_500.jsonl)
        + final 108/100-game frozen evaluation (report.json + done.json).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

from bch.records import write_json

from .v14_distributed import (
    LEGACY_CORE1,
    LEGACY_EPISODE_LIMIT,
    LEGACY_EXT5,
    LEGACY_FINAL_EPISODES,
    ROLLING_WINDOW,
    SC2BA_CORE5,
    SC2BA_EXT8,
    SC2BA_TEST_REPEATS,
    STALEMATE_WINDOW,
    V14_STAGE1_SEEDS,
    _detect_sc2_path,
    _episode_budget_for,
    iso_now,
    post_wnc_report,
)
from .v15_distributed import (
    DEFAULT_V15_POLICY,
    SHORT_4K_SCENARIOS,
    V15_ANNEAL_ENTROPY_END_FRAC,
    V15_ANNEAL_TEMP_END,
    V15_ANNEAL_TEMP_START,
    V15_EVAL_EVERY_EPISODES,
    V15_LEGACY_EVAL_GAMES,
    V15_SC2BA_VAL_REPEATS,
    _probe_live_host_resources,
    _select_auto_target,
)

BATCH_ID = "v16_pymarl_baselines"
DEFAULT_V16_ROOT = Path(__file__).resolve().parent / "runs" / BATCH_ID
POLICY_FILENAME = "v16_dispatch_policy.json"

V16_ALGOS: Tuple[Tuple[str, str], ...] = (
    ("vdn", "pymarl-vdn"),
    ("iql", "pymarl-iql"),
    ("qtran", "pymarl-qtran"),
    ("coma", "pymarl-coma"),
)
V16_METHODS: Tuple[str, ...] = tuple(m for _, m in V16_ALGOS)

V16_TRACK_PRIORITY: Tuple[str, ...] = (
    "v16-Core",
    "v16-Ext-Legacy5",
    "v16-Ext-SC2BA8",
)


def _tail_episodes_for(scenario: str) -> int:
    return 2000 if scenario in SHORT_4K_SCENARIOS else 4000


def _make_v16_spec(
    *,
    track: str,
    scenario: str,
    regime: str,
    algo: str,
    method: str,
    seed: int,
) -> dict:
    base_ep, _ = _episode_budget_for(scenario)
    tail_ep = _tail_episodes_for(scenario)
    total_ep = base_ep + tail_ep
    arm_key = f"{scenario}/{regime}/{method}/seed_{int(seed)}"
    spec = {
        "arm_key": arm_key,
        "track": track,
        "scenario": scenario,
        "regime": regime,
        "method": method,
        "algo": algo,
        "seed": int(seed),
        "kind": "baseline",
        "base_train_episodes": base_ep,
        "anneal_tail_episodes": tail_ep,
        "train_episodes": total_ep,
        "train_steps": total_ep,
        "eval_every_episodes": V15_EVAL_EVERY_EPISODES,
        "anneal_temp_start": V15_ANNEAL_TEMP_START,
        "anneal_temp_end": V15_ANNEAL_TEMP_END,
        "anneal_entropy_end_frac": V15_ANNEAL_ENTROPY_END_FRAC,
        "val_use_test_layouts": True,
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "rolling_window": ROLLING_WINDOW,
    }
    if scenario.startswith("MM"):
        spec["legacy_episode_limit"] = LEGACY_EPISODE_LIMIT
    return spec


def build_v16_manifest(seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    """Build deterministic seed-major 384-arm manifest for v16_pymarl_baselines."""
    raw_specs: List[dict] = []
    for seed in seeds:
        # 1. Core 6 scenarios (5 SC2BA x 2 regimes + MM8m fixed-bot = 11 pairs x 4 algos = 44 per seed)
        for sc in SC2BA_CORE5:
            for regime in ("pool-all9", "fixed-bot"):
                for algo, method in V16_ALGOS:
                    raw_specs.append(_make_v16_spec(
                        track="v16-Core", scenario=sc, regime=regime, algo=algo, method=method, seed=seed
                    ))
        for sc in LEGACY_CORE1:
            for algo, method in V16_ALGOS:
                raw_specs.append(_make_v16_spec(
                    track="v16-Core", scenario=sc, regime="fixed-bot", algo=algo, method=method, seed=seed
                ))

        # 2. Fast Legacy MM-5 scenarios (5 x fixed-bot x 4 algos = 20 per seed)
        for sc in LEGACY_EXT5:
            for algo, method in V16_ALGOS:
                raw_specs.append(_make_v16_spec(
                    track="v16-Ext-Legacy5", scenario=sc, regime="fixed-bot", algo=algo, method=method, seed=seed
                ))

        # 3. Remaining 8 SC2BA scenarios (8 x 2 regimes x 4 algos = 64 per seed)
        for sc in SC2BA_EXT8:
            for regime in ("pool-all9", "fixed-bot"):
                for algo, method in V16_ALGOS:
                    raw_specs.append(_make_v16_spec(
                        track="v16-Ext-SC2BA8", scenario=sc, regime=regime, algo=algo, method=method, seed=seed
                    ))

    groups: List[dict] = []
    for idx, sp in enumerate(raw_specs):
        sp["index"] = idx
        groups.append({
            "index": idx,
            "group_id": f"{sp['track']}/{sp['arm_key']}",
            "track": sp["track"],
            "scenario": sp["scenario"],
            "regime": sp["regime"],
            "seed": sp["seed"],
            "methods": [sp["method"]],
            "train_steps": sp["train_episodes"],
            "train_episodes": sp["train_episodes"],
            "base_train_episodes": sp["base_train_episodes"],
            "anneal_tail_episodes": sp["anneal_tail_episodes"],
            "eval_every_episodes": sp["eval_every_episodes"],
            "spec": sp,
        })

    return {
        "format": "hrl-v2-v16-manifest-v1",
        "batch_id": BATCH_ID,
        "created_at": iso_now(),
        "budget_unit": "episodes",
        "seeds": list(seeds),
        "methods": list(V16_METHODS),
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


def load_dispatch_policy(out_root: Path) -> dict:
    merged = dict(DEFAULT_V15_POLICY)
    for cand in (out_root / POLICY_FILENAME, out_root.parent / "v15_anneal_eval" / "v15_dispatch_policy.json"):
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
    for fn, key in (("train_log.jsonl", "episodes"), ("frozen_eval_500.jsonl", "checkpoint_episodes")):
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
        "base_train_episodes": int(spec["base_train_episodes"]),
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


def _build_v16_command(
    spec: dict,
    arm_dir: Path,
    resume_ckpt: Optional[Path],
    device: str,
) -> List[str]:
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
        "--anneal-tail-episodes", str(spec["anneal_tail_episodes"]),
        "--anneal-temp-start", str(spec.get("anneal_temp_start", V15_ANNEAL_TEMP_START)),
        "--anneal-temp-end", str(spec.get("anneal_temp_end", V15_ANNEAL_TEMP_END)),
        "--anneal-entropy-end-frac", str(spec.get("anneal_entropy_end_frac", V15_ANNEAL_ENTROPY_END_FRAC)),
        "--base-milestone-episodes", str(spec["base_train_episodes"]),
        "--val-use-test-layouts",
        "--device", device,
        "--out-dir", str(arm_dir),
    ]
    if resume_ckpt is not None:
        cmd += ["--resume-from", str(resume_ckpt)]
    if spec.get("extended_horizon"):
        cmd += ["--extended-horizon"]
    if spec.get("stalemate_window"):
        cmd += ["--stalemate-window", str(spec["stalemate_window"])]
    if spec.get("legacy_episode_limit") is not None:
        cmd += ["--legacy-episode-limit", str(spec["legacy_episode_limit"])]
    return cmd


def _run_one_v16_arm(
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
    arm_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / ".tmp" / spec["arm_key"].replace("/", "__")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = arm_dir / "checkpoint_latest.pt"
    resume_ckpt = latest_ckpt if _is_valid_ckpt(latest_ckpt) else None
    run_device = device
    run_gpu = None if run_device == "cpu" else gpu_idx

    t0 = perf_counter()
    log_path = arm_dir / "worker.log"
    sc2_path = _detect_sc2_path(repo_root)

    try:
        max_attempts = 3
        proc = None
        tail = ""
        for attempt in range(max_attempts):
            if _is_valid_ckpt(latest_ckpt):
                resume_ckpt = latest_ckpt
            saved_ep = _read_saved_episodes(arm_dir, 0) if resume_ckpt is not None else 0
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
                "base_train_episodes": int(spec["base_train_episodes"]),
                "anneal_tail_episodes": int(spec["anneal_tail_episodes"]),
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

            cmd = _build_v16_command(spec, arm_dir, resume_ckpt, run_device)
            mode = "a" if (attempt > 0 or resume_ckpt is not None) and log_path.exists() else "w"
            with log_path.open(mode, encoding="utf-8") as log_f:
                log_f.write(
                    f"\n# V16 ATTEMPT {attempt + 1}/{max_attempts} CMD: {' '.join(cmd)}\n"
                    f"# BASE={spec['base_train_episodes']} TAIL={spec['anneal_tail_episodes']} TARGET={target_ep} DEVICE={run_device} GPU={run_gpu}\n"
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
                    print(f"[V16 AUTO-RETRY OOM/SIG->CPU] {spec['arm_key']} rc={rc} falling back to CPU", flush=True)
                    run_device = "cpu"
                    run_gpu = None
                else:
                    print(f"[V16 AUTO-RETRY] {spec['arm_key']} rc={rc} transient signal/SC2 error; retrying in 15s", flush=True)
                sleep(15.0)
                continue
            break

        wall = round(perf_counter() - t0, 2)
        if proc is None or proc.returncode != 0 or not (arm_dir / "done.json").is_file():
            err_tail = log_path.read_text(encoding="utf-8", errors="replace")[-700:] if log_path.exists() else tail[-700:]
            err_msg = f"Exit code {proc.returncode if proc else -1}. {err_tail}"
            saved_ep_err = _read_saved_episodes(arm_dir, 0)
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
        done_data["base_train_episodes"] = int(spec["base_train_episodes"])
        done_data["anneal_tail_episodes"] = int(spec["anneal_tail_episodes"])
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
            f"[DONE v16] {spec['arm_key']} ({target_ep} ep) | wr={wr_val}% | r100={r100_val}% | {wall}s",
            flush=True,
        )
        return {"arm_key": spec["arm_key"], "status": "completed", "wr": wr_val, "wall_seconds": wall}
    except Exception as exc:
        wall = round(perf_counter() - t0, 2)
        _write_and_report_status(
            arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
            gpu=run_gpu, episodes=0, target_episodes=target_ep,
            wall_seconds=wall, error=str(exc), wnc_url=wnc_url,
        )
        return {"arm_key": spec["arm_key"], "status": "blocked", "error": str(exc)}
    finally:
        _release_claim_arm(arm_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _load_or_init_manifest(out_root: Path, seeds: Sequence[int] = V14_STAGE1_SEEDS) -> dict:
    mpath = out_root / "v16_queue_manifest.json"
    if mpath.is_file():
        return json.loads(mpath.read_text(encoding="utf-8"))
    manifest = build_v16_manifest(seeds=seeds)
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(mpath, manifest)
    return manifest


def cmd_init(args) -> None:
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else V14_STAGE1_SEEDS
    manifest = build_v16_manifest(seeds=seeds)
    mpath = out_root / "v16_queue_manifest.json"
    write_json(mpath, manifest)
    print(f"[INIT {BATCH_ID}] wrote {manifest['total_arms']} arms -> {mpath}", flush=True)


def cmd_status(args) -> None:
    out_root = Path(args.out_root).resolve()
    manifest = _load_or_init_manifest(out_root)
    counts = {
        "total": len(manifest["groups"]),
        "completed": 0,
        "running": 0,
        "blocked": 0,
        "ready_to_run": 0,
    }
    by_track: Dict[str, Dict[str, int]] = {}
    for g in manifest["groups"]:
        sp = g["spec"]
        tr = sp["track"]
        bt = by_track.setdefault(tr, {"total": 0, "done": 0, "running": 0, "ready": 0})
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
        counts["ready_to_run"] += 1
        bt["ready"] += 1
    print(json.dumps({"batch_id": BATCH_ID, "counts": counts, "by_track": by_track}, ensure_ascii=False, indent=2))


def cmd_run(args) -> None:
    out_root = Path(args.out_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = _load_or_init_manifest(out_root)
    all_specs = [g["spec"] for g in manifest["groups"]]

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

    ready_init = sum(1 for sp in pending if _is_arm_idle_unclaimed(out_root, sp, args.host_id))
    n_workers = max(1, int(args.workers))
    max_arms = max(0, int(getattr(args, "max_arms", 0)))
    auto_sched = bool(getattr(args, "auto_schedule", False))
    if auto_sched and not (out_root / POLICY_FILENAME).is_file():
        write_json(out_root / POLICY_FILENAME, {**DEFAULT_V15_POLICY, "updated_at": iso_now(), "updated_by": "v16_auto_init"})

    print(
        f"[START {BATCH_ID}] host={args.host_id} dir={args.direction} device={args.device} "
        f"gpus={gpu_list} workers={n_workers} max_arms={max_arms or 'ALL'} auto_schedule={auto_sched} "
        f"pending={len(pending)} ready_idle_now={ready_init} pre_completed={len(results)} out={out_root}",
        flush=True,
    )

    cond = Condition()
    in_flight: Set[str] = set()
    in_flight_by_gpu: Dict[int, int] = {}
    in_flight_cpu_box = [0]
    dispatched_count_box = [0]
    decisions_log = out_root / "v16_scheduler_decisions.jsonl"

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
                # For value-based small RNN baselines on auto-schedule, treat qmix_on_cpu only if no eligible GPU or explicit cpu_only
                eff_policy = dict(policy)
                eff_policy["qmix_on_cpu"] = False
                last_wait_reason = ""
                idx = 0
                while idx < len(pending):
                    sp = pending[idx]
                    if not _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                        pending.pop(idx)
                        results.append({"arm_key": sp["arm_key"], "status": "skipped"})
                        continue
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
                        _log_decision(sp["arm_key"], dev_pick, gpu_pick, reason)
                        print(f"[AUTO-DISPATCH v16] {sp['arm_key']} -> {dev_pick}:{gpu_pick} | {reason}", flush=True)
                        return sp, dev_pick, gpu_pick, False
                    last_wait_reason = reason
                    idx += 1
                if pending:
                    if last_wait_reason:
                        print(f"[AUTO-WAIT v16] {last_wait_reason} (re-checking in 20s)", flush=True)
                    cond.wait(timeout=20.0)
                    continue
                return None, args.device, None, True
            else:
                static_gpu = gpu_list[worker_idx % len(gpu_list)]
                idx = 0
                while idx < len(pending):
                    sp = pending[idx]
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
                    _log_decision(sp["arm_key"], args.device, static_gpu, f"manual({args.host_id})")
                    return sp, args.device, static_gpu, False
                return None, args.device, None, True

    def _worker_loop(worker_idx: int) -> None:
        if worker_idx > 0:
            sleep(min(24.0, worker_idx * 0.35))
        while True:
            with cond:
                spec, picked_device, picked_gpu, should_exit = _pop_next_ready(worker_idx)
            if should_exit or spec is None:
                return
            res = _run_one_v16_arm(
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
        Thread(target=_worker_loop, args=(i,), name=f"v16-worker-{i}", daemon=False)
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    completed = sum(1 for r in results if r["status"] in ("completed", "skipped"))
    blocked = sum(1 for r in results if r["status"] == "blocked")
    write_json(out_root / "v16_run_summary.json", {
        "batch_id": BATCH_ID,
        "host_id": args.host_id,
        "direction": args.direction,
        "workers": n_workers,
        "gpus": gpu_list,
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
    p = argparse.ArgumentParser(description="Distributed queue runner for v16_pymarl_baselines (VDN/IQL/QTRAN/COMA).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize deterministic 384-arm v16 manifest")
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V16_ROOT)
    p_init.add_argument("--seeds", default="")

    p_stat = sub.add_parser("status", help="Inspect v16 progress breakdown")
    p_stat.add_argument("--out-root", type=Path, default=DEFAULT_V16_ROOT)

    p_rep = sub.add_parser("repair-blocked", help="Inspect or reset blocked/stale v16 arms back to queued")
    p_rep.add_argument("--out-root", type=Path, default=DEFAULT_V16_ROOT)
    p_rep.add_argument("--apply", action="store_true", help="Reset blocked/stale arms to queued and clear stale locks")
    p_rep.add_argument("--stale-seconds", type=float, default=3600.0)
    p_rep.add_argument("--wnc-url", default="")

    p_run = sub.add_parser("run", help="Run v16 PyMARL baseline arms")
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V16_ROOT)
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--max-arms", type=int, default=0)
    p_run.add_argument("--direction", choices=["forward", "backward"], default="forward")
    p_run.add_argument("--host-id", default="gpu-server-v16")
    p_run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    p_run.add_argument("--gpus", default="4")
    p_run.add_argument("--tracks", default="")
    p_run.add_argument("--seeds", default="")
    p_run.add_argument("--scenarios", default="")
    p_run.add_argument("--methods", default="")
    p_run.add_argument("--auto-schedule", action="store_true")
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
