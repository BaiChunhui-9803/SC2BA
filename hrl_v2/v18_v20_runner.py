"""Unified manifest-driven distributed runner for v18 / v19 / v20 mechanistic batches.

Reads ``<out-root>/manifest.json`` (arms: [{key, config, reference?, resume_sha256?}]),
resolves cross-OS paths cleanly, enforces atomic ``.claim.lock`` claiming and ``done.json``
idempotency, emits live ``status.json`` via ``HRL_V2_STATUS_META``, and executes each arm
via ``hrl_v2.trainer.DyIMCHRLTrainer`` in an isolated subprocess.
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
from typing import List, Optional

from bch.records import write_json

from .config import DEFAULT_LEGACY_MAP_ROOT, DEFAULT_SC2BA_PLAN, HRLv2Config
from .v14_distributed import _detect_sc2_path, iso_now

REPO_ROOT = Path(__file__).resolve().parent.parent


def _arm_dir(out_root: Path, arm_key: str) -> Path:
    parts = [p for p in arm_key.split("/") if p]
    return out_root.joinpath("arms", *parts)


def _is_idle_unclaimed(arm_dir: Path, host_id: str) -> bool:
    if (arm_dir / "done.json").is_file():
        return False
    st_p = arm_dir / "status.json"
    if st_p.is_file():
        try:
            st = json.loads(st_p.read_text(encoding="utf-8"))
            if st.get("state") == "running":
                upd = st.get("updated_at")
                age = (
                    (datetime.now(timezone.utc) - datetime.fromisoformat(str(upd).replace("Z", "+00:00"))).total_seconds()
                    if upd else (datetime.now(timezone.utc).timestamp() - st_p.stat().st_mtime)
                )
                if age < 900.0:
                    return False
        except Exception:
            pass
    lk_p = arm_dir / ".claim.lock"
    if lk_p.is_file():
        try:
            age = datetime.now(timezone.utc).timestamp() - lk_p.stat().st_mtime
            if age < 900.0:
                raw = json.loads(lk_p.read_text(encoding="utf-8"))
                if raw.get("host_id") != host_id:
                    return False
        except Exception:
            pass
    return True


def _try_claim(arm_dir: Path, host_id: str) -> bool:
    arm_dir.mkdir(parents=True, exist_ok=True)
    lk_p = arm_dir / ".claim.lock"
    if lk_p.is_file():
        try:
            if (datetime.now(timezone.utc).timestamp() - lk_p.stat().st_mtime) > 900.0:
                lk_p.unlink(missing_ok=True)
        except Exception:
            pass
    try:
        fd = os.open(str(lk_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, json.dumps({"host_id": host_id, "pid": os.getpid(), "ts": iso_now()}).encode("utf-8"))
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False


def _release_claim(arm_dir: Path) -> None:
    try:
        (arm_dir / ".claim.lock").unlink(missing_ok=True)
    except Exception:
        pass


def _run_one_config(cfg_json_path: Path, out_dir: Path) -> None:
    raw = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    cfg = HRLv2Config.from_dict(raw)
    if not Path(cfg.plan_path).exists():
        cfg.plan_path = str(DEFAULT_SC2BA_PLAN)
    if not Path(cfg.legacy_map_root).exists():
        cfg.legacy_map_root = str(DEFAULT_LEGACY_MAP_ROOT)
    from .run_experiment import run_single

    run_single(cfg, out_dir)


def _exec_arm(
    *,
    batch_id: str,
    out_root: Path,
    arm: dict,
    device: str,
    gpu_index: Optional[int],
    host_id: str,
    direction: str,
) -> None:
    arm_key = str(arm["key"])
    arm_dir = _arm_dir(out_root, arm_key)
    arm_dir.mkdir(parents=True, exist_ok=True)
    if (arm_dir / "done.json").is_file():
        return

    cfg = dict(arm.get("config") or {})
    cfg["device"] = "cuda" if (device == "cuda" and gpu_index is not None) else ("cpu" if device == "cpu" else device)
    if not Path(str(cfg.get("plan_path", ""))).exists():
        cfg["plan_path"] = str(DEFAULT_SC2BA_PLAN)
    if not Path(str(cfg.get("legacy_map_root", ""))).exists():
        cfg["legacy_map_root"] = str(DEFAULT_LEGACY_MAP_ROOT)

    # Resolve parent continuation checkpoint for v20_gentle_anneal (or latest resume)
    latest_ckpt = arm_dir / "checkpoint_latest.pt"
    if latest_ckpt.is_file() and latest_ckpt.stat().st_size > 10240:
        cfg["resume_from"] = str(latest_ckpt)
    elif arm.get("resume_sha256") and arm.get("reference"):
        ref_candidates = [
            out_root / "_inputs" / str(arm["reference"]) / "checkpoint_final.pt",
            out_root.parent / str(arm["reference"]) / "checkpoint_final.pt",
        ]
        ref_ckpt = next((p for p in ref_candidates if p.is_file()), ref_candidates[-1])
        if ref_ckpt.is_file():
            cfg["resume_from"] = str(ref_ckpt)
        else:
            write_json(arm_dir / "status.json", {
                "batch_id": batch_id,
                "arm_key": arm_key,
                "state": "blocked",
                "host_id": host_id,
                "direction": direction,
                "gpu": gpu_index,
                "steps": 0,
                "target_steps": int(cfg.get("train_episodes") or cfg.get("train_steps") or 15000),
                "error": f"Missing reference checkpoint: {ref_ckpt}",
                "updated_at": iso_now(),
            })
            return

    cfg_path = arm_dir / "_launch_config.json"
    write_json(cfg_path, cfg)

    parts = arm_key.split("/")
    status_meta = {
        "batch_id": batch_id,
        "arm_key": arm_key,
        "host_id": host_id,
        "direction": direction,
        "gpu": gpu_index,
        "scenario": parts[0] if len(parts) > 0 else "",
        "regime": parts[1] if len(parts) > 1 else "",
        "method": parts[2] if len(parts) > 2 else "",
    }
    target_ep = int(cfg.get("train_episodes") or cfg.get("train_steps") or 15000)
    write_json(arm_dir / "status.json", {
        **status_meta,
        "state": "running",
        "steps": 0,
        "target_steps": target_ep,
        "updated_at": iso_now(),
    })

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["HRL_V2_STATUS_META"] = json.dumps(status_meta, ensure_ascii=False)
    sc2_p = _detect_sc2_path(REPO_ROOT)
    if sc2_p and Path(sc2_p).is_dir():
        env["SC2PATH"] = sc2_p
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))

    safe_arm_tag = arm_key.replace("/", "_").replace(":", "_")
    arm_tmp = Path(env.get("TMPDIR") or str(out_root / ".tmp")) / safe_arm_tag
    arm_tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(arm_tmp)
    env["TEMP"] = str(arm_tmp)
    env["TMP"] = str(arm_tmp)

    cmd = [
        sys.executable,
        "-m",
        "hrl_v2.v18_v20_runner",
        "exec-one",
        "--config-json",
        str(cfg_path),
        "--out-dir",
        str(arm_dir),
    ]
    t0 = perf_counter()
    log_path = arm_dir / "runner_stdout.log"
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    finally:
        shutil.rmtree(arm_tmp, ignore_errors=True)
    wall_s = round(perf_counter() - t0, 2)

    if proc.returncode == 0 and (arm_dir / "done.json").is_file():
        write_json(arm_dir / "status.json", {
            **status_meta,
            "state": "completed",
            "steps": target_ep,
            "target_steps": target_ep,
            "wall_seconds": wall_s,
            "updated_at": iso_now(),
        })
        print(f"[DONE {batch_id} {arm_key}] in {wall_s}s", flush=True)
    else:
        tail = ""
        try:
            tail = " | ".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-4:])[:320]
        except Exception:
            pass
        write_json(arm_dir / "status.json", {
            **status_meta,
            "state": "blocked",
            "steps": 0,
            "target_steps": target_ep,
            "wall_seconds": wall_s,
            "error": f"rc={proc.returncode}: {tail}",
            "updated_at": iso_now(),
        })
        print(f"[FAIL {batch_id} {arm_key}] rc={proc.returncode}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Run manifest-driven v18/v19/v20 batch.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_one = sub.add_parser("exec-one")
    p_one.add_argument("--config-json", type=Path, required=True)
    p_one.add_argument("--out-dir", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--out-root", type=Path, required=True)
    p_run.add_argument("--direction", choices=("forward", "backward"), default="forward")
    p_run.add_argument("--workers", type=int, default=2)
    p_run.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_run.add_argument("--gpus", default="")
    p_run.add_argument("--host-id", default="local-win")
    p_run.add_argument("--max-arms", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "exec-one":
        _run_one_config(args.config_json.resolve(), args.out_dir.resolve())
        return

    out_root = args.out_root.resolve()
    mpath = out_root / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    batch_id = str(manifest.get("batch") or out_root.name)
    arms: List[dict] = list(manifest.get("arms") or [])
    if args.direction == "backward":
        arms = list(reversed(arms))

    gpu_list: List[Optional[int]] = (
        [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
        if (args.gpus and args.device != "cpu")
        else ([0] if args.device == "cuda" else [None])
    )
    pending = [a for a in arms if not (_arm_dir(out_root, a["key"]) / "done.json").is_file()]
    print(
        f"[START {batch_id}] host={args.host_id} dir={args.direction} dev={args.device} "
        f"gpus={gpu_list} workers={args.workers} pending={len(pending)}/{len(arms)}",
        flush=True,
    )

    cond = Condition()
    dispatched = [0]
    max_arms = max(0, int(args.max_arms))

    def _pop() -> Optional[dict]:
        with cond:
            while pending:
                if max_arms > 0 and dispatched[0] >= max_arms:
                    return None
                a = pending.pop(0)
                ad = _arm_dir(out_root, a["key"])
                if not _is_idle_unclaimed(ad, args.host_id):
                    continue
                if not _try_claim(ad, args.host_id):
                    continue
                dispatched[0] += 1
                return a
            return None

    def _worker(widx: int) -> None:
        gpu_idx = gpu_list[widx % len(gpu_list)] if gpu_list else None
        while True:
            arm = _pop()
            if arm is None:
                return
            ad = _arm_dir(out_root, arm["key"])
            try:
                _exec_arm(
                    batch_id=batch_id,
                    out_root=out_root,
                    arm=arm,
                    device=args.device,
                    gpu_index=gpu_idx,
                    host_id=args.host_id,
                    direction=args.direction,
                )
            finally:
                _release_claim(ad)
            sleep(0.5)

    threads = [Thread(target=_worker, args=(i,), daemon=True) for i in range(max(1, int(args.workers)))]
    for idx, t in enumerate(threads):
        if idx > 0:
            sleep(2.5)
        t.start()
    for t in threads:
        t.join()
    print(f"[FINISH {batch_id}] host={args.host_id} dispatched={dispatched[0]}", flush=True)


if __name__ == "__main__":
    main()
