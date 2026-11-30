"""Distributed multi-worker queue runner for Batch v12_dyim_v2 (CPU/GPU/Windows).

Orchestrates the full DyIM-CHRL Route-B Stage 2 comparison & PK suite (20 arms across 4 tracks):
  - v12-A: Legacy MM8 limit=312 alignment re-test (1 arm)
  - v12-B: DyIM-CHRL long-budget continuation (40k->160k/120k) + smooth curriculum warmup (5 arms)
  - v12-C: Matched-protocol PyMARL QMIX & on-policy R-MAPPO baselines (12 arms)
  - v12-D: Native SC2BA dual-Agent reciprocal Red/Blue PK round-robins (2 arenas, auto-gated on B & C)

Writes White Night City four-color status.json / done.json files atomically under:
    <out-root>/arms/<scenario>/<regime>/<method>/seed_<seed>/
and optionally reports live updates via HTTP to /studio/experiment-console.json.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import perf_counter
from typing import Dict, List, Optional, Sequence
import urllib.request

from bch.records import write_json

DEFAULT_V12_ROOT = Path(__file__).resolve().parent / "runs" / "v12_dyim_v2"
DEFAULT_MVP_ROOT = Path(__file__).resolve().parent / "runs" / "mvp_2plus2_steps40000_seed101"


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_v12_manifest() -> dict:
    """Deterministic 20-arm Stage 2 manifest matching White Night City v12_dyim_v2 console."""
    arms = [
        # Track v12-A: Legacy MM8 episode-limit alignment (312 steps = 2,496 loops)
        {
            "track": "v12-A", "scenario": "MM8", "regime": "fixed-bot", "method": "dyim-312", "seed": 101,
            "kind": "dyim", "train_steps": 40000, "eval_every": 8000, "legacy_episode_limit": 312,
        },
        # Track v12-B: DyIM-CHRL continuation (40k -> 160k/120k) + smooth curriculum warmup
        {
            "track": "v12-B", "scenario": "3m", "regime": "pool-all9", "method": "dyim-resume", "seed": 101,
            "kind": "dyim", "train_steps": 160000, "eval_every": 16000,
            "resume_rel": "3m/pool-all9/seed_101/checkpoint_final.pt",
        },
        {
            "track": "v12-B", "scenario": "3m", "regime": "fixed-bot", "method": "dyim-resume", "seed": 101,
            "kind": "dyim", "train_steps": 160000, "eval_every": 16000,
            "resume_rel": "3m/fixed-bot/seed_101/checkpoint_final.pt",
        },
        {
            "track": "v12-B", "scenario": "3m", "regime": "pool-all9", "method": "dyim-curr", "seed": 101,
            "kind": "dyim", "train_steps": 160000, "eval_every": 16000,
            "curriculum_warmup_frac": 0.25, "curriculum_bot_start_prob": 0.85,
        },
        {
            "track": "v12-B", "scenario": "2s3z", "regime": "pool-all9", "method": "dyim-resume", "seed": 101,
            "kind": "dyim", "train_steps": 120000, "eval_every": 16000,
            "resume_rel": "2s3z/pool-all9/seed_101/checkpoint_final.pt",
        },
        {
            "track": "v12-B", "scenario": "2s3z", "regime": "fixed-bot", "method": "dyim-resume", "seed": 101,
            "kind": "dyim", "train_steps": 120000, "eval_every": 16000,
            "resume_rel": "2s3z/fixed-bot/seed_101/checkpoint_final.pt",
        },
        # Track v12-C: Matched-protocol PyMARL QMIX & on-policy R-MAPPO baselines
        {
            "track": "v12-C", "scenario": "3m", "regime": "pool-all9", "method": "pymarl-qmix", "seed": 101,
            "kind": "baseline", "algo": "qmix", "train_steps": 160000, "eval_every": 16000,
        },
        {
            "track": "v12-C", "scenario": "3m", "regime": "fixed-bot", "method": "pymarl-qmix", "seed": 101,
            "kind": "baseline", "algo": "qmix", "train_steps": 160000, "eval_every": 16000,
        },
        {
            "track": "v12-C", "scenario": "3m", "regime": "pool-all9", "method": "onpolicy-mappo", "seed": 101,
            "kind": "baseline", "algo": "mappo", "train_steps": 160000, "eval_every": 16000,
        },
        {
            "track": "v12-C", "scenario": "3m", "regime": "fixed-bot", "method": "onpolicy-mappo", "seed": 101,
            "kind": "baseline", "algo": "mappo", "train_steps": 160000, "eval_every": 16000,
        },
        {
            "track": "v12-C", "scenario": "2s3z", "regime": "pool-all9", "method": "pymarl-qmix", "seed": 101,
            "kind": "baseline", "algo": "qmix", "train_steps": 40000, "eval_every": 8000,
        },
        {
            "track": "v12-C", "scenario": "2s3z", "regime": "fixed-bot", "method": "pymarl-qmix", "seed": 101,
            "kind": "baseline", "algo": "qmix", "train_steps": 40000, "eval_every": 8000,
        },
        {
            "track": "v12-C", "scenario": "2s3z", "regime": "pool-all9", "method": "onpolicy-mappo", "seed": 101,
            "kind": "baseline", "algo": "mappo", "train_steps": 40000, "eval_every": 8000,
        },
        {
            "track": "v12-C", "scenario": "2s3z", "regime": "fixed-bot", "method": "onpolicy-mappo", "seed": 101,
            "kind": "baseline", "algo": "mappo", "train_steps": 40000, "eval_every": 8000,
        },
        {
            "track": "v12-C", "scenario": "MM4m", "regime": "fixed-bot", "method": "pymarl-qmix", "seed": 101,
            "kind": "baseline", "algo": "qmix", "train_steps": 40000, "eval_every": 8000, "legacy_episode_limit": 312,
        },
        {
            "track": "v12-C", "scenario": "MM8", "regime": "fixed-bot", "method": "pymarl-qmix", "seed": 101,
            "kind": "baseline", "algo": "qmix", "train_steps": 40000, "eval_every": 8000, "legacy_episode_limit": 312,
        },
        {
            "track": "v12-C", "scenario": "MM4m", "regime": "fixed-bot", "method": "onpolicy-mappo", "seed": 101,
            "kind": "baseline", "algo": "mappo", "train_steps": 40000, "eval_every": 8000, "legacy_episode_limit": 312,
        },
        {
            "track": "v12-C", "scenario": "MM8", "regime": "fixed-bot", "method": "onpolicy-mappo", "seed": 101,
            "kind": "baseline", "algo": "mappo", "train_steps": 40000, "eval_every": 8000, "legacy_episode_limit": 312,
        },
        # Track v12-D: Native SC2BA dual-Agent reciprocal Red/Blue PK round-robins
        {
            "track": "v12-D", "scenario": "3m", "regime": "pk-round-robin", "method": "arena-pk", "seed": 2026,
            "kind": "pk", "train_steps": 400, "eval_every": 400,
            "layouts": "standard,offset,diagonal,near", "repeats": 5,
            "pk_agents": [
                {"label": "dyim_pool", "kind": "dyim", "dep_arm": "3m/pool-all9/dyim-resume/seed_101"},
                {"label": "dyim_bot", "kind": "dyim", "dep_arm": "3m/fixed-bot/dyim-resume/seed_101"},
                {"label": "dyim_curr", "kind": "dyim", "dep_arm": "3m/pool-all9/dyim-curr/seed_101"},
                {"label": "qmix_pool", "kind": "qmix", "dep_arm": "3m/pool-all9/pymarl-qmix/seed_101"},
                {"label": "mappo_pool", "kind": "mappo", "dep_arm": "3m/pool-all9/onpolicy-mappo/seed_101"},
            ],
        },
        {
            "track": "v12-D", "scenario": "2s3z", "regime": "pk-round-robin", "method": "arena-pk", "seed": 2026,
            "kind": "pk", "train_steps": 240, "eval_every": 240,
            "layouts": "standard,offset,diagonal,near", "repeats": 5,
            "pk_agents": [
                {"label": "dyim_pool", "kind": "dyim", "dep_arm": "2s3z/pool-all9/dyim-resume/seed_101"},
                {"label": "dyim_bot", "kind": "dyim", "dep_arm": "2s3z/fixed-bot/dyim-resume/seed_101"},
                {"label": "qmix_pool", "kind": "qmix", "dep_arm": "2s3z/pool-all9/pymarl-qmix/seed_101"},
                {"label": "mappo_pool", "kind": "mappo", "dep_arm": "2s3z/pool-all9/onpolicy-mappo/seed_101"},
            ],
        },
    ]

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
            "train_steps": item["train_steps"],
            "spec": item,
        })

    return {
        "format": "hrl-v2-v12-manifest-v1",
        "batch_id": "v12_dyim_v2",
        "created_at": iso_now(),
        "train_steps": 160000,
        "seeds": [101, 2026],
        "methods": ["dyim-312", "dyim-resume", "dyim-curr", "pymarl-qmix", "onpolicy-mappo", "arena-pk"],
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


def _write_and_report_status(
    arm_dir: Path,
    spec: dict,
    *,
    state: str,
    host_id: str,
    direction: str,
    gpu: Optional[int],
    steps: int,
    all9_win_rate: Optional[float] = None,
    wall_seconds: Optional[float] = None,
    error: str = "",
    wnc_url: str = "",
) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "batch_id": "v12_dyim_v2",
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
        "steps": int(steps),
        "target_steps": int(spec["train_steps"]),
        "all9_win_rate": all9_win_rate,
        "wall_seconds": wall_seconds,
        "error": error[:800],
        "updated_at": iso_now(),
    }
    write_json(arm_dir / "status.json", payload)
    post_wnc_report(wnc_url, payload)


def _build_arm_command(
    spec: dict,
    arm_dir: Path,
    out_root: Path,
    mvp_root: Path,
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
            "--train-steps", str(spec["train_steps"]),
            "--eval-every", str(spec["eval_every"]),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("legacy_episode_limit") is not None:
            cmd += ["--legacy-episode-limit", str(spec["legacy_episode_limit"])]
        if spec.get("resume_rel"):
            ckpt = mvp_root / spec["resume_rel"]
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing resume checkpoint: {ckpt}")
            cmd += ["--resume-from", str(ckpt)]
        if spec.get("curriculum_warmup_frac"):
            cmd += [
                "--curriculum-warmup-frac", str(spec["curriculum_warmup_frac"]),
                "--curriculum-bot-start-prob", str(spec.get("curriculum_bot_start_prob", 0.85)),
            ]
        return cmd

    if kind == "baseline":
        cmd = [
            py, "-m", "hrl_v2.run_baseline",
            "--algo", spec["algo"],
            "--scenario", spec["scenario"],
            "--regime", spec["regime"],
            "--seed", str(spec["seed"]),
            "--train-steps", str(spec["train_steps"]),
            "--eval-every", str(spec["eval_every"]),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
        if spec.get("legacy_episode_limit") is not None:
            cmd += ["--legacy-episode-limit", str(spec["legacy_episode_limit"])]
        return cmd

    if kind == "pk":
        cmd = [
            py, "-m", "hrl_v2.arena_pk",
            "--scenario", spec["scenario"],
            "--layouts", spec.get("layouts", "standard,offset,diagonal,near"),
            "--repeats", str(spec.get("repeats", 5)),
            "--seed", str(spec["seed"]),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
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
    mvp_root: Path,
    host_id: str,
    direction: str,
    device: str,
    wnc_url: str,
    repo_root: Path,
) -> dict:
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        return {"arm_key": spec["arm_key"], "status": "skipped"}

    arm_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / ".tmp" / spec["arm_key"].replace("/", "__")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    gpu_idx = None if device == "cpu" else 0
    status_meta = {
        "batch_id": "v12_dyim_v2",
        "arm_key": spec["arm_key"],
        "track": spec["track"],
        "scenario": spec["scenario"],
        "regime": spec["regime"],
        "method": spec["method"],
        "seed": spec["seed"],
        "host_id": host_id,
        "direction": direction,
        "gpu": gpu_idx,
    }
    _write_and_report_status(
        arm_dir, spec, state="running", host_id=host_id, direction=direction,
        gpu=gpu_idx, steps=0, wnc_url=wnc_url,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["HRL_V2_STATUS_META"] = json.dumps(status_meta, ensure_ascii=False)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"

    t0 = perf_counter()
    log_path = arm_dir / "worker.log"
    try:
        cmd = _build_arm_command(spec, arm_dir, out_root, mvp_root, device)
        with log_path.open("w", encoding="utf-8") as log_f:
            log_f.write(f"# CMD: {' '.join(cmd)}\n# STARTED: {iso_now()}\n\n")
            log_f.flush()
            proc = subprocess.run(cmd, cwd=str(repo_root), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        wall = round(perf_counter() - t0, 2)
        if proc.returncode != 0 or not (arm_dir / "done.json").is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-700:] if log_path.exists() else ""
            err_msg = f"Exit code {proc.returncode}. {tail}"
            _write_and_report_status(
                arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
                gpu=gpu_idx, steps=0, wall_seconds=wall, error=err_msg, wnc_url=wnc_url,
            )
            return {"arm_key": spec["arm_key"], "status": "blocked", "error": err_msg}

        done_data = json.loads((arm_dir / "done.json").read_text(encoding="utf-8"))
        # Mirror PK outputs to hrl_v2/runs/pk/<scenario>_v12_round_robin for auto-discovery in dyim-chrl-v2 web hub
        if spec["kind"] == "pk" and (arm_dir / "pk_matrix.json").is_file():
            pk_mirror = out_root.parent / "pk" / f"{spec['scenario']}_v12_round_robin"
            pk_mirror.mkdir(parents=True, exist_ok=True)
            for fname in ("pk_matrix.json", "pk_summary.csv", "done.json"):
                src = arm_dir / fname
                if src.is_file():
                    (pk_mirror / fname).write_bytes(src.read_bytes())

        wr_val = None
        if spec["kind"] == "pk":
            ranking = done_data.get("ranking") or []
            if ranking:
                wr_val = round(float(ranking[0].get("mean_win_rate", 0.0)) * 100.0, 2)
        else:
            raw_wr = done_data.get("bot_win_rate") if spec["scenario"].startswith("MM") else done_data.get("all9_win_rate")
            if raw_wr is not None:
                wr_val = round(float(raw_wr) * 100.0, 2)

        # Stamp host metadata into done.json for unified dashboard inspection
        done_data["host_id"] = host_id
        done_data["direction"] = direction
        done_data["gpu_index"] = gpu_idx
        write_json(arm_dir / "done.json", done_data)

        _write_and_report_status(
            arm_dir, spec, state="completed", host_id=host_id, direction=direction,
            gpu=gpu_idx, steps=int(spec["train_steps"]), all9_win_rate=wr_val,
            wall_seconds=wall, wnc_url=wnc_url,
        )
        print(f"[DONE v12] {spec['arm_key']} | wr={wr_val}% | {wall}s", flush=True)
        return {"arm_key": spec["arm_key"], "status": "completed", "wr": wr_val, "wall_seconds": wall}
    except Exception as exc:
        wall = round(perf_counter() - t0, 2)
        _write_and_report_status(
            arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
            gpu=gpu_idx, steps=0, wall_seconds=wall, error=str(exc), wnc_url=wnc_url,
        )
        return {"arm_key": spec["arm_key"], "status": "blocked", "error": str(exc)}


def cmd_init(args) -> None:
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = build_v12_manifest()
    write_json(out_root / "v12_queue_manifest.json", manifest)
    print(f"[INIT v12_dyim_v2] wrote {manifest['total_arms']} arms -> {out_root / 'v12_queue_manifest.json'}", flush=True)


def cmd_run(args) -> None:
    out_root = Path(args.out_root).resolve()
    mvp_root = Path(args.mvp_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "v12_queue_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = build_v12_manifest()
        write_json(manifest_path, manifest)

    wanted_tracks = {t.strip() for t in args.tracks.split(",") if t.strip()} if args.tracks else None
    all_specs = [g["spec"] for g in manifest["groups"]]
    if wanted_tracks:
        all_specs = [s for s in all_specs if s["track"] in wanted_tracks]

    train_specs = [s for s in all_specs if s["kind"] != "pk"]
    pk_specs = [s for s in all_specs if s["kind"] == "pk"]
    if args.direction == "backward":
        train_specs = list(reversed(train_specs))

    print(
        f"[START v12_dyim_v2] host={args.host_id} dir={args.direction} device={args.device} "
        f"workers={args.workers} train_arms={len(train_specs)} pk_arms={len(pk_specs)} out={out_root}",
        flush=True,
    )

    # Phase 1: Run all training arms in parallel up to --workers
    results = []
    if train_specs:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = [
                pool.submit(
                    _run_one_arm,
                    spec,
                    out_root=out_root,
                    mvp_root=mvp_root,
                    host_id=args.host_id,
                    direction=args.direction,
                    device=args.device,
                    wnc_url=args.wnc_url,
                    repo_root=repo_root,
                )
                for spec in train_specs
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    # Phase 2: Run PK round-robin arenas once dependencies are available
    if pk_specs:
        with ThreadPoolExecutor(max_workers=min(2, max(1, int(args.workers)))) as pool:
            futs = [
                pool.submit(
                    _run_one_arm,
                    spec,
                    out_root=out_root,
                    mvp_root=mvp_root,
                    host_id=args.host_id,
                    direction=args.direction,
                    device=args.device,
                    wnc_url=args.wnc_url,
                    repo_root=repo_root,
                )
                for spec in pk_specs
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    completed = sum(1 for r in results if r["status"] in ("completed", "skipped"))
    blocked = sum(1 for r in results if r["status"] == "blocked")
    write_json(out_root / "v12_run_summary.json", {
        "batch_id": "v12_dyim_v2",
        "host_id": args.host_id,
        "updated_at": iso_now(),
        "completed_or_skipped": completed,
        "blocked": blocked,
        "results": results,
    })
    print(f"[FINISH v12_dyim_v2] completed_or_skipped={completed} blocked={blocked}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Distributed queue runner for v12_dyim_v2 (CPU/GPU/Windows).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize deterministic v12_queue_manifest.json")
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V12_ROOT)

    p_run = sub.add_parser("run", help="Run v12_dyim_v2 arms with multi-worker parallelism & status reporting")
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V12_ROOT)
    p_run.add_argument("--mvp-root", type=Path, default=DEFAULT_MVP_ROOT)
    p_run.add_argument("--workers", type=int, default=6)
    p_run.add_argument("--direction", choices=["forward", "backward"], default="backward")
    p_run.add_argument("--host-id", default="cpu-server")
    p_run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p_run.add_argument("--tracks", default="", help="Optional comma-separated tracks filter (e.g. v12-A,v12-B)")
    p_run.add_argument("--wnc-url", default="", help="Optional WNC /studio/experiment-console.json endpoint")
    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
