"""Distributed multi-worker queue runner for Batch v13_dyim_scale (CPU / GPU / Windows).

Full paper-grade scale-up batch (1,920 arms across 10 seeds x 19 scenarios x 4 tracks):
  - Seeds (10): 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010
  - 13 SMAC-style SC2BA scenarios (160,000 steps, eval_every=20,000):
      * 7 Symmetric (PK supported): 3m, 8m, 25m, 2s3z, 3s5z, 1c3s5z, MMM
      * 6 Asymmetric (PK auto-skipped): 5m_vs_6m, 10m_vs_11m, MMM2, 3s5z_vs_3s6z, 3z_vs_3s, 5z_vs_3s
  - 6 Legacy artificial HRL-IMCBS scenarios (120,000 steps, eval_every=20,000, limit=312, PK auto-skipped):
      * MM4, MM4m, MM4dist, MM4distm, MM8, MM8m

Tracks (ordered seed-major 101 -> 1010 so early full-suite results arrive fast):
  1. v13-Main-SC2BA (780 arms): 13 SC2BA x (pool-all9, fixed-bot) x (dyim-chrl, pymarl-qmix, onpolicy-mappo) x 10 seeds
  2. v13-Main-MM    (180 arms): 6 Legacy MM x fixed-bot x (dyim-chrl, pymarl-qmix, onpolicy-mappo) x 10 seeds
  3. v13-Ablation   (890 arms):
       - 13 SC2BA x pool-all9 x 5 ablations (dyim-curr, dyim-fixed-k, dyim-no-guid, dyim-im1ch, dyim-cont) x 10 seeds
       - 6 Legacy MM x fixed-bot x 4 ablations (dyim-fixed-k, dyim-no-guid, dyim-im1ch, dyim-cont) x 10 seeds
  4. v13-PK          (70 arenas): 7 symmetric SC2BA x 10 seeds reciprocal Red/Blue 5-agent round-robin
       (dyim_pool, dyim_bot, dyim_curr, qmix_pool, mappo_pool; 4 layouts x 5 repeats = 400 matches/arena)

Runs 100% isolated from v11 (bch/) and v12 (hrl_v2/runs/v12_dyim_v2), with dynamic
dependency-aware scheduling (PK launches as soon as its 5 seed-matched checkpoints complete),
per-arm temporary directory isolation & cleanup, and atomic status.json/done.json updates
for White Night City's four-color Experiment Console.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Condition, Thread
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Set, Tuple
import urllib.request

from bch.records import write_json

BATCH_ID = "v13_dyim_scale"
DEFAULT_V13_ROOT = Path(__file__).resolve().parent / "runs" / BATCH_ID

V13_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
SC2BA_SYMMETRIC_PK: Tuple[str, ...] = ("3m", "8m", "25m", "2s3z", "3s5z", "1c3s5z", "MMM")
SC2BA_ASYMMETRIC_NO_PK: Tuple[str, ...] = ("5m_vs_6m", "10m_vs_11m", "MMM2", "3s5z_vs_3s6z", "3z_vs_3s", "5z_vs_3s")
SC2BA_ALL13: Tuple[str, ...] = SC2BA_SYMMETRIC_PK + SC2BA_ASYMMETRIC_NO_PK
LEGACY_MM6: Tuple[str, ...] = ("MM4", "MM4m", "MM4dist", "MM4distm", "MM8", "MM8m")

SC2BA_TRAIN_STEPS = 160000
SC2BA_EVAL_EVERY = 20000
LEGACY_TRAIN_STEPS = 120000
LEGACY_EVAL_EVERY = 20000
LEGACY_EPISODE_LIMIT = 312
PK_MATCH_TARGET = 400  # 5 contenders -> 20 ordered pairs x 4 layouts x 5 repeats

ALL_METHODS: Tuple[str, ...] = (
    "dyim-chrl",
    "pymarl-qmix",
    "onpolicy-mappo",
    "dyim-curr",
    "dyim-fixed-k",
    "dyim-no-guid",
    "dyim-im1ch",
    "dyim-cont",
    "arena-pk",
)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_dyim_ablation_spec(
    *,
    scenario: str,
    regime: str,
    method: str,
    seed: int,
    train_steps: int,
    eval_every: int,
    legacy_limit: Optional[int] = None,
) -> dict:
    spec: dict = {
        "track": "v13-Ablation",
        "scenario": scenario,
        "regime": regime,
        "method": method,
        "seed": seed,
        "kind": "dyim",
        "train_steps": train_steps,
        "eval_every": eval_every,
    }
    if legacy_limit is not None:
        spec["legacy_episode_limit"] = legacy_limit
    if method == "dyim-curr":
        spec["curriculum_warmup_frac"] = 0.25
        spec["curriculum_bot_start_prob"] = 0.85
    elif method == "dyim-fixed-k":
        spec["no_dynamic_codebook"] = True
    elif method == "dyim-no-guid":
        spec["no_guidance"] = True
    elif method == "dyim-im1ch":
        spec["im_channels"] = 1
    elif method == "dyim-cont":
        spec["guidance_type"] = "continuous_latent"
    else:
        raise ValueError(f"Unknown ablation method: {method}")
    return spec


def build_v13_manifest(
    *,
    seeds: Sequence[int] = V13_SEEDS,
    sc2ba_train_steps: int = SC2BA_TRAIN_STEPS,
    sc2ba_eval_every: int = SC2BA_EVAL_EVERY,
    legacy_train_steps: int = LEGACY_TRAIN_STEPS,
    legacy_eval_every: int = LEGACY_EVAL_EVERY,
) -> dict:
    """Build deterministic seed-major 1,920-arm manifest matching White Night City v13_dyim_scale."""
    arms: List[dict] = []

    for seed in seeds:
        # 1. Track v13-Main-SC2BA: 13 SC2BA x 2 regimes x 3 methods (78 arms/seed)
        for sc in SC2BA_ALL13:
            for regime in ("pool-all9", "fixed-bot"):
                arms.append({
                    "track": "v13-Main-SC2BA", "scenario": sc, "regime": regime, "method": "dyim-chrl",
                    "seed": seed, "kind": "dyim", "train_steps": sc2ba_train_steps, "eval_every": sc2ba_eval_every,
                })
                arms.append({
                    "track": "v13-Main-SC2BA", "scenario": sc, "regime": regime, "method": "pymarl-qmix",
                    "seed": seed, "kind": "baseline", "algo": "qmix",
                    "train_steps": sc2ba_train_steps, "eval_every": sc2ba_eval_every,
                })
                arms.append({
                    "track": "v13-Main-SC2BA", "scenario": sc, "regime": regime, "method": "onpolicy-mappo",
                    "seed": seed, "kind": "baseline", "algo": "mappo",
                    "train_steps": sc2ba_train_steps, "eval_every": sc2ba_eval_every,
                })

        # 2. Track v13-Main-MM: 6 Legacy MM x fixed-bot x 3 methods (18 arms/seed)
        for sc in LEGACY_MM6:
            arms.append({
                "track": "v13-Main-MM", "scenario": sc, "regime": "fixed-bot", "method": "dyim-chrl",
                "seed": seed, "kind": "dyim", "train_steps": legacy_train_steps,
                "eval_every": legacy_eval_every, "legacy_episode_limit": LEGACY_EPISODE_LIMIT,
            })
            arms.append({
                "track": "v13-Main-MM", "scenario": sc, "regime": "fixed-bot", "method": "pymarl-qmix",
                "seed": seed, "kind": "baseline", "algo": "qmix", "train_steps": legacy_train_steps,
                "eval_every": legacy_eval_every, "legacy_episode_limit": LEGACY_EPISODE_LIMIT,
            })
            arms.append({
                "track": "v13-Main-MM", "scenario": sc, "regime": "fixed-bot", "method": "onpolicy-mappo",
                "seed": seed, "kind": "baseline", "algo": "mappo", "train_steps": legacy_train_steps,
                "eval_every": legacy_eval_every, "legacy_episode_limit": LEGACY_EPISODE_LIMIT,
            })

        # 3. Track v13-Ablation (curriculum first so symmetric PK dependencies finish early) (13 arms/seed)
        for sc in SC2BA_ALL13:
            arms.append(_make_dyim_ablation_spec(
                scenario=sc, regime="pool-all9", method="dyim-curr", seed=seed,
                train_steps=sc2ba_train_steps, eval_every=sc2ba_eval_every,
            ))

        # 4. Track v13-PK: 7 symmetric SC2BA scenarios only (6 asymmetric SC2BA + 6 Legacy MM skipped automatically)
        for sc in SC2BA_SYMMETRIC_PK:
            arms.append({
                "track": "v13-PK",
                "scenario": sc,
                "regime": "pk-round-robin",
                "method": "arena-pk",
                "seed": seed,
                "kind": "pk",
                "train_steps": PK_MATCH_TARGET,
                "eval_every": PK_MATCH_TARGET,
                "layouts": "standard,offset,diagonal,near",
                "repeats": 5,
                "pk_agents": [
                    {"label": "dyim_pool", "kind": "dyim", "dep_arm": f"{sc}/pool-all9/dyim-chrl/seed_{seed}"},
                    {"label": "dyim_bot", "kind": "dyim", "dep_arm": f"{sc}/fixed-bot/dyim-chrl/seed_{seed}"},
                    {"label": "dyim_curr", "kind": "dyim", "dep_arm": f"{sc}/pool-all9/dyim-curr/seed_{seed}"},
                    {"label": "qmix_pool", "kind": "qmix", "dep_arm": f"{sc}/pool-all9/pymarl-qmix/seed_{seed}"},
                    {"label": "mappo_pool", "kind": "mappo", "dep_arm": f"{sc}/pool-all9/onpolicy-mappo/seed_{seed}"},
                ],
            })

        # 5. Track v13-Ablation (remaining 4 architectural ablations on 13 SC2BA) (52 arms/seed)
        for sc in SC2BA_ALL13:
            for method in ("dyim-fixed-k", "dyim-no-guid", "dyim-im1ch", "dyim-cont"):
                arms.append(_make_dyim_ablation_spec(
                    scenario=sc, regime="pool-all9", method=method, seed=seed,
                    train_steps=sc2ba_train_steps, eval_every=sc2ba_eval_every,
                ))

        # 6. Track v13-Ablation (4 architectural ablations on 6 Legacy MM; curriculum omitted for single-bot MM) (24 arms/seed)
        for sc in LEGACY_MM6:
            for method in ("dyim-fixed-k", "dyim-no-guid", "dyim-im1ch", "dyim-cont"):
                arms.append(_make_dyim_ablation_spec(
                    scenario=sc, regime="fixed-bot", method=method, seed=seed,
                    train_steps=legacy_train_steps, eval_every=legacy_eval_every,
                    legacy_limit=LEGACY_EPISODE_LIMIT,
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
            "train_steps": item["train_steps"],
            "spec": item,
        })

    return {
        "format": "hrl-v2-v13-manifest-v1",
        "batch_id": BATCH_ID,
        "created_at": iso_now(),
        "train_steps": sc2ba_train_steps,
        "legacy_train_steps": legacy_train_steps,
        "seeds": list(seeds),
        "scenarios_sc2ba": list(SC2BA_ALL13),
        "scenarios_legacy_mm": list(LEGACY_MM6),
        "pk_supported_scenarios": list(SC2BA_SYMMETRIC_PK),
        "pk_skipped_scenarios": list(SC2BA_ASYMMETRIC_NO_PK) + list(LEGACY_MM6),
        "methods": list(ALL_METHODS),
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
        "steps": int(steps),
        "target_steps": int(spec["train_steps"]),
        "all9_win_rate": all9_win_rate,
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
            "--train-steps", str(spec["train_steps"]),
            "--eval-every", str(spec["eval_every"]),
            "--device", device,
            "--out-dir", str(arm_dir),
        ]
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
        if spec.get("im_channels") is not None:
            cmd += ["--im-channels", str(spec["im_channels"])]
        if spec.get("guidance_type"):
            cmd += ["--guidance-type", str(spec["guidance_type"])]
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
        "batch_id": BATCH_ID,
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
        cmd = _build_arm_command(spec, arm_dir, out_root, device)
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
        # Mirror PK outputs to hrl_v2/runs/pk/v13_<scenario>_s<seed> for dyim-chrl-v2 web hub auto-discovery
        if spec["kind"] == "pk" and (arm_dir / "pk_matrix.json").is_file():
            pk_mirror = out_root.parent / "pk" / f"v13_{spec['scenario']}_s{spec['seed']}"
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

        done_data["host_id"] = host_id
        done_data["direction"] = direction
        done_data["gpu_index"] = gpu_idx
        write_json(arm_dir / "done.json", done_data)

        _write_and_report_status(
            arm_dir, spec, state="completed", host_id=host_id, direction=direction,
            gpu=gpu_idx, steps=int(spec["train_steps"]), all9_win_rate=wr_val,
            wall_seconds=wall, wnc_url=wnc_url,
        )
        print(f"[DONE v13] {spec['arm_key']} | wr={wr_val}% | {wall}s", flush=True)
        return {"arm_key": spec["arm_key"], "status": "completed", "wr": wr_val, "wall_seconds": wall}
    except Exception as exc:
        wall = round(perf_counter() - t0, 2)
        _write_and_report_status(
            arm_dir, spec, state="blocked", host_id=host_id, direction=direction,
            gpu=gpu_idx, steps=0, wall_seconds=wall, error=str(exc), wnc_url=wnc_url,
        )
        return {"arm_key": spec["arm_key"], "status": "blocked", "error": str(exc)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_init(args) -> None:
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = build_v13_manifest()
    write_json(out_root / "v13_queue_manifest.json", manifest)
    print(
        f"[INIT {BATCH_ID}] wrote {manifest['total_arms']} arms "
        f"(10 seeds x 19 scenarios + ablations + 70 symmetric PKs) -> {out_root / 'v13_queue_manifest.json'}",
        flush=True,
    )


def cmd_run(args) -> None:
    out_root = Path(args.out_root).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "v13_queue_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = build_v13_manifest()
        write_json(manifest_path, manifest)

    wanted_tracks = {t.strip() for t in args.tracks.split(",") if t.strip()} if args.tracks else None
    wanted_seeds = {int(s.strip()) for s in args.seeds.split(",") if s.strip()} if args.seeds else None
    wanted_scens = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None

    all_specs = [g["spec"] for g in manifest["groups"]]
    if wanted_tracks:
        all_specs = [s for s in all_specs if s["track"] in wanted_tracks]
    if wanted_seeds:
        all_specs = [s for s in all_specs if int(s["seed"]) in wanted_seeds]
    if wanted_scens:
        all_specs = [s for s in all_specs if s["scenario"] in wanted_scens]
    if args.direction == "backward":
        all_specs = list(reversed(all_specs))

    # Filter out already completed arms up front
    pending: List[dict] = []
    results: List[dict] = []
    for spec in all_specs:
        if (_arm_dir(out_root, spec) / "done.json").is_file():
            results.append({"arm_key": spec["arm_key"], "status": "skipped"})
        else:
            pending.append(spec)

    n_workers = max(1, int(args.workers))
    print(
        f"[START {BATCH_ID}] host={args.host_id} dir={args.direction} device={args.device} "
        f"workers={n_workers} pending={len(pending)} pre_completed={len(results)} out={out_root}",
        flush=True,
    )

    # Dynamic dependency-aware scheduler: PK arenas launch immediately once their 5 checkpoints complete.
    cond = Condition()
    in_flight: Set[str] = set()
    blocked_keys: Set[str] = set()
    pending_keys_set: Set[str] = {s["arm_key"] for s in pending}

    def _pop_next_ready() -> Tuple[Optional[dict], bool]:
        """Return (spec, should_exit). Caller holds cond lock."""
        while True:
            # Prefer ready PK arenas first when their checkpoints are all ready so PK matrices surface promptly
            for idx, spec in enumerate(pending):
                if spec["kind"] == "pk" and _pk_checkpoints_ready(out_root, spec):
                    pending.pop(idx)
                    in_flight.add(spec["arm_key"])
                    return spec, False

            # Otherwise pop the first non-PK arm in manifest order
            for idx, spec in enumerate(pending):
                if spec["kind"] != "pk":
                    pending.pop(idx)
                    in_flight.add(spec["arm_key"])
                    return spec, False

            # Only PK arms remain in `pending`
            if not pending:
                return None, True

            # Check if any remaining PK arm still has an in-flight prerequisite
            still_possible = False
            for spec in pending:
                deps = _pk_deps(spec)
                if any((d in in_flight) for d in deps):
                    still_possible = True
                    break

            if still_possible:
                cond.wait(timeout=2.0)
                continue

            # No remaining training arm is in flight; any PK arm still unready has missing/blocked prereqs
            unmet = pending.pop(0)
            missing = [
                d for d in _pk_deps(unmet)
                if not ((out_root / "arms" / d / "checkpoint_final.pt").is_file())
            ]
            err_msg = f"PK prerequisites unavailable ({len(missing)} missing): {', '.join(missing[:5])}"
            _write_and_report_status(
                _arm_dir(out_root, unmet), unmet, state="blocked",
                host_id=args.host_id, direction=args.direction,
                gpu=None if args.device == "cpu" else 0, steps=0,
                error=err_msg, wnc_url=args.wnc_url,
            )
            results.append({"arm_key": unmet["arm_key"], "status": "blocked", "error": err_msg})
            blocked_keys.add(unmet["arm_key"])
            print(f"[BLOCKED v13 PK] {unmet['arm_key']} | {err_msg}", flush=True)

    def _worker_loop() -> None:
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
                wnc_url=args.wnc_url,
                repo_root=repo_root,
            )
            with cond:
                in_flight.discard(spec["arm_key"])
                pending_keys_set.discard(spec["arm_key"])
                results.append(res)
                if res["status"] == "blocked":
                    blocked_keys.add(spec["arm_key"])
                cond.notify_all()

    threads = [Thread(target=_worker_loop, name=f"v13-worker-{i}", daemon=False) for i in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    completed = sum(1 for r in results if r["status"] in ("completed", "skipped"))
    blocked = sum(1 for r in results if r["status"] == "blocked")
    write_json(out_root / "v13_run_summary.json", {
        "batch_id": BATCH_ID,
        "host_id": args.host_id,
        "direction": args.direction,
        "workers": n_workers,
        "updated_at": iso_now(),
        "completed_or_skipped": completed,
        "blocked": blocked,
        "total_processed": len(results),
    })
    print(f"[FINISH {BATCH_ID}] completed_or_skipped={completed} blocked={blocked}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Distributed queue runner for v13_dyim_scale (CPU/GPU/Windows).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize deterministic v13_queue_manifest.json (1,920 arms)")
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V13_ROOT)

    p_run = sub.add_parser("run", help="Run v13_dyim_scale arms with dynamic PK scheduling & status reporting")
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V13_ROOT)
    p_run.add_argument("--workers", type=int, default=24)
    p_run.add_argument("--direction", choices=["forward", "backward"], default="forward")
    p_run.add_argument("--host-id", default="cpu-server")
    p_run.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p_run.add_argument("--tracks", default="", help="Optional comma-separated tracks filter")
    p_run.add_argument("--seeds", default="", help="Optional comma-separated seeds filter")
    p_run.add_argument("--scenarios", default="", help="Optional comma-separated scenarios filter")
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
